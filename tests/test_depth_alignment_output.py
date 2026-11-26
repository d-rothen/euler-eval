"""Tests for semantic depth-space output and calibration behavior."""

import json
from pathlib import Path

import numpy as np
import pytest

import euler_eval.evaluators as eval_mod
from euler_eval import cli
from tests.eval_output import read_eval_json


class _DummyDepthDataset:
    def __init__(self, samples):
        self._samples = samples

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return self._samples[idx]


class _DummyLPIPS:
    def __init__(self, device="cpu"):
        self.device = device

    def compute(self, pred, gt):
        return float(np.mean(np.abs(pred - gt)))


class _DummyFIDKID:
    def __init__(self, device="cpu"):
        self.device = device

    def compute_fid(self, all_gt, all_pred, batch_size, num_workers):
        errs = [
            np.mean(np.abs(self._load(g) - self._load(p)))
            for g, p in zip(all_gt, all_pred)
        ]
        return float(np.mean(errs))

    def compute_kid(self, all_gt, all_pred, batch_size, num_workers):
        return 0.0, 0.0

    @staticmethod
    def _load(value):
        if isinstance(value, (str, Path)):
            return np.load(value)
        return value


def _flatten(values):
    parts = [v.reshape(-1) for v in values if len(v) > 0]
    if not parts:
        return np.array([], dtype=np.float32)
    return np.concatenate(parts)


def _patch_depth_metrics(monkeypatch):
    monkeypatch.setattr(eval_mod, "LPIPSMetric", _DummyLPIPS)
    monkeypatch.setattr(eval_mod, "FIDKIDMetric", _DummyFIDKID)
    monkeypatch.setattr(eval_mod, "tqdm", lambda x, *a, **kw: x)

    def _psnr(pred, gt, valid_mask=None, return_metadata=False):
        diff = np.abs(pred - gt)
        if valid_mask is not None:
            diff = diff[valid_mask]
        value = float(1.0 / (1.0 + np.mean(diff)))
        meta = {"max_val_used": 1.0}
        return (value, meta) if return_metadata else value

    def _ssim(pred, gt, return_metadata=False):
        diff = float(np.mean(np.abs(pred - gt)))
        value = max(0.0, 1.0 - diff)
        meta = {"depth_range": 1.0}
        return (value, meta) if return_metadata else value

    def _absrel(pred, gt, valid_mask=None, return_metadata=False):
        denom = np.maximum(np.abs(gt), 1e-6)
        rel = np.abs(pred - gt) / denom
        if valid_mask is not None:
            rel = rel[valid_mask]
        meta = {
            "median": float(np.median(rel)) if rel.size else None,
            "p90": float(np.percentile(rel, 90)) if rel.size else None,
        }
        return (
            (rel.astype(np.float32), meta)
            if return_metadata
            else rel.astype(np.float32)
        )

    def _rmse_per_pixel(pred, gt, valid_mask=None):
        sq = (pred - gt) ** 2
        if valid_mask is not None:
            sq = sq[valid_mask]
        return sq.astype(np.float32)

    def _silog_per_pixel(pred, gt, valid_mask=None):
        vals = np.abs(np.log(np.maximum(pred, 1e-6)) - np.log(np.maximum(gt, 1e-6)))
        if valid_mask is not None:
            vals = vals[valid_mask]
        return vals.astype(np.float32)

    def _silog_full(pred, gt, valid_mask=None):
        vals = _silog_per_pixel(pred, gt, valid_mask=valid_mask)
        return float(np.mean(vals)) if vals.size else float("nan")

    def _normal_angles(pred, gt, valid_mask=None, *, return_metadata=False, **kwargs):
        vals = np.abs(pred - gt).reshape(-1).astype(np.float32)
        if valid_mask is not None:
            vals = np.abs(pred - gt)[valid_mask].reshape(-1).astype(np.float32)
        meta = {
            "mean_angle": float(np.mean(vals)) if vals.size else None,
            "valid_pixels_after_erosion": int(vals.size),
        }
        return (vals, meta) if return_metadata else vals

    def _edge_f1(pred, gt, valid_mask=None):
        err = float(np.mean(np.abs(pred - gt)))
        f1 = max(0.0, 1.0 - err)
        return {
            "precision": f1,
            "recall": f1,
            "f1": f1,
            "pred_edge_pixels": 10,
            "gt_edge_pixels": 10,
            "total_pixels": int(pred.size),
        }

    def _agg_edge(values):
        return {
            "precision": float(np.mean([v["precision"] for v in values])),
            "recall": float(np.mean([v["recall"] for v in values])),
            "f1": float(np.mean([v["f1"] for v in values])),
        }

    monkeypatch.setattr(eval_mod, "compute_psnr", _psnr)
    monkeypatch.setattr(eval_mod, "compute_ssim", _ssim)
    monkeypatch.setattr(eval_mod, "compute_absrel", _absrel)
    monkeypatch.setattr(eval_mod, "compute_rmse_per_pixel", _rmse_per_pixel)
    monkeypatch.setattr(eval_mod, "compute_silog_per_pixel", _silog_per_pixel)
    monkeypatch.setattr(eval_mod, "compute_scale_invariant_log_error", _silog_full)
    monkeypatch.setattr(eval_mod, "compute_normal_angles", _normal_angles)
    monkeypatch.setattr(eval_mod, "compute_depth_edge_f1", _edge_f1)
    monkeypatch.setattr(eval_mod, "aggregate_edge_f1", _agg_edge)


def _make_dataset():
    gt_a = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    gt_b = np.array([[6.0, 12.0], [18.0, 24.0]], dtype=np.float32)
    pred_a = ((gt_a - 5.0) / 50.0).astype(np.float32)  # normalized
    pred_b = ((gt_b - 3.0) / 30.0).astype(np.float32)  # normalized
    samples = [
        {
            "id": "00001",
            "full_id": "/Scene01/clone/00001",
            "gt": gt_a,
            "pred": pred_a,
        },
        {
            "id": "00002",
            "full_id": "/Scene01/clone/00002",
            "gt": gt_b,
            "pred": pred_b,
        },
    ]
    return _DummyDepthDataset(samples)


def _make_dataset_with_segmentation():
    gt_a = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    gt_b = np.array([[6.0, 12.0], [18.0, 24.0]], dtype=np.float32)
    pred_a = ((gt_a - 5.0) / 50.0).astype(np.float32)
    pred_b = ((gt_b - 3.0) / 30.0).astype(np.float32)
    seg = np.zeros((2, 2), dtype=bool)
    samples = [
        {
            "id": "00001",
            "full_id": "/Scene01/clone/00001",
            "gt": gt_a,
            "pred": pred_a,
            "segmentation": seg,
        },
        {
            "id": "00002",
            "full_id": "/Scene01/clone/00002",
            "gt": gt_b,
            "pred": pred_b,
            "segmentation": seg,
        },
    ]
    return _DummyDepthDataset(samples)


def _make_calibrated_dataset(gt_shape=(8, 8), pred_shape=(8, 8)):
    """Metric depth pairs carrying calibration, optionally at differing sizes."""
    rng = np.random.default_rng(0)
    K = np.array(
        [
            [float(gt_shape[1]), 0.0, (gt_shape[1] - 1) / 2.0],
            [0.0, float(gt_shape[1]), (gt_shape[0] - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    samples = []
    for index in range(2):
        gt = (10.0 + rng.random(gt_shape)).astype(np.float32)
        pred = (10.0 + rng.random(pred_shape)).astype(np.float32)
        samples.append(
            {
                "id": f"0000{index + 1}",
                "full_id": f"/Scene01/clone/0000{index + 1}",
                "gt": gt,
                "pred": pred,
                "calibration": K,
            }
        )
    return _DummyDepthDataset(samples)


def _make_metric_dataset():
    gt_a = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    gt_b = np.array([[6.0, 12.0], [18.0, 24.0]], dtype=np.float32)
    pred_a = (gt_a * 1.02).astype(np.float32)
    pred_b = (gt_b * 0.98).astype(np.float32)
    samples = [
        {
            "id": "00001",
            "full_id": "/Scene01/clone/00001",
            "gt": gt_a,
            "pred": pred_a,
        },
        {
            "id": "00002",
            "full_id": "/Scene01/clone/00002",
            "gt": gt_b,
            "pred": pred_b,
        },
    ]
    return _DummyDepthDataset(samples)


def test_depth_output_contains_native_and_metric_for_calibrated_normalized_input(monkeypatch):
    _patch_depth_metrics(monkeypatch)

    results = eval_mod.evaluate_depth_samples(
        dataset=_make_dataset(),
        is_radial=True,
        device="cpu",
        alignment_mode="auto_affine",
    )

    assert "depth_native" in results
    assert "depth_metric" in results
    assert "depth" in results

    native_absrel = results["depth_native"]["depth_metrics"]["absrel"]["median"]
    metric_absrel = results["depth_metric"]["depth_metrics"]["absrel"]["median"]
    native_standard_absrel = results["depth_native"]["standard"]["image_mean"]["absrel"]
    metric_standard_absrel = results["depth_metric"]["standard"]["image_mean"]["absrel"]
    assert metric_absrel < native_absrel
    assert metric_standard_absrel < native_standard_absrel
    assert results["space_info"]["calibration_applied"] is True
    assert results["space_info"]["emitted_spaces"] == ["native", "metric"]
    assert results["space_info"]["canonical_space"] == "metric"

    files = results["per_file_metrics"]["children"]["Scene01"]["children"]["clone"][
        "files"
    ]
    per_file = next(item["metrics"] for item in files if item["id"] == "00001")
    assert "depth" in per_file
    assert "depth_native" in per_file
    assert "depth_metric" in per_file
    assert (
        per_file["depth_metric"]["depth_metrics"]["absrel"]
        < per_file["depth_native"]["depth_metrics"]["absrel"]
    )
    assert (
        per_file["depth_metric"]["standard"]["absrel"]
        < per_file["depth_native"]["standard"]["absrel"]
    )


def test_depth_alignment_none_emits_only_native_for_normalized_input(monkeypatch):
    _patch_depth_metrics(monkeypatch)

    results = eval_mod.evaluate_depth_samples(
        dataset=_make_dataset(),
        is_radial=True,
        device="cpu",
        alignment_mode="none",
    )

    assert "depth_native" in results and results["depth_native"] is not None
    assert results.get("depth_metric") is None
    assert results["depth"] == results["depth_native"]
    assert results["space_info"]["calibration_applied"] is False
    assert results["space_info"]["emitted_spaces"] == ["native"]
    assert results["space_info"]["canonical_space"] == "native"


def test_metric_input_emits_only_metric_when_no_calibration_is_needed(monkeypatch):
    _patch_depth_metrics(monkeypatch)

    results = eval_mod.evaluate_depth_samples(
        dataset=_make_metric_dataset(),
        is_radial=True,
        device="cpu",
        alignment_mode="auto_affine",
    )

    assert results.get("depth_native") is None
    assert "depth_metric" in results and results["depth_metric"] is not None
    assert results["depth"] == results["depth_metric"]
    assert results["space_info"]["input_space_detected"] == "metric"
    assert results["space_info"]["metric_space_source"] == "native"
    assert results["space_info"]["emitted_spaces"] == ["metric"]
    files = results["per_file_metrics"]["children"]["Scene01"]["children"]["clone"]["files"]
    per_file = next(item["metrics"] for item in files if item["id"] == "00001")
    assert "depth_metric" in per_file
    assert "depth_native" not in per_file


def test_depth_output_contains_spatial_info(monkeypatch):
    _patch_depth_metrics(monkeypatch)

    results = eval_mod.evaluate_depth_samples(
        dataset=_make_dataset(),
        is_radial=True,
        device="cpu",
        alignment_mode="none",
    )

    assert "spatial_info" in results
    si = results["spatial_info"]
    assert si["gt_dimensions"] == {"height": 2, "width": 2}
    assert si["pred_dimensions"] == {"height": 2, "width": 2}
    assert si["method"] == "none"
    assert si["evaluated_dimensions"] == {"height": 2, "width": 2}


def test_depth_alignment_uses_p95_fit_when_sky_masking(monkeypatch):
    _patch_depth_metrics(monkeypatch)

    calls = []
    original = eval_mod.compute_scale_and_shift

    def _wrapped(pred, gt, valid_mask=None, max_gt_percentile=None):
        calls.append(max_gt_percentile)
        return original(
            pred,
            gt,
            valid_mask=valid_mask,
            max_gt_percentile=max_gt_percentile,
        )

    monkeypatch.setattr(eval_mod, "compute_scale_and_shift", _wrapped)

    eval_mod.evaluate_depth_samples(
        dataset=_make_dataset_with_segmentation(),
        is_radial=True,
        device="cpu",
        alignment_mode="affine",
        sky_mask_enabled=True,
    )

    assert calls
    assert set(calls) == {eval_mod.SKY_MASK_ALIGNMENT_MAX_GT_PERCENTILE}


def _capture_normal_angle_calls(monkeypatch):
    """Record the camera arguments the evaluator passes to normal consistency."""
    calls = []

    def _spy(pred, gt, valid_mask=None, *, return_metadata=False, **kwargs):
        calls.append(kwargs)
        angles = np.zeros(int(np.size(pred)), dtype=np.float32)
        meta = {"mean_angle": 0.0, "valid_pixels_after_erosion": angles.size}
        return (angles, meta) if return_metadata else angles

    monkeypatch.setattr(eval_mod, "compute_normal_angles", _spy)
    return calls


def test_normal_consistency_receives_sample_intrinsics(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    calls = _capture_normal_angle_calls(monkeypatch)

    eval_mod.evaluate_depth_samples(
        dataset=_make_calibrated_dataset(),
        is_radial=False,
        device="cpu",
        alignment_mode="none",
    )

    assert calls
    for kwargs in calls:
        assert kwargs["intrinsics"] is not None
        assert kwargs["intrinsics"][0, 0] == 8.0
        # process_depth() converted planar depth to radial using the same
        # intrinsics, so the unprojection has to be told about it.
        assert kwargs["is_radial"] is True


def test_depth_is_scored_on_the_gt_grid_with_its_intrinsics(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    calls = _capture_normal_angle_calls(monkeypatch)

    results = eval_mod.evaluate_depth_samples(
        dataset=_make_calibrated_dataset(gt_shape=(16, 16), pred_shape=(8, 8)),
        is_radial=False,
        device="cpu",
        alignment_mode="none",
    )

    assert calls
    for kwargs in calls:
        # The prediction was resized onto the GT grid, which the GT camera
        # already describes.
        assert kwargs["intrinsics"][0, 0] == 16.0
        assert kwargs["intrinsics"][0, 2] == 7.5
    si = results["spatial_info"]
    assert si["method"] == "resize_prediction"
    assert si["gt_dimensions"] == {"height": 16, "width": 16}
    assert si["pred_dimensions"] == {"height": 8, "width": 8}
    assert si["evaluated_dimensions"] == {"height": 16, "width": 16}


def test_depth_crop_keeps_the_prediction_grid(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    calls = _capture_normal_angle_calls(monkeypatch)

    results = eval_mod.evaluate_depth_samples(
        dataset=_make_calibrated_dataset(gt_shape=(13, 18), pred_shape=(8, 16)),
        is_radial=False,
        device="cpu",
        alignment_mode="none",
        spatial_alignment="crop",
    )

    assert calls
    for kwargs in calls:
        # A top-left crop keeps the pixel origin and so the camera.
        assert kwargs["intrinsics"][0, 0] == 18.0
        assert kwargs["intrinsics"][0, 2] == 8.5
    si = results["spatial_info"]
    assert si["method"] == "vae_crop"
    assert si["evaluated_dimensions"] == {"height": 8, "width": 16}


def test_normal_consistency_without_calibration_reports_planar_depth(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    calls = _capture_normal_angle_calls(monkeypatch)

    eval_mod.evaluate_depth_samples(
        dataset=_make_metric_dataset(),
        is_radial=False,
        device="cpu",
        alignment_mode="none",
    )

    assert calls
    for kwargs in calls:
        assert kwargs["intrinsics"] is None
        assert kwargs["is_radial"] is False


@pytest.mark.parametrize(
    "sky_depth, with_mask, expected_mae",
    [(None, True, 37.25), (50.0, False, 17.25), (50.0, True, 5.0)],
)
def test_sky_depth_reaches_all_depth_metric_outputs(
    monkeypatch, sky_depth, with_mask, expected_mae
):
    _patch_depth_metrics(monkeypatch)
    sample = {
        "id": "frame",
        "gt": np.array([[10, 20], [30, 100]], dtype=np.float32),
        "pred": np.array([[10, 20], [80, 1]], dtype=np.float32),
    }
    original_pred = sample["pred"].copy()
    if with_mask:
        sample["pred_sky_mask"] = np.array([[False, False], [False, True]])
    result = eval_mod.evaluate_depth_samples(
        _DummyDepthDataset([sample]), is_radial=True, device="cpu",
        num_workers=0, alignment_mode="none", sky_depth=sky_depth,
        benchmark_depth_range=(1.0, 200.0),
    )

    assert result["depth_metric"]["standard"]["pixel_pool"]["mae"] == expected_mae
    assert result["depth_metric"]["image_quality"]["lpips"] == expected_mae
    assert result["depth_metric"]["image_quality"]["fid"] == expected_mae
    per_file = result["per_file_metrics"]["files"][0]["metrics"]["depth_metric"]
    assert per_file["standard"]["mae"] == expected_mae
    benchmark = result["depth_benchmark"]["metric"]["all"]
    assert benchmark["standard"]["pixel_pool"]["mae"] == expected_mae
    np.testing.assert_array_equal(sample["pred"], original_pred)


def test_predicted_sky_is_filled_after_affine_fit(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    sample = {
        "id": "frame",
        "gt": np.array([[10, 20], [30, 100]], dtype=np.float32),
        "pred": np.array([[0.1, 0.2], [0.3, 0.9]], dtype=np.float32),
        "pred_sky_mask": np.array([[[False, False], [False, True]]]),
    }
    calls = []
    original = eval_mod.compute_standard_depth_metrics

    def capture(pred, gt, **kwargs):
        calls.append((pred.copy(), gt.copy()))
        return original(pred, gt, **kwargs)

    monkeypatch.setattr(eval_mod, "compute_standard_depth_metrics", capture)
    result = eval_mod.evaluate_depth_samples(
        _DummyDepthDataset([sample]), is_radial=True, device="cpu",
        num_workers=0, sky_depth=25.0,
    )

    assert result["space_info"]["input_space_detected"] == "normalized"
    assert result["space_info"]["calibration_applied"]
    assert len(calls) == 2
    np.testing.assert_allclose(calls[0][0], [[0.1, 0.2], [0.3, 25.0]])
    np.testing.assert_allclose(calls[1][0], [[10, 20], [25, 25]], atol=1e-5)
    np.testing.assert_array_equal(calls[1][1], [[10, 20], [25, 25]])
    assert result["depth_metric"]["standard"]["pixel_pool"]["mae"] < 1e-5


def test_sky_depth_fills_after_planar_to_radial_conversion(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    sample = {
        "id": "frame",
        "gt": np.array([[2, 20], [20, 20]], dtype=np.float32),
        "pred": np.array([[2, 1], [20, 20]], dtype=np.float32),
        "calibration": np.eye(3, dtype=np.float32),
        "pred_sky_mask": np.array([[False, True], [False, False]]),
    }
    result = eval_mod.evaluate_depth_samples(
        _DummyDepthDataset([sample]), is_radial=False, device="cpu",
        num_workers=0, alignment_mode="none", sky_depth=10.0,
    )
    assert result["depth_metric"]["standard"]["pixel_pool"]["mae"] == 0.0


def test_prediction_sky_fill_still_respects_gt_sky_exclusion(monkeypatch):
    _patch_depth_metrics(monkeypatch)
    sample = {
        "id": "frame",
        "gt": np.array([[10, 20], [30, 40]], dtype=np.float32),
        "pred": np.array([[10, 20], [30, 1]], dtype=np.float32),
        "pred_sky_mask": np.array([[False, False], [False, True]]),
        "segmentation": np.array([[False, False], [False, True]]),
    }
    result = eval_mod.evaluate_depth_samples(
        _DummyDepthDataset([sample]), is_radial=True, device="cpu",
        num_workers=0, alignment_mode="none", sky_depth=50.0, sky_mask_enabled=True,
    )
    assert result["depth_metric"]["standard"]["pixel_pool"]["mae"] == 0.0


@pytest.mark.parametrize("has_sky, warned", [(False, True), (True, False)])
def test_sky_masking_that_masks_nothing_is_reported(
    monkeypatch, capsys, has_sky, warned
):
    # A wrong 'skyclass' in the segmentation head decodes to masks without sky.
    _patch_depth_metrics(monkeypatch)
    sample = {
        "id": "frame",
        "gt": np.array([[10, 20], [30, 40]], dtype=np.float32),
        "pred": np.array([[10, 20], [30, 40]], dtype=np.float32),
        "segmentation": np.array([[False, False], [False, has_sky]]),
    }
    eval_mod.evaluate_depth_samples(
        _DummyDepthDataset([sample]), is_radial=True, device="cpu",
        num_workers=0, alignment_mode="none", sky_mask_enabled=True,
    )
    out = capsys.readouterr().out
    assert ("--mask-sky found no sky in any of the 1 depth samples" in out) is warned


@pytest.mark.parametrize("sky_depth", [None, 50.0])
def test_cli_uses_prediction_sky_mask_and_records_provenance(
    monkeypatch, indexed_sky_prediction, tmp_path, sky_depth
):
    _patch_depth_metrics(monkeypatch)
    paths = indexed_sky_prediction
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "gt": {"depth": {"path": paths["gt"]}},
        "datasets": [{
            "name": "sky_prediction",
            "depth": {"path": paths["pred"]},
            "sky_mask": {"path": paths["sky_mask"]},
        }],
    }))
    argv = [
        "euler-eval", str(config_path), "--device", "cpu", "--num-workers", "0",
        "--no-sanity-check", "--depth-alignment", "none",
    ]
    if sky_depth is not None:
        argv.extend(["--sky-depth", str(sky_depth)])
    monkeypatch.setattr(cli.sys, "argv", argv)
    cli.main()

    saved = read_eval_json(paths["pred"])
    expected_mae = 5.0 if sky_depth is not None else 37.25
    assert saved["depth"]["eval"]["metric"]["standard"]["pixel_pool"]["mae"] == expected_mae
    assert saved["meta"]["eval_params"].get("sky_depth") == sky_depth
    if sky_depth is not None:
        assert saved["meta"]["pred"]["sky_mask"] == {"path": paths["sky_mask"]}
