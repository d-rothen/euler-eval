"""Tests for RGB output structure with dataset-level FID."""

from pathlib import Path

import numpy as np
import pytest

import euler_eval.evaluators as eval_mod
import euler_eval.metrics.fid_kid as fid_mod


class _DummyRGBDataset:
    def __init__(self, samples):
        self._samples = samples

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return self._samples[idx]

    def modality_paths(self):
        return {"gt": "gt", "pred": "pred"}


class _DummyLPIPS:
    def __init__(self, device="cpu"):
        self.device = device

    def compute(self, pred, gt):
        return float(np.mean(np.abs(pred - gt)))


def _make_dataset():
    base = np.linspace(0.0, 1.0, 8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
    gt_a = base
    pred_a = np.clip(base * 0.9, 0.0, 1.0)
    gt_b = np.flip(base, axis=1).copy()
    pred_b = np.clip(gt_b * 0.8 + 0.05, 0.0, 1.0)
    return _DummyRGBDataset(
        [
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
    )


def test_rgb_output_contains_dataset_fid(monkeypatch):
    calls = []

    class _DummyFIDKID:
        def __init__(self, device="cpu"):
            self.device = device

        def compute_rgb_fid(self, all_gt, all_pred, batch_size, num_workers):
            calls.append((len(all_gt), len(all_pred), batch_size, num_workers))
            return 0.123

    monkeypatch.setattr(eval_mod, "RGBLPIPSMetric", _DummyLPIPS)
    monkeypatch.setattr(eval_mod, "FIDKIDMetric", _DummyFIDKID)
    monkeypatch.setattr(eval_mod, "tqdm", lambda x, *a, **kw: x)

    results = eval_mod.evaluate_rgb_samples(
        dataset=_make_dataset(),
        device="cpu",
    )

    assert results["rgb"]["image_quality"]["fid"] == pytest.approx(0.123)
    assert "fid" not in results["per_file_metrics"]["children"]["Scene01"]["children"][
        "clone"
    ]["files"][0]["metrics"]["rgb"]["image_quality"]
    assert calls == [(2, 2, 16, 4)]


def test_rgb_clean_fid_backend_bypasses_builtin_metric(monkeypatch):
    calls = []

    class _BuiltinShouldNotBeUsed:
        def __init__(self, device="cpu"):
            raise AssertionError("builtin FID backend should not be initialized")

    def _fake_clean_fid(
        gt_dir,
        pred_dir,
        *,
        mode,
        batch_size,
        num_workers,
        device,
        verbose,
    ):
        calls.append((Path(gt_dir).is_dir(), Path(pred_dir).is_dir(), mode, batch_size, num_workers, device))
        return 0.456

    monkeypatch.setattr(eval_mod, "RGBLPIPSMetric", _DummyLPIPS)
    monkeypatch.setattr(eval_mod, "FIDKIDMetric", _BuiltinShouldNotBeUsed)
    monkeypatch.setattr(eval_mod, "compute_clean_fid", _fake_clean_fid)
    monkeypatch.setattr(eval_mod, "tqdm", lambda x, *a, **kw: x)

    results = eval_mod.evaluate_rgb_samples(
        dataset=_make_dataset(),
        device="cpu",
        fid_backend="clean-fid",
    )

    assert results["rgb"]["image_quality"]["fid"] == pytest.approx(0.456)
    assert calls == [(True, True, "clean", 16, 4, "cpu")]


def test_prepare_clean_fid_inception_cache_uses_env_location(monkeypatch, tmp_path):
    cache_dir = tmp_path / "cleanfid-cache"
    target_dir = tmp_path / "target"
    model_path = cache_dir / "inception-2015-12-05.pt"

    class _DummyDownloads:
        @staticmethod
        def check_download_inception(path):
            cache_path = Path(path)
            cache_path.mkdir(parents=True, exist_ok=True)
            model_path.write_bytes(b"dummy-model")
            return str(model_path)

    monkeypatch.setenv("CLEANFID_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(fid_mod, "_get_clean_fid_model_target_dir", lambda: target_dir)

    fid_mod._prepare_clean_fid_inception_cache(_DummyDownloads)

    staged = target_dir / "inception-2015-12-05.pt"
    assert staged.exists()
    assert staged.read_bytes() == b"dummy-model"
