"""Regression tests for modality-atomic sparse pointcloud evaluations."""

import json
import sys
import zipfile
from unittest.mock import Mock

import pytest

from euler_eval import cli
from tests.test_protocol import EXPECTED_KEYS, assert_valid_protocol


def _sparse_depth_results():
    return {
        "sparse_depth_native": None,
        "sparse_depth_metric": {
            "standard": {"image_mean": {"absrel": 0.1}},
        },
        "sparse_depth_benchmark": None,
        "dataset_info": {"num_pairs": 1},
        "space_info": {
            "input_space_detected": "metric",
            "metric_space_source": "native",
            "calibration_mode": "auto_affine",
            "calibration_applied": False,
            "emitted_spaces": ["metric"],
            "canonical_space": "metric",
        },
        "spatial_info": {},
        "per_file_metrics": {
            "files": [
                {
                    "id": "frame-1",
                    "metrics": {
                        "sparse_depth_metric": {
                            "standard": {"image_mean": {"absrel": 0.1}}
                        }
                    },
                }
            ]
        },
    }


def _sparse_points_3d_results():
    return {
        "points_3d_native": {
            "point_error": {"image_mean": {"mae3d": 0.2}},
        },
        "points_3d_metric": None,
        "dataset_info": {
            "num_pairs": 1,
            "fov_domain": "sfov",
            "threshold_deg": 15.0,
        },
        "space_info": {
            "input_space_detected": "metric",
            "metric_space_source": None,
            "calibration_mode": "auto_affine",
            "calibration_applied": False,
            "emitted_spaces": ["native"],
            "canonical_space": "native",
        },
        "spatial_info": {},
        "per_file_metrics": {
            "files": [
                {
                    "id": "frame-1",
                    "metrics": {
                        "points_3d_native": {
                            "point_error": {"image_mean": {"mae3d": 0.2}}
                        }
                    },
                }
            ]
        },
    }


def test_depth_modality_writes_only_sparse_depth_metrics(tmp_path, monkeypatch, capsys):
    """A depth prediction must not trigger an implicit points-3D evaluation."""
    gt_archive = tmp_path / "gt.zip"
    pred_archive = tmp_path / "depth.zip"
    for archive in (gt_archive, pred_archive):
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("placeholder", b"data")

    config = {
        "gt": {
            "sparse_depth": {"path": f"{gt_archive}#scope=sparse_depth"},
            "intrinsics": {"path": f"{gt_archive}#scope=intrinsics"},
            "camera_extrinsics": {"path": f"{gt_archive}#scope=camera_extrinsics"},
        },
        "datasets": [
            {
                "name": "model",
                "depth": {"path": str(pred_archive)},
            }
        ],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    dataset = [object()]
    monkeypatch.setattr(
        cli,
        "build_sparse_depth_eval_dataset",
        lambda **kwargs: dataset,
    )
    monkeypatch.setattr(
        cli,
        "get_sparse_depth_metadata",
        lambda _dataset: {"pred_radial_depth": False},
    )
    monkeypatch.setattr(
        cli,
        "evaluate_sparse_depth_samples",
        lambda **kwargs: _sparse_depth_results(),
    )
    points_3d_evaluator = Mock(
        side_effect=AssertionError("depth must not be evaluated as points_3d")
    )
    monkeypatch.setattr(cli, "evaluate_points_3d_sparse_samples", points_3d_evaluator)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "euler-eval",
            str(config_path),
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--no-sanity-check",
        ],
    )

    cli.main()

    with zipfile.ZipFile(pred_archive) as zf:
        names = zf.namelist()
        assert [n for n in names if n.endswith(".json")] == [".eval/eval.json"]
        payload = json.loads(zf.read(".eval/eval.json"))

    # One metric root per prediction modality: the task and the GT reference
    # (not a second spelling of depth) say that the GT was a sparse cloud.
    assert payload["metricSet"]["metricNamespace"] == "depth.eval"
    assert payload["meta"]["task"] == "depth.sparse"
    assert payload["meta"]["modality"] == "depth"
    assert payload["meta"]["modality_id"] == "geometry.camera.depth"
    assert payload["meta"]["gt"]["modality"] == "sparse_depth"
    assert payload["meta"]["gt"]["modality_id"] == "geometry.scene.points"
    assert payload["meta"]["layout_version"] == "1.0"
    protocol = payload["protocol"]
    assert_valid_protocol(protocol)
    assert protocol["task"] == "depth.sparse"
    parameters = protocol["parameters"]
    assert set(parameters) == EXPECTED_KEYS["depth.sparse"]
    assert protocol["references"]["gt"]["modality"] == "sparse_depth"
    assert protocol["population"]["count"] == 1
    assert protocol["population"]["accounting"] == {"paired": 1}
    assert parameters["depth.alignment.mode"] == "auto_affine"
    assert parameters["spatial.method"] == "pointcloud_projection"
    assert "additionalMetricSets" not in payload["metricSet"]
    assert "depth" in payload
    assert "points3d" not in payload
    file_metrics = payload["per_file_metrics"]["files"][0]["metrics"]
    assert set(file_metrics) == {"depth"}
    points_3d_evaluator.assert_not_called()

    output = capsys.readouterr().out
    assert f"Sparse depth results queued for: {pred_archive}/.eval/eval.json" in output
    assert f"Writing 1 result file into {pred_archive}" in output
    assert "[POINTS_3D · SPARSE]" not in output
    assert "Points-3D (sparse GT) results" not in output


def test_points_3d_modality_writes_only_points_3d_metrics(
    tmp_path, monkeypatch, capsys
):
    """Sparse points-3D metrics require an explicit points_3d prediction."""
    gt_archive = tmp_path / "gt.zip"
    pred_archive = tmp_path / "points_3d.zip"
    for archive in (gt_archive, pred_archive):
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("placeholder", b"data")

    config = {
        "gt": {
            "sparse_depth": {"path": f"{gt_archive}#scope=sparse_depth"},
            "intrinsics": {"path": f"{gt_archive}#scope=intrinsics"},
            "camera_extrinsics": {"path": f"{gt_archive}#scope=camera_extrinsics"},
        },
        "datasets": [
            {
                "name": "model",
                "points_3d": {"path": str(pred_archive)},
            }
        ],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    dataset = [object()]
    monkeypatch.setattr(
        cli,
        "build_points_3d_sparse_eval_dataset",
        lambda **kwargs: dataset,
    )
    monkeypatch.setattr(
        cli,
        "get_points_3d_metadata",
        lambda _dataset: {"fov_domain": None},
    )
    monkeypatch.setattr(
        cli,
        "evaluate_points_3d_sparse_samples",
        lambda **kwargs: _sparse_points_3d_results(),
    )
    sparse_depth_evaluator = Mock(
        side_effect=AssertionError("points_3d must not be evaluated as depth")
    )
    monkeypatch.setattr(cli, "evaluate_sparse_depth_samples", sparse_depth_evaluator)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "euler-eval",
            str(config_path),
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--no-sanity-check",
        ],
    )

    cli.main()

    with zipfile.ZipFile(pred_archive) as zf:
        names = zf.namelist()
        assert [n for n in names if n.endswith(".json")] == [".eval/eval.json"]
        payload = json.loads(zf.read(".eval/eval.json"))

    assert payload["metricSet"]["metricNamespace"] == "points3d.eval"
    protocol = payload["protocol"]
    assert_valid_protocol(protocol)
    assert protocol["task"] == "points3d.sparse"
    parameters = protocol["parameters"]
    assert set(parameters) == EXPECTED_KEYS["points3d.sparse"]
    assert protocol["references"]["gt"]["modality"] == "sparse_depth"
    assert parameters["points3d.alignment.mode"] == "auto"
    assert parameters["rays.rho_a.threshold_deg"] == 15.0
    assert "additionalMetricSets" not in payload["metricSet"]
    assert "points3d" in payload
    assert "depth" not in payload
    assert payload["meta"]["task"] == "points3d.sparse"
    assert payload["meta"]["gt"]["modality"] == "sparse_depth"
    file_metrics = payload["per_file_metrics"]["files"][0]["metrics"]
    assert set(file_metrics) == {"points3d"}
    sparse_depth_evaluator.assert_not_called()

    output = capsys.readouterr().out
    assert "[SPARSE_DEPTH]" not in output
    assert "[POINTS_3D · SPARSE] Evaluating" in output
    assert (
        f"Points-3D (sparse GT) results queued for: {pred_archive}/.eval/eval.json"
        in output
    )


def _write_archives(tmp_path, *names):
    paths = []
    for name in names:
        archive = tmp_path / name
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("placeholder", b"data")
        paths.append(archive)
    return paths


def _run_cli(monkeypatch, tmp_path, config):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["euler-eval", str(config_path), "--device", "cpu", "--num-workers", "0",
         "--no-sanity-check"],
    )
    cli.main()


def test_sparse_gt_scores_a_point_map_once_and_never_overwrites_it(
    tmp_path, monkeypatch, capsys
):
    """gt.sparse_depth + gt.depth + intrinsics used to run points3d.dense *and*
    points3d.sparse into the same ``.eval/eval.json``: the sparse file silently
    replaced the dense one. Now the point map is scored against the cloud only.
    """
    gt_archive, pred_archive = _write_archives(tmp_path, "gt.zip", "points_3d.zip")
    config = {
        "gt": {
            "depth": {"path": f"{gt_archive}#scope=depth"},  # e.g. for RGB depth bins
            "sparse_depth": {"path": f"{gt_archive}#scope=sparse_depth"},
            "intrinsics": {"path": f"{gt_archive}#scope=intrinsics"},
            "camera_extrinsics": {"path": f"{gt_archive}#scope=camera_extrinsics"},
        },
        "datasets": [{"name": "model", "points_3d": {"path": str(pred_archive)}}],
    }
    dense_evaluator = Mock(
        side_effect=AssertionError("points3d.dense must not run next to sparse GT")
    )
    monkeypatch.setattr(cli, "evaluate_points_3d_samples", dense_evaluator)
    monkeypatch.setattr(cli, "build_points_3d_sparse_eval_dataset", lambda **kw: [object()])
    monkeypatch.setattr(cli, "get_points_3d_metadata", lambda _dataset: {"fov_domain": None})
    monkeypatch.setattr(
        cli, "evaluate_points_3d_sparse_samples", lambda **kw: _sparse_points_3d_results()
    )

    _run_cli(monkeypatch, tmp_path, config)

    dense_evaluator.assert_not_called()
    with zipfile.ZipFile(pred_archive) as zf:
        written = [n for n in zf.namelist() if n.endswith(".json")]
        payload = json.loads(zf.read(".eval/eval.json"))
    assert written == [".eval/eval.json"]
    assert payload["meta"]["task"] == payload["protocol"]["task"] == "points3d.sparse"
    output = capsys.readouterr().out
    assert output.count("results queued for") == 1


def test_sparse_and_explicit_point_gt_are_rejected_together():
    with pytest.raises(ValueError, match="gt.sparse_depth and gt.points_3d"):
        cli.validate_gt_config(
            {
                "sparse_depth": {"path": "/nonexistent"},
                "points_3d": {"path": "/nonexistent"},
                "intrinsics": {"path": "/nonexistent"},
                "camera_extrinsics": {"path": "/nonexistent"},
            }
        )


def test_two_results_files_never_share_a_path(tmp_path, monkeypatch):
    """An output_file shared by two evaluated modalities stops the run before
    anything is written, instead of keeping whichever was written last."""
    gt_archive, pred_archive = _write_archives(tmp_path, "gt.zip", "pred.zip")
    shared = tmp_path / "results.json"
    config = {
        "gt": {
            "sparse_depth": {"path": f"{gt_archive}#scope=sparse_depth"},
            "intrinsics": {"path": f"{gt_archive}#scope=intrinsics"},
            "camera_extrinsics": {"path": f"{gt_archive}#scope=camera_extrinsics"},
        },
        "datasets": [
            {
                "name": "model",
                "depth": {"path": f"{pred_archive}#scope=depth"},
                "points_3d": {"path": f"{pred_archive}#scope=points_3d"},
                "output_file": str(shared),
            }
        ],
    }
    monkeypatch.setattr(cli, "build_sparse_depth_eval_dataset", lambda **kw: [object()])
    monkeypatch.setattr(
        cli, "get_sparse_depth_metadata", lambda _dataset: {"pred_radial_depth": False}
    )
    monkeypatch.setattr(
        cli, "evaluate_sparse_depth_samples", lambda **kw: _sparse_depth_results()
    )
    monkeypatch.setattr(cli, "build_points_3d_sparse_eval_dataset", lambda **kw: [object()])
    monkeypatch.setattr(cli, "get_points_3d_metadata", lambda _dataset: {"fov_domain": None})
    monkeypatch.setattr(
        cli, "evaluate_points_3d_sparse_samples", lambda **kw: _sparse_points_3d_results()
    )

    with pytest.raises(ValueError, match="would both be written to"):
        _run_cli(monkeypatch, tmp_path, config)
    assert not shared.exists()
