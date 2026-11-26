"""Tests for sparse pointcloud depth projection and evaluation."""

import numpy as np
import pytest

from euler_eval.data import (
    compose_sensor_to_camera_extrinsics,
    project_point_cloud_to_depth_map,
    to_numpy_extrinsics,
    to_numpy_point_cloud,
)
from euler_eval.evaluators import evaluate_sparse_depth_samples


def test_to_numpy_point_cloud_accepts_extra_columns():
    cloud = np.array([[1.0, 2.0, 3.0, 0.5, 4.0, 0.0]], dtype=np.float64)

    result = to_numpy_point_cloud(cloud)

    assert result.shape == (1, 6)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[:, :3], cloud[:, :3])


def test_to_numpy_extrinsics_expands_3x4_matrix():
    transform = np.eye(3, 4, dtype=np.float32)

    result = to_numpy_extrinsics(transform)

    assert result.shape == (4, 4)
    np.testing.assert_array_equal(result[3], np.array([0.0, 0.0, 0.0, 1.0]))


def test_compose_sensor_to_camera_extrinsics_uses_lidar_and_camera_poses():
    lidar_to_world = np.eye(4, dtype=np.float32)
    lidar_to_world[0, 3] = 12.0
    camera_to_world = np.eye(4, dtype=np.float32)
    camera_to_world[0, 3] = 10.0

    result = compose_sensor_to_camera_extrinsics(
        lidar_to_world,
        camera_to_world,
    )

    expected = np.eye(4, dtype=np.float32)
    expected[0, 3] = 2.0
    np.testing.assert_allclose(result, expected)


def test_project_point_cloud_to_depth_map_uses_nearest_point_per_pixel():
    intrinsics = np.eye(3, dtype=np.float32)
    extrinsics = np.eye(4, dtype=np.float32)
    point_cloud = np.array(
        [
            [4.0, 4.0, 4.0, 0.0],  # Same pixel as next point, farther away.
            [2.0, 2.0, 2.0, 0.0],
            [4.0, 2.0, 2.0, 0.0],
            [1.0, 1.0, -1.0, 0.0],  # Behind camera.
            [20.0, 20.0, 1.0, 0.0],  # Outside image.
        ],
        dtype=np.float32,
    )

    depth, mask, meta = project_point_cloud_to_depth_map(
        point_cloud,
        intrinsics,
        extrinsics,
        image_shape=(3, 3),
    )

    assert int(mask.sum()) == 2
    assert meta["input_points"] == 5
    assert meta["projected_pixels"] == 2
    assert mask[1, 1]
    assert mask[1, 2]
    np.testing.assert_allclose(depth[1, 1], np.sqrt(12.0), rtol=1e-6)
    np.testing.assert_allclose(depth[1, 2], np.sqrt(24.0), rtol=1e-6)


class _OneSampleSparseDataset:
    def __init__(self):
        self.intrinsics = np.eye(3, dtype=np.float32)
        self.extrinsics = np.eye(4, dtype=np.float32)
        self.point_cloud = np.array(
            [
                [2.0, 2.0, 2.0, 0.0],
                [4.0, 2.0, 2.0, 0.0],
            ],
            dtype=np.float32,
        )
        self.pred = np.zeros((3, 3), dtype=np.float32)
        self.pred[1, 1] = np.sqrt(12.0)
        self.pred[1, 2] = np.sqrt(24.0)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return {
            "id": "000000",
            "full_id": "/000000",
            "gt": self.point_cloud,
            "pred": self.pred,
            "intrinsics": {"intrinsics": self.intrinsics},
            "camera_extrinsics": {"lidar2rgb": self.extrinsics},
        }

    def modality_paths(self):
        return {"gt": {"path": "/gt"}, "pred": {"path": "/pred"}}


class _ZeroValidSparseDataset(_OneSampleSparseDataset):
    def __init__(self):
        super().__init__()
        self.pred = np.zeros((3, 3), dtype=np.float32)


class _RelativeSparseDataset(_OneSampleSparseDataset):
    def __init__(self):
        super().__init__()
        self.pred = np.zeros((3, 3), dtype=np.float32)
        self.pred[1, 1] = (np.sqrt(12.0) - 3.0) / 2.0
        self.pred[1, 2] = (np.sqrt(24.0) - 3.0) / 2.0


class _AffineSparseDataset(_OneSampleSparseDataset):
    def __init__(self):
        super().__init__()
        self.pred = np.zeros((3, 3), dtype=np.float32)
        self.pred[1, 1] = np.sqrt(12.0) * 10.0 + 7.0
        self.pred[1, 2] = np.sqrt(24.0) * 10.0 + 7.0


class _SeparateSensorPoseSparseDataset(_OneSampleSparseDataset):
    def __init__(self):
        super().__init__()
        self.point_cloud = np.array([[0.0, 1.0, 1.0, 0.0]], dtype=np.float32)
        self.camera_extrinsics = np.eye(4, dtype=np.float32)
        self.camera_extrinsics[0, 3] = 10.0
        self.lidar_extrinsics = np.eye(4, dtype=np.float32)
        self.lidar_extrinsics[0, 3] = 12.0
        self.pred = np.zeros((3, 3), dtype=np.float32)
        self.pred[1, 2] = np.sqrt(6.0)

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return {
            "id": "000000",
            "full_id": "/000000",
            "gt": self.point_cloud,
            "pred": self.pred,
            "intrinsics": {"intrinsics": self.intrinsics},
            "camera_extrinsics": {"camera_pose": self.camera_extrinsics},
            "lidar_extrinsics": {"lidar_pose": self.lidar_extrinsics},
        }


class _SharedCalibrationSparseDataset(_SeparateSensorPoseSparseDataset):
    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return {
            "id": "000000",
            "full_id": "/000000",
            "gt": self.point_cloud,
            "pred": self.pred,
            "intrinsics": {"intrinsics": self.intrinsics},
            "camera_extrinsics": {
                "calib": {
                    "extrinsics": {
                        "lidar2ego": self.lidar_extrinsics,
                        "rgb2ego": self.camera_extrinsics,
                    }
                }
            },
        }


def test_sparse_depth_eval_reports_only_pointwise_depth_metrics():
    dataset = _OneSampleSparseDataset()

    result = evaluate_sparse_depth_samples(
        dataset,
        pred_is_radial=True,
        num_workers=0,
        alignment_mode="none",
    )

    metrics = result["sparse_depth_metric"]
    assert result["dataset_info"]["projected_pixels"] == 2
    assert result["dataset_info"]["evaluated_pixels"] == 2
    assert "image_quality" not in metrics
    assert "geometric_metrics" not in metrics
    np.testing.assert_allclose(metrics["standard"]["pixel_pool"]["absrel"], 0.0)
    np.testing.assert_allclose(metrics["standard"]["pixel_pool"]["delta1"], 1.0)
    np.testing.assert_allclose(metrics["depth_metrics"]["rmse"]["median"], 0.0)


def test_sparse_depth_eval_composes_separate_lidar_and_camera_poses():
    result = evaluate_sparse_depth_samples(
        _SeparateSensorPoseSparseDataset(),
        pred_is_radial=True,
        num_workers=0,
        alignment_mode="none",
    )

    assert result["dataset_info"]["projected_pixels"] == 1
    assert result["dataset_info"]["evaluated_pixels"] == 1
    assert (
        result["spatial_info"]["extrinsics_source"]
        == "composed_lidar_and_camera_sensor_poses"
    )
    np.testing.assert_allclose(
        result["sparse_depth_metric"]["depth_metrics"]["rmse"]["median"],
        0.0,
        atol=1e-6,
    )


def test_sparse_depth_eval_composes_sensor_poses_from_shared_calibration():
    result = evaluate_sparse_depth_samples(
        _SharedCalibrationSparseDataset(),
        pred_is_radial=True,
        num_workers=0,
        alignment_mode="none",
    )

    assert result["dataset_info"]["projected_pixels"] == 1
    assert (
        result["spatial_info"]["extrinsics_source"]
        == "composed_lidar_and_camera_sensor_poses"
    )
    np.testing.assert_allclose(
        result["sparse_depth_metric"]["depth_metrics"]["rmse"]["median"],
        0.0,
        atol=1e-6,
    )


def test_sparse_depth_eval_auto_affine_aligns_relative_depth():
    result = evaluate_sparse_depth_samples(
        _RelativeSparseDataset(),
        pred_is_radial=True,
        num_workers=0,
        alignment_mode="auto_affine",
    )

    assert result["space_info"]["input_space_detected"] == "normalized"
    assert result["space_info"]["calibration_applied"] is True
    assert result["space_info"]["emitted_spaces"] == ["native", "metric"]

    native_rmse = result["sparse_depth_native"]["depth_metrics"]["rmse"]["median"]
    metric_rmse = result["sparse_depth_metric"]["depth_metrics"]["rmse"]["median"]
    assert metric_rmse < native_rmse
    np.testing.assert_allclose(metric_rmse, 0.0, atol=1e-6)

    per_file = result["per_file_metrics"]["files"][0]["metrics"]
    assert "sparse_depth_native" in per_file
    assert "sparse_depth_metric" in per_file
    assert (
        per_file["sparse_depth_metric"]["depth_metrics"]["rmse"]
        < per_file["sparse_depth_native"]["depth_metrics"]["rmse"]
    )


def test_sparse_depth_eval_auto_affine_uses_declared_affine_depth_hint():
    result = evaluate_sparse_depth_samples(
        _AffineSparseDataset(),
        pred_is_radial=True,
        num_workers=0,
        alignment_mode="auto_affine",
        input_space_hint="affine",
    )

    assert result["space_info"]["input_space_detected"] == "affine"
    assert result["space_info"]["calibration_applied"] is True

    native_rmse = result["sparse_depth_native"]["depth_metrics"]["rmse"]["median"]
    metric_rmse = result["sparse_depth_metric"]["depth_metrics"]["rmse"]["median"]
    assert metric_rmse < native_rmse
    np.testing.assert_allclose(metric_rmse, 0.0, atol=1e-5)


def test_sparse_depth_per_file_reports_zero_valid_support():
    result = evaluate_sparse_depth_samples(
        _ZeroValidSparseDataset(),
        pred_is_radial=True,
        num_workers=0,
        alignment_mode="none",
    )

    assert result["dataset_info"]["projected_pixels"] == 2
    assert result["dataset_info"]["evaluated_pixels"] == 0

    per_file = result["per_file_metrics"]["files"][0]["metrics"]["sparse_depth"]
    assert per_file["depth_metrics"]["valid_pixel_count"] == 0
    assert per_file["depth_metrics"]["absrel"] is None
    assert per_file["depth_metrics"]["rmse"] is None


@pytest.mark.parametrize("with_mask", [False, True])
def test_sparse_depth_caps_only_projected_pixels_and_fills_predicted_sky(with_mask):
    sample = _OneSampleSparseDataset()[0]
    sample["pred"][1, 1] = 20.0
    sample["pred"][1, 2] = np.nan if with_mask else 10.0
    if with_mask:
        sample["pred_sky_mask"] = np.ones((1, 3, 3), dtype=bool)
    result = evaluate_sparse_depth_samples(
        [sample], pred_is_radial=True, num_workers=0,
        alignment_mode="none", sky_depth=3.0, benchmark_depth_range=(1.0, 5.0),
    )
    assert result["dataset_info"]["evaluated_pixels"] == 2
    assert result["sparse_depth_metric"]["standard"]["pixel_pool"]["mae"] == 0.0
    per_file = result["per_file_metrics"]["files"][0]["metrics"]["sparse_depth_metric"]
    assert per_file["depth_metrics"]["valid_pixel_count"] == 2
    assert per_file["standard"]["mae"] == 0.0
    benchmark = result["sparse_depth_benchmark"]["metric"]["all"]
    assert benchmark["standard"]["pixel_pool"]["mae"] == 0.0
