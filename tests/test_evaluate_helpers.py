"""Tests for evaluate.py helper functions: sky mask, intrinsics, hierarchy."""

import numpy as np
import torch

from euler_eval.evaluators import (
    _apply_sky_depth,
    _extract_hierarchy,
    _get_intrinsics_K,
    _get_prediction_sky_mask,
    _get_sky_mask,
    _SkyMaskCoverage,
)

# ---------------------------------------------------------------------------
# _get_sky_mask
# ---------------------------------------------------------------------------


class TestGetSkyMask:
    def test_returns_none_when_no_segmentation(self):
        sample = {"gt": None, "pred": None}
        assert _get_sky_mask(sample) is None

    def test_returns_none_when_segmentation_is_empty_dict(self):
        sample = {"segmentation": {}}
        assert _get_sky_mask(sample) is None

    def test_from_hierarchical_dict(self):
        """Segmentation from hierarchical modality is a dict {file_id: mask}."""
        sky = np.array([[True, False], [False, True]], dtype=bool)
        sample = {"segmentation": {"scene_mask": sky}}
        result = _get_sky_mask(sample)
        assert result is not None
        # Inverted: True where NOT sky
        expected = ~sky
        np.testing.assert_array_equal(result, expected)

    def test_from_direct_array(self):
        """Segmentation as a direct numpy array (non-hierarchical)."""
        sky = np.array([[True, True], [False, False]], dtype=bool)
        sample = {"segmentation": sky}
        result = _get_sky_mask(sample)
        expected = ~sky
        np.testing.assert_array_equal(result, expected)

    def test_from_tensor_1hw(self):
        """Segmentation as a (1, H, W) tensor from GPU loader."""
        sky_np = np.array([[True, False], [True, False]], dtype=bool)
        sky_tensor = torch.from_numpy(sky_np).unsqueeze(0)  # (1, 2, 2)
        sample = {"segmentation": {"mask_id": sky_tensor}}
        result = _get_sky_mask(sample)
        expected = ~sky_np
        np.testing.assert_array_equal(result, expected)

    def test_all_sky(self):
        """All-sky mask should return all-False valid mask."""
        sky = np.ones((3, 3), dtype=bool)
        sample = {"segmentation": sky}
        result = _get_sky_mask(sample)
        assert not result.any()

    def test_no_sky(self):
        """No-sky mask should return all-True valid mask."""
        sky = np.zeros((3, 3), dtype=bool)
        sample = {"segmentation": sky}
        result = _get_sky_mask(sample)
        assert result.all()

    def test_uses_the_entry_of_the_sample_id(self):
        """With several entries, the sample's own frame is used, not the first."""
        sky_a = np.array([[True, False]], dtype=bool)
        sky_b = np.array([[False, True]], dtype=bool)
        sample = {"id": "b", "segmentation": {"a": sky_a, "b": sky_b}}
        np.testing.assert_array_equal(_get_sky_mask(sample), ~sky_b)

    def test_ambiguous_entries_mask_nothing(self):
        """Several entries without the sample's ID: no other frame's sky."""
        sky_a = np.array([[True, False]], dtype=bool)
        sky_b = np.array([[False, True]], dtype=bool)
        sample = {"id": "c", "segmentation": {"a": sky_a, "b": sky_b}}
        assert _get_sky_mask(sample) is None


# ---------------------------------------------------------------------------
# _SkyMaskCoverage
# ---------------------------------------------------------------------------


class TestSkyMaskCoverage:
    def test_warns_when_no_sample_has_sky(self, capsys):
        coverage = _SkyMaskCoverage()
        coverage.add(np.ones((2, 2), dtype=bool))  # all valid: no sky
        coverage.add(None)  # no segmentation matched the sample
        coverage.warn_if_empty("depth")
        out = capsys.readouterr().out
        assert "--mask-sky found no sky in any of the 2 depth samples" in out
        assert "'skyclass'" in out

    def test_silent_when_any_sample_has_sky(self, capsys):
        coverage = _SkyMaskCoverage()
        coverage.add(np.ones((2, 2), dtype=bool))
        coverage.add(np.array([[False, True], [True, True]]))
        coverage.warn_if_empty("depth")
        assert capsys.readouterr().out == ""

    def test_reports_samples_without_their_own_segmentation(self, capsys):
        coverage = _SkyMaskCoverage()
        coverage.add(np.array([[False, True], [True, True]]))
        coverage.add(None)
        coverage.warn_if_empty("depth")
        out = capsys.readouterr().out
        assert "no GT segmentation of their own frame for 1 of the 2 depth" in out
        assert "found no sky" not in out

    def test_silent_when_sky_masking_never_ran(self, capsys):
        _SkyMaskCoverage().warn_if_empty("depth")
        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# _get_intrinsics_K
# ---------------------------------------------------------------------------


class TestGetIntrinsicsK:
    def test_returns_none_when_no_calibration(self):
        sample = {"gt": None, "pred": None}
        assert _get_intrinsics_K(sample) is None

    def test_returns_none_when_calibration_is_empty_dict(self):
        sample = {"calibration": {}}
        assert _get_intrinsics_K(sample) is None

    def test_from_hierarchical_dict_numpy(self, sample_K):
        sample = {"calibration": {"intrinsics": sample_K}}
        result = _get_intrinsics_K(sample)
        assert result is not None
        assert result.shape == (3, 3)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, sample_K)

    def test_from_hierarchical_dict_tensor(self, sample_K):
        K_tensor = torch.from_numpy(sample_K)
        sample = {"calibration": {"intrinsics": K_tensor}}
        result = _get_intrinsics_K(sample)
        assert result is not None
        assert result.shape == (3, 3)
        np.testing.assert_array_equal(result, sample_K)

    def test_from_direct_array(self, sample_K):
        sample = {"calibration": sample_K}
        result = _get_intrinsics_K(sample)
        assert result is not None
        np.testing.assert_array_equal(result, sample_K)

    def test_extracts_correct_values(self):
        K = np.array([
            [700.0, 0.0, 640.0],
            [0.0, 700.0, 480.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        sample = {"calibration": {"cam0": K}}
        result = _get_intrinsics_K(sample)
        assert result[0, 0] == 700.0  # fx
        assert result[1, 1] == 700.0  # fy
        assert result[0, 2] == 640.0  # cx
        assert result[1, 2] == 480.0  # cy


# ---------------------------------------------------------------------------
# _extract_hierarchy
# ---------------------------------------------------------------------------


class TestExtractHierarchy:
    def test_deep_hierarchy(self):
        sample = {
            "id": "00042",
            "full_id": "/Scene06/clone/Camera_0/00042",
        }
        hierarchy, file_id = _extract_hierarchy(sample)
        assert hierarchy == ["Scene06", "clone", "Camera_0"]
        assert file_id == "00042"

    def test_single_level(self):
        sample = {
            "id": "frame_001",
            "full_id": "/images/frame_001",
        }
        hierarchy, file_id = _extract_hierarchy(sample)
        assert hierarchy == ["images"]
        assert file_id == "frame_001"

    def test_flat_no_hierarchy(self):
        sample = {
            "id": "frame_001",
            "full_id": "/frame_001",
        }
        hierarchy, file_id = _extract_hierarchy(sample)
        assert hierarchy == []
        assert file_id == "frame_001"

    def test_missing_full_id_falls_back(self):
        sample = {"id": "test_file"}
        hierarchy, file_id = _extract_hierarchy(sample)
        assert hierarchy == []
        assert file_id == "test_file"

    def test_two_level_hierarchy(self):
        sample = {
            "id": "00000",
            "full_id": "/Scene01/clone/00000",
        }
        hierarchy, file_id = _extract_hierarchy(sample)
        assert hierarchy == ["Scene01", "clone"]
        assert file_id == "00000"

    def test_trailing_slash_ignored(self):
        sample = {
            "id": "00001",
            "full_id": "/Scene01/clone/00001/",
        }
        hierarchy, file_id = _extract_hierarchy(sample)
        assert hierarchy == ["Scene01", "clone"]
        assert file_id == "00001"


def test_prediction_sky_mask_resizes_boolean_tensor_with_nearest_neighbor():
    mask = torch.tensor([[[True, False], [False, True]]])
    result = _get_prediction_sky_mask(
        {"pred_sky_mask": mask}, np.zeros((4, 4), dtype=np.float32)
    )
    np.testing.assert_array_equal(result, [
        [True, True, False, False],
        [True, True, False, False],
        [False, False, True, True],
        [False, False, True, True],
    ])


def test_prediction_sky_mask_follows_depth_crop():
    mask = np.zeros((9, 9), dtype=bool)
    mask[7:, 7:] = True
    result = _get_prediction_sky_mask(
        {"pred_sky_mask": mask}, np.zeros((8, 8), dtype=np.float32)
    )
    assert result.shape == (8, 8)
    assert result.sum() == 1
    assert result[7, 7]


def test_prediction_sky_mask_is_resized_when_the_prediction_was_resized():
    # Under --spatial-alignment resize the same shapes mean a resized input,
    # so cropping the input-size mask would misplace it.
    mask = np.zeros((9, 9), dtype=bool)
    mask[:, -1] = True
    result = _get_prediction_sky_mask(
        {"pred_sky_mask": mask}, np.zeros((8, 8), dtype=np.float32), "resize"
    )
    assert result.shape == (8, 8)
    assert result[:, -1].all()
    assert result[:, :-1].sum() == 0


def test_prediction_sky_mask_smaller_than_the_grid_is_resized_in_crop_mode():
    # A prediction-size mask beside depth already on a larger grid is never a
    # crop; 'crop' must not reject it.
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    result = _get_prediction_sky_mask(
        {"pred_sky_mask": mask}, np.zeros((8, 8), dtype=np.float32), "crop"
    )
    assert result.shape == (8, 8)
    assert result[:2, :2].all()
    assert result.sum() == 4


def test_sky_depth_preserves_invalid_values_except_when_filling_predicted_sky():
    gt = np.array([[0, -1, np.nan, np.inf, 200, 10]], dtype=np.float32)
    pred = np.array([[np.nan, -1, 2, np.inf, 0, 10]], dtype=np.float32)
    sky = np.array([[True, False, False, False, True, False]])
    capped_gt, capped_pred, aligned = _apply_sky_depth(gt, pred, pred, 50.0, sky)

    np.testing.assert_equal(capped_gt, [[0, -1, np.nan, 50, 50, 10]])
    np.testing.assert_equal(capped_pred, [[50, -1, 2, 50, 50, 10]])
    assert aligned is capped_pred
    assert np.isnan(pred[0, 0])
    assert np.isinf(gt[0, 3])
