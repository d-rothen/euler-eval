"""Dataset evaluation orchestrator.

Runs all metrics over depth, sparse depth, RGB, rays, and points_3d
datasets loaded via euler_loading.
"""

import copy
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Tuple

import numpy as np
from euler_loading import MultiModalDataset
from PIL import Image
from torch.utils.data import DataLoader, Subset
# A tqdm that is also euler-view's progress record (scope "task": one modality pass).
from euler_connector.progress import tqdm

from .calibration import (
    get_sample_intrinsics as _get_intrinsics_K,
    get_sample_pointcloud_to_camera_extrinsics as _get_pointcloud_to_camera_extrinsics,
)
from .data import (
    PREDICTION_RESIZE_METHOD,
    PREDICTION_WARP_METHOD,
    WARP_METHOD,
    SourceGrid,
    _crop_origin,
    _warp_nearest,
    align_to_ground_truth,
    align_to_prediction,
    align_with_input,
    apply_point_transform,
    classify_input_alignment,
    classify_spatial_alignment,
    compute_scale_and_shift,
    declared_invalid_sentinel,
    decompose_point_errors,
    fit_scale_transform,
    fit_similarity_transform,
    mask_invalid_sentinel,
    pred_head_source_grid,
    prediction_intrinsics,
    process_depth,
    project_point_cloud_to_depth_map,
    project_point_cloud_to_point_map,
    resize_mask,
    sample_spatial_alignment,
    spatial_alignment_mode,
    to_numpy_depth,
    to_numpy_directions,
    to_numpy_mask,
    to_numpy_point_cloud,
    to_numpy_points_3d,
    to_numpy_rgb,
    unproject_depth_to_points,
    validate_sky_depth,
)
from .distribution_contract import finalize_distributions
from .distributions import (
    DistributionConfig,
    ErrorDistribution,
    depth_error_magnitudes,
    point_error_magnitudes,
)
from .metric_sets import resolve_metric_sets
from .metrics import (
    _BENCHMARK_BIN_NAMES,
    POINTS3D_ABS_THRESHOLDS,
    POINTS3D_DEFAULT_MAX_POINTS,
    POINTS3D_REL_THRESHOLDS,
    FIDKIDMetric,
    GPUDepthMetricsBatcher,
    # GPU-batched image metrics
    GPUImageMetricsBatcher,
    LPIPSMetric,
    RGBLPIPSMetric,
    aggregate_angular_errors,
    aggregate_depth_binned_errors,
    aggregate_edge_f1,
    aggregate_high_freq_metrics,
    aggregate_rgb_edge_f1,
    aggregate_rho_a,
    append_sky_iou_store,
    append_standard_depth_metrics,
    classify_fov_domain,
    compute_absrel,
    # Rays utilities and metrics
    compute_angular_errors,
    compute_clean_fid,
    compute_cloud_distance_metrics,
    compute_decomposition_metrics,
    compute_depth_binned_photometric_error,
    compute_depth_edge_f1,
    compute_high_freq_energy_comparison,
    compute_normal_angles,
    compute_point_edge_f1,
    # Points-3D utilities and metrics
    compute_point_error_metrics,
    compute_point_normal_angles,
    # Depth utilities and metrics
    compute_psnr,
    compute_rgb_edge_f1,
    # RGB utilities and metrics
    compute_rgb_psnr,
    compute_rgb_ssim,
    compute_rho_a,
    compute_rmse_per_pixel,
    compute_scale_invariant_log_error,
    compute_sce,
    compute_silog_per_pixel,
    compute_sparse_cloud_distance_metrics,
    compute_ssim,
    compute_standard_depth_metrics,
    # Benchmark utilities
    get_benchmark_depth_bins,
    get_threshold_for_domain,
    implicit_sky_from_depth,
    init_sky_iou_store,
    init_standard_depth_store,
    points3d_threshold_key,
    sky_iou_counts,
    summarize_sky_iou_store,
    summarize_standard_depth_store,
)
from .sanity_checker import SanityChecker
from .utils.hierarchy_parser import set_value
from .weights import WeightsUnavailableError

SKY_MASK_ALIGNMENT_MAX_GT_PERCENTILE = 95.0


# ---------------------------------------------------------------------------
# Benchmark depth-range helpers
# ---------------------------------------------------------------------------


def _init_benchmark_bin_store(
    temp_dir: Path, prefix: str, distribution_config: Optional[DistributionConfig] = None
) -> dict:
    """Create streaming stores for a single benchmark depth bin."""
    return {
        "absrel_store": _StreamingValueStore(str(temp_dir / f"{prefix}_absrel.bin")),
        "rmse_store": _StreamingValueStore(str(temp_dir / f"{prefix}_rmse.bin")),
        "distribution": (
            ErrorDistribution(distribution_config) if distribution_config else None
        ),
        "silog_store": _StreamingValueStore(str(temp_dir / f"{prefix}_silog.bin")),
        "silog_full_values": [],
        "normal_store": _StreamingValueStore(str(temp_dir / f"{prefix}_normal.bin")),
        "normal_below_11_25": 0,
        "normal_below_22_5": 0,
        "normal_below_30": 0,
        "standard_store": init_standard_depth_store(),
    }


def _close_benchmark_stores(stores: dict) -> None:
    """Close all streaming stores in a benchmark store dict."""
    for space_stores in stores.values():
        for bin_name in _BENCHMARK_BIN_NAMES:
            s = space_stores[bin_name]
            s["absrel_store"].close()
            s["rmse_store"].close()
            s["silog_store"].close()
            s["normal_store"].close()


def _safe_mean_values(values: list) -> Optional[float]:
    """Compute mean of finite values, returning None if empty."""
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(valid)) if valid else None


def _distribution_summary(store: dict) -> dict:
    distribution = store.get("distribution")
    return {"distributions": distribution.summary()} if distribution is not None else {}


def _finalize_depth_distributions(
    result: dict,
    config: Optional[DistributionConfig],
    branch: str,
    benchmark_depth_range: Optional[tuple[float, float]],
    sky_depth: Optional[float],
) -> dict:
    """Bind depth histograms and record their default evaluation population."""
    if config is None:
        return result
    result["distribution_population"] = {
        "selection": (
            "benchmark_all" if benchmark_depth_range is not None else "valid_pixels"
        ),
        "gtDepthRange": (
            [float(value) for value in benchmark_depth_range]
            if benchmark_depth_range is not None else None
        ),
        "skyDepth": float(sky_depth) if sky_depth is not None else None,
        "rangeAppliedTo": "evaluated_gt",
    }
    return finalize_distributions(result, config, "rmse", branch)


def _build_benchmark_bin_summary(store: dict) -> dict:
    """Build aggregate metric summary for a single benchmark depth bin."""
    absrel_median, absrel_p90 = store["absrel_store"].quantiles([0.5, 0.9])
    rmse_median, rmse_p90 = store["rmse_store"].quantiles([0.5, 0.9])
    silog_median, silog_p90 = store["silog_store"].quantiles([0.5, 0.9])
    normal_median = store["normal_store"].quantiles([0.5])[0]
    normal_count = store["normal_store"].count

    if normal_count > 0:
        normal_mean = store["normal_store"].mean()
        pct_11_25 = store["normal_below_11_25"] / normal_count * 100.0
        pct_22_5 = store["normal_below_22_5"] / normal_count * 100.0
        pct_30 = store["normal_below_30"] / normal_count * 100.0
    else:
        normal_mean = float("nan")
        pct_11_25 = float("nan")
        pct_22_5 = float("nan")
        pct_30 = float("nan")

    return {
        **_distribution_summary(store),
        "standard": summarize_standard_depth_store(store["standard_store"]),
        "depth_metrics": {
            "absrel": {"median": absrel_median, "p90": absrel_p90},
            "rmse": {"median": rmse_median, "p90": rmse_p90},
            "silog": {
                "mean": _safe_mean_values(store["silog_full_values"]),
                "median": silog_median,
                "p90": silog_p90,
            },
        },
        "geometric_metrics": {
            "normal_consistency": {
                "mean_angle": normal_mean,
                "median_angle": normal_median,
                "percent_below_11_25": pct_11_25,
                "percent_below_22_5": pct_22_5,
                "percent_below_30": pct_30,
            },
        },
    }


# ---------------------------------------------------------------------------
# Sample statistics logging
# ---------------------------------------------------------------------------


def _get_dtype_precision_str(arr: np.ndarray) -> str:
    dtype = arr.dtype
    if dtype == np.float16:
        return "16-bit float"
    elif dtype == np.float32:
        return "32-bit float"
    elif dtype == np.float64:
        return "64-bit float"
    elif dtype == np.uint8:
        return "8-bit unsigned int"
    elif dtype == np.uint16:
        return "16-bit unsigned int"
    else:
        return str(dtype)


def _compute_array_stats(arr: np.ndarray) -> dict:
    valid_mask = np.isfinite(arr)
    valid_values = arr[valid_mask]
    if len(valid_values) == 0:
        return {
            "shape": arr.shape,
            "dtype": str(arr.dtype),
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "precision": _get_dtype_precision_str(arr),
        }
    return {
        "shape": arr.shape,
        "dtype": str(arr.dtype),
        "min": float(np.min(valid_values)),
        "max": float(np.max(valid_values)),
        "mean": float(np.mean(valid_values)),
        "precision": _get_dtype_precision_str(arr),
    }


def _log_sample_stats(
    gt: np.ndarray, pred: np.ndarray, label: str, reference: str = "GT"
) -> None:
    gt_stats = _compute_array_stats(gt)
    pred_stats = _compute_array_stats(pred)
    print(f"\n{'=' * 77}")
    print(f"  {label} SAMPLE STATISTICS")
    print("=" * 77)
    for tag, stats in [(reference, gt_stats), ("Pred", pred_stats)]:
        print(
            f"  {tag}: shape={stats['shape']}  dtype={stats['dtype']}  "
            f"range=[{stats['min']:.4f}, {stats['max']:.4f}]  "
            f"mean={stats['mean']:.4f}"
        )
    print("=" * 77 + "\n")


class _StreamingValueStore:
    """Append-only float store backed by a temporary binary file."""

    def __init__(self, path: str):
        self.path = path
        self._file = open(path, "wb")
        self.count = 0
        self.total = 0.0

    def append(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        arr.tofile(self._file)
        self.count += int(arr.size)
        self.total += float(np.sum(arr, dtype=np.float64))

    def mean(self) -> Optional[float]:
        if self.count == 0:
            return None
        return float(self.total / self.count)

    def quantiles(self, probs: list[float]) -> list[float]:
        if self.count == 0:
            return [float("nan")] * len(probs)

        self._file.flush()
        values = np.memmap(
            self.path,
            dtype=np.float32,
            mode="r+",
            shape=(self.count,),
        )

        requested_indices = []
        positions = []
        for prob in probs:
            pos = prob * (self.count - 1)
            lower = int(np.floor(pos))
            upper = int(np.ceil(pos))
            positions.append((lower, upper, pos - lower))
            requested_indices.extend([lower, upper])

        values.partition(sorted(set(requested_indices)))

        result = []
        for lower, upper, frac in positions:
            lower_value = float(values[lower])
            if upper == lower:
                result.append(lower_value)
            else:
                upper_value = float(values[upper])
                result.append(lower_value + (upper_value - lower_value) * frac)

        del values
        return result

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def _write_npy_array(folder: str, index: int, array: np.ndarray) -> str:
    path = f"{folder}/{index:06d}.npy"
    np.save(path, np.asarray(array))
    return path


def _write_png_image(folder: str, index: int, image: np.ndarray) -> str:
    path = f"{folder}/{index:06d}.png"
    rgb = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    Image.fromarray(np.rint(rgb * 255.0).astype(np.uint8), mode="RGB").save(
        path,
        format="PNG",
    )
    return path


# ---------------------------------------------------------------------------
# Prefetched sample iteration (worker-parallel I/O)
# ---------------------------------------------------------------------------


def _identity_collate(batch):
    """Pass single-element batches through without tensor collation.

    Samples are heterogeneous dicts of arrays / intrinsics / modality dicts
    and cannot be stacked. The DataLoader is used purely for I/O prefetching,
    so we unwrap the single-element batch back into the original sample dict.
    """
    return batch[0]


_sharing_strategy_set = False
_fd_limit_raised = False


def _ensure_file_system_sharing() -> None:
    """Switch torch multiprocessing to the ``file_system`` sharing strategy.

    The default ``file_descriptor`` strategy hands tensor storage between
    workers and the main process via file descriptors; long DataLoader
    runs accumulate FDs and eventually trip ``EMFILE`` ("Too many open
    files") mid-iteration. ``file_system`` uses ``/dev/shm`` file-backed
    storage instead, sidestepping the FD cap. Idempotent.

    Caveat: activation is lazy — the strategy only flips the first time
    a worker-spawning prefetch call runs. Any ``DataLoader`` / torch IPC
    that fires *before* :func:`_prefetched_iter` reaches its workers
    branch keeps the default strategy. In the current CLI flow, the
    depth/RGB prefetch loop starts before any internal DataLoader (FID,
    etc.), so those inherit the safe strategy by the time they run.
    """
    global _sharing_strategy_set
    if _sharing_strategy_set:
        return
    try:
        import torch.multiprocessing as torch_mp

        torch_mp.set_sharing_strategy("file_system")
    except (RuntimeError, AttributeError, ValueError):
        pass
    _sharing_strategy_set = True


def _raise_fd_soft_limit() -> None:
    """Raise ``RLIMIT_NOFILE`` soft cap to the hard cap.

    Belt-and-suspenders against ``EMFILE`` for environments where the
    ``file_system`` sharing strategy is unavailable (e.g. ``/dev/shm``
    locked down) or still insufficient under long runs. The hard cap is
    typically much higher than the default soft cap (e.g. 65536 vs 1024)
    and raising only within that envelope needs no privileges. Idempotent
    and best-effort: platforms without ``resource`` silently no-op.
    """
    global _fd_limit_raised
    if _fd_limit_raised:
        return
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < hard:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ImportError, ValueError, OSError):
        pass
    _fd_limit_raised = True


def _prefetched_iter(
    dataset,
    num_workers: int,
    skip: int = 0,
) -> Iterator[Tuple[int, dict]]:
    """Yield ``(index, sample)`` pairs with optional worker-based prefetching.

    When ``num_workers > 0`` and the remaining workload outnumbers the
    worker count, a ``torch.utils.data.DataLoader`` drives worker processes
    that call ``dataset[i]`` in parallel, overlapping zip/NFS reads with
    the main process' metric computation. ``num_workers == 0`` (or a
    dataset small enough that worker spawn cost dominates) falls back to
    sequential indexing so tests and tiny datasets avoid the overhead.
    """
    total = len(dataset)
    remaining = total - skip

    if num_workers <= 0 or remaining <= num_workers:
        for i in range(skip, total):
            yield i, dataset[i]
        return

    _raise_fd_soft_limit()
    _ensure_file_system_sharing()
    indices = list(range(skip, total))
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=1,
        num_workers=num_workers,
        prefetch_factor=2,
        collate_fn=_identity_collate,
        persistent_workers=False,
        pin_memory=False,
    )
    try:
        for offset, sample in enumerate(loader):
            yield skip + offset, sample
    finally:
        del loader


# ---------------------------------------------------------------------------
# Batched LPIPS accumulator
# ---------------------------------------------------------------------------


class _LPIPSBatcher:
    """Accumulate (pred, gt) pairs and compute LPIPS in GPU-friendly batches.

    LPIPS is the dominant GPU cost in the per-pair loop. Calling the network
    once per sample leaves the GPU underutilized, while stacking ``batch_size``
    pairs into a single forward pass amortizes launch overhead across more
    work. Each enqueued pair carries a callback that patches the computed
    value into the caller's accumulators (stores + per-file dicts) so the
    calling code stays index-agnostic.

    Memory is bounded: at most ``batch_size`` pairs are buffered; buffers are
    flushed automatically when the batch fills and explicitly via
    :meth:`finalize` at end of loop.
    """

    def __init__(self, metric, batch_size: int = 16):
        self.metric = metric
        self.batch_size = max(1, int(batch_size))
        self._pending: list = []

    def enqueue(self, pred: np.ndarray, gt: np.ndarray, callback) -> None:
        self._pending.append((pred, gt, callback))
        if len(self._pending) >= self.batch_size:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        preds = [p[0] for p in self._pending]
        gts = [p[1] for p in self._pending]
        try:
            values = self.metric.compute_batch(
                preds, gts, batch_size=len(self._pending)
            )
        except Exception:
            values = []
            for pred, gt, _ in self._pending:
                try:
                    values.append(float(self.metric.compute(pred, gt)))
                except Exception:
                    values.append(float("nan"))
        for (_, _, cb), v in zip(self._pending, values):
            cb(v)
        self._pending.clear()

    def finalize(self) -> None:
        self._flush()


# ---------------------------------------------------------------------------
# Sky mask extraction
# ---------------------------------------------------------------------------


def _get_gt_sky_mask(sample: dict) -> Optional[np.ndarray]:
    """Extract the sample's own GT segmentation sky (True = sky), if any.

    The dataset builders pair segmentation with each frame by ID, so
    ``sample["segmentation"]`` is that frame's mask. A ``{file_id: mask}``
    dict, as a hierarchical modality or a caller may supply, can list other
    frames' masks too: use the entry with the sample's own ID, else the only
    entry. With several entries and none of them the sample's, the frame is
    ambiguous and ``None`` is returned rather than another frame's sky.
    """
    seg = sample.get("segmentation")
    if seg is None:
        return None
    if isinstance(seg, dict):
        sample_id = sample.get("id")
        if sample_id in seg:
            mask_data = seg[sample_id]
        elif len(seg) == 1:
            mask_data = next(iter(seg.values()))
        else:
            return None
    else:
        mask_data = seg
    return to_numpy_mask(mask_data)


def _get_sky_mask(sample: dict) -> Optional[np.ndarray]:
    """Extract inverted sky mask from sample (True = valid, non-sky pixel)."""
    sky = _get_gt_sky_mask(sample)
    return None if sky is None else ~sky  # invert: True = non-sky = valid


class _SkyMaskCoverage:
    """Count the samples whose GT sky mask removed any pixel.

    A wrong ``skyclass`` in the segmentation's dataset head, or segmentation
    that matches no sample, yields masks without sky, and metrics then include
    the sky without any error.
    """

    def __init__(self) -> None:
        self.samples = 0
        self.with_sky = 0
        self.missing = 0

    def add(self, sky_valid: Optional[np.ndarray]) -> None:
        """Record one sample's :func:`_get_sky_mask` result."""
        self.samples += 1
        if sky_valid is None:
            self.missing += 1
        elif not np.all(sky_valid):
            self.with_sky += 1

    def info(self) -> dict:
        """Return provenance for ``meta.gt_sky_masking`` in ``eval.json``."""
        return {
            "samples": self.samples,
            "samples_without_segmentation": self.missing,
            "samples_with_sky": self.with_sky,
        }

    def warn_if_empty(self, modality: str) -> None:
        if self.missing:
            print(
                f"Warning: --mask-sky found no GT segmentation of their own frame "
                f"for {self.missing} of the {self.samples} {modality} samples, so "
                "their sky was not masked."
            )
        if self.samples and not self.with_sky:
            print(
                f"Warning: --mask-sky found no sky in any of the {self.samples} "
                f"{modality} samples, so no sky was masked. Check that the GT "
                "segmentation matches these samples and that its dataset head "
                "declares the right 'skyclass' (`euler-loading <segmentation "
                "path>` reports the sky it decodes)."
            )


def _get_prediction_sky_mask(
    sample: dict, depth_pred: np.ndarray, spatial_alignment: Any = "auto"
) -> Optional[np.ndarray]:
    """Return the predicted sky mask on the evaluated depth grid (True = sky).

    The mask may come at the prediction's resolution or at the input's. It
    goes onto the grid of *depth_pred* the way GT masks do: when
    :func:`~euler_eval.data.classify_spatial_alignment` with
    *spatial_alignment* calls the grid a top-left crop of the mask (a model
    that cropped its input to a multiple of 8, with the mask at input size),
    the mask is cropped. Any other size is resized by nearest pixel centre,
    like a resized prediction. With a recorded :class:`SourceGrid` the mask
    follows its exact mapping: from the input's grid onto a cropped or warped
    prediction's, or from the prediction's grid onto the input's.
    """
    mask_data = sample.get("pred_sky_mask")
    if mask_data is None:
        return None
    mask = to_numpy_mask(mask_data).astype(bool, copy=False)
    height, width = depth_pred.shape[:2]
    mask_h, mask_w = mask.shape[:2]
    if (mask_h, mask_w) == (height, width):
        return mask
    if isinstance(spatial_alignment, SourceGrid):
        if (mask_h, mask_w) == spatial_alignment.source_size:
            return align_to_prediction(
                mask, depth_pred, spatial_alignment=spatial_alignment
            )
        if (height, width) == spatial_alignment.source_size:
            return _warp_nearest(
                mask, spatial_alignment.to_source(), (height, width), fill=0
            )
        return resize_mask(mask, (height, width))
    if (
        mask_h >= height
        and mask_w >= width
        and classify_spatial_alignment(
            mask_h, mask_w, height, width, mode=spatial_alignment
        )
        == "vae_crop"
    ):
        return mask[:height, :width]
    return resize_mask(mask, (height, width))


class _PredictedSkyMasking:
    """Track ``--mask-sky-prediction``, which drops predicted sky from scoring.

    The excluded pixels come from the evaluated model's own ``sky_mask``, so
    two models are scored on different pixel sets, and a model can shrink its
    error by calling hard pixels sky. The share of evaluable GT pixels each
    model excluded is therefore recorded with the results.
    """

    def __init__(self) -> None:
        self.samples = 0
        self.with_mask = 0
        self.gt_valid_pixels = 0
        self.excluded_gt_pixels = 0

    def add(
        self, pred_sky: Optional[np.ndarray], gt_valid: np.ndarray
    ) -> None:
        """Record one sample's predicted sky and its evaluable GT pixels."""
        self.samples += 1
        self.gt_valid_pixels += int(np.count_nonzero(gt_valid))
        if pred_sky is not None:
            self.with_mask += 1
            self.excluded_gt_pixels += int(np.count_nonzero(gt_valid & pred_sky))

    def warn_if_empty(self, modality: str) -> None:
        if self.samples and not self.with_mask:
            print(
                f"Warning: --mask-sky-prediction found no predicted sky_mask in "
                f"any of the {self.samples} {modality} samples, so no predicted "
                "sky was masked."
            )

    def info(self) -> dict:
        """Return provenance for ``meta.pred_sky_masking`` in ``eval.json``."""
        return {
            "source": "pred.sky_mask",
            "samples": self.samples,
            "samples_with_sky_mask": self.with_mask,
            "gt_valid_pixels": self.gt_valid_pixels,
            "excluded_gt_pixels": self.excluded_gt_pixels,
            "excluded_gt_fraction": (
                self.excluded_gt_pixels / self.gt_valid_pixels
                if self.gt_valid_pixels
                else None
            ),
        }


def _mask_predicted_sky(
    masking: Optional[_PredictedSkyMasking],
    sample: dict,
    depth_pred: np.ndarray,
    sky_valid: Optional[np.ndarray],
    spatial_alignment: Any = "auto",
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Fold the prediction's own sky into the validity mask for --mask-sky-prediction.

    Returns ``(sky_valid, pred_sky)``: the combined mask (True = scored) that
    the metrics, benchmark bins and affine fit use, and the predicted sky it
    excluded. Without masking or a mask, *sky_valid* is returned unchanged.
    *spatial_alignment* places a mask of another size, as in
    :func:`_get_prediction_sky_mask`.
    """
    if masking is None:
        return sky_valid, None
    pred_sky = _get_prediction_sky_mask(sample, depth_pred, spatial_alignment)
    if pred_sky is None:
        return sky_valid, None
    return (~pred_sky if sky_valid is None else sky_valid & ~pred_sky), pred_sky


def _evaluable_gt(
    depth_gt: np.ndarray,
    gt_sky_valid: Optional[np.ndarray],
    sparse_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """GT pixels that would be scored before predicted-sky masking."""
    valid = (depth_gt > 0) & np.isfinite(depth_gt)
    if sparse_mask is not None:
        valid &= sparse_mask
    if gt_sky_valid is not None:
        valid &= gt_sky_valid
    return valid


_SKY_IOU_VARIANTS = ("explicit", "implicit")


class _SkyIoU:
    """Accumulate the ``--sky-iou`` scores of one depth evaluation.

    GT sky ``G`` is the raw segmentation sky on the evaluated grid: the GT's,
    cropped when the prediction is a crop of it, for dense depth, and the
    prediction's for sparse GT. The explicit variant compares
    ``sample["pred_sky_mask"]`` with ``G``. The implicit variant compares
    ``depth >= sky_depth`` on the prediction after :func:`process_depth` and
    before calibration and capping; it runs only for metric predictions. Both
    are scored on the full evaluated grid.

    Everything here reads arrays and never writes them, so enabling sky IoU
    cannot change a depth value, a validity mask or an alignment fit.
    """

    def __init__(
        self, sky_depth: Optional[float], spatial_alignment: str = "auto"
    ) -> None:
        self.threshold = sky_depth
        self.spatial_alignment = spatial_alignment
        self.stores = {variant: init_sky_iou_store() for variant in _SKY_IOU_VARIANTS}
        self.samples = 0
        self.samples_without_gt = 0
        self.explicit_seen = False
        self.gt_sky_pixels = 0
        self.gt_pixels = 0
        self.implicit_reason: Optional[str] = (
            "--sky-depth is not set" if sky_depth is None else None
        )

    def set_input_space(self, normalized_predictions: bool, input_space: str) -> None:
        """Disable the implicit variant for predictions that are not metric."""
        if self.implicit_reason is None and normalized_predictions:
            self.implicit_reason = f"prediction is not metric ({input_space})"

    @property
    def implicit_enabled(self) -> bool:
        return self.implicit_reason is None

    def add(
        self,
        sample: dict,
        depth_pred: np.ndarray,
        implicit_depth: Optional[np.ndarray],
        alignment: Any = None,
    ) -> Optional[dict]:
        """Score one sample and return its per-image values by variant.

        ``depth_pred`` defines the evaluated grid; ``implicit_depth`` is the
        converted, uncalibrated, uncapped prediction (``None`` skips implicit).
        *alignment* is this sample's (e.g. its recorded source grid), else
        the run's ``spatial_alignment``.
        """
        if alignment is None:
            alignment = self.spatial_alignment
        self.samples += 1
        pred_sky = _get_prediction_sky_mask(sample, depth_pred, alignment)
        self.explicit_seen |= pred_sky is not None
        gt_sky = _get_gt_sky_mask(sample)
        if gt_sky is None:
            self.samples_without_gt += 1
            return None
        gt_sky = align_to_prediction(gt_sky, depth_pred, spatial_alignment=alignment)
        self.gt_sky_pixels += int(np.count_nonzero(gt_sky))
        self.gt_pixels += int(gt_sky.size)

        predictions = {"explicit": pred_sky}
        if self.implicit_enabled and implicit_depth is not None:
            predictions["implicit"] = implicit_sky_from_depth(
                implicit_depth, self.threshold
            )
        values = {
            variant: append_sky_iou_store(
                self.stores[variant], sky_iou_counts(mask, gt_sky)
            )
            for variant, mask in predictions.items()
            if mask is not None
        }
        return values or None

    def _skip_reason(self, variant: str) -> Optional[str]:
        if self.stores[variant]["samples"]:
            return None
        if variant == "explicit" and not self.explicit_seen:
            return "no sky_mask for this prediction"
        if variant == "implicit" and not self.implicit_enabled:
            return self.implicit_reason
        return "no sample has GT segmentation"

    def summary(self) -> dict:
        """Return ``{variant: {reduction: {iou, precision, recall}}}``."""
        return {
            variant: summarize_sky_iou_store(store)
            for variant, store in self.stores.items()
            if store["samples"]
        }

    def info(self) -> dict:
        """Return provenance for ``meta.sky_segmentation`` in ``eval.json``."""
        info = {}
        for variant, store in self.stores.items():
            reason = self._skip_reason(variant)
            if reason is not None:
                info[variant] = {"available": False, "reason": reason}
                continue
            pool = store["pool"]
            info[variant] = {
                "available": True,
                "source": "pred.sky_mask" if variant == "explicit" else "pred.depth",
                "samples": store["samples"],
                "samples_undefined_iou": store["samples_undefined_iou"],
                "pred_sky_fraction": pool["pred_sky"] / pool["pixels"],
            }
            if variant == "implicit":
                info[variant]["rule"] = "depth >= threshold_m"
        implicit = info["implicit"]["available"]
        return {
            **info,
            "threshold_m": float(self.threshold) if implicit else None,
            "domain": "prediction_grid",
            "samples": self.samples,
            "samples_without_gt": self.samples_without_gt,
            "gt_sky_fraction": (
                self.gt_sky_pixels / self.gt_pixels if self.gt_pixels else None
            ),
        }

    def warn(self, modality: str) -> None:
        """Print the dataset-level warnings, in the style of _SkyMaskCoverage."""
        prefix = "Warning: --sky-iou"
        with_gt = self.samples - self.samples_without_gt
        if self.samples_without_gt:
            print(
                f"{prefix}: {self.samples_without_gt} of {self.samples} {modality} "
                "samples have no GT segmentation of their own frame (none, or "
                "several files without the sample's ID) and are left out of the "
                "sky IoU."
            )
        if with_gt and not self.gt_sky_pixels:
            print(
                f"{prefix}: GT segmentation has no sky in any of the {with_gt} "
                f"{modality} samples, so recall is undefined and IoU is 0 wherever "
                "sky is predicted. Check that the GT segmentation matches these "
                "samples and that its dataset head declares the right 'skyclass' "
                "(`euler-loading <segmentation path>` reports the sky it decodes)."
            )
        implicit = self.stores["implicit"]
        if implicit["samples"] and not implicit["pool"]["pred_sky"]:
            print(
                f"{prefix}: no {modality} prediction reaches --sky-depth "
                f"{self.threshold:g} m, so the implicit predicted sky is empty and "
                "implicit IoU is 0 by construction."
            )
        for variant in _SKY_IOU_VARIANTS:
            reason = self._skip_reason(variant)
            if reason is not None:
                print(f"{prefix}: {variant} variant skipped for {modality}: {reason}.")


class _SpatialTracker:
    """How the first sample was put on the evaluated grid, and whether all were.

    Each sample contributes a signature (spatial method, GT and prediction
    shapes, evaluated shape, crop origin). ``uniform`` stays true while every
    signature equals the first; the protocol then describes all items by the
    first one (``spatial.uniform``).
    """

    def __init__(self) -> None:
        self.first: Optional[tuple] = None
        self.uniform = True

    def add(self, *signature: Any) -> None:
        signature = tuple(
            tuple(int(v) for v in part) if isinstance(part, (tuple, list)) else part
            for part in signature
        )
        if self.first is None:
            self.first = signature
        elif signature != self.first:
            self.uniform = False


def _prediction_resample(
    method: str,
    alignment: Any,
    gt_shape: tuple[int, int],
    pred_shape: tuple[int, int],
) -> list[float]:
    """``[height, width]`` factor the prediction was resampled by (target/source).

    For predictions moved onto the GT grid (dense depth, ``points_3d``);
    ``[1, 1]`` when the prediction was not resampled (none, a crop of the GT).
    """
    if method == PREDICTION_RESIZE_METHOD:
        return [gt_shape[0] / pred_shape[0], gt_shape[1] / pred_shape[1]]
    if method == PREDICTION_WARP_METHOD and isinstance(alignment, SourceGrid):
        return [1.0 / alignment.sy, 1.0 / alignment.sx]
    return [1, 1]


def _gt_resample(
    method: str,
    alignment: Any,
    gt_shape: tuple[int, int],
    pred_shape: tuple[int, int],
) -> list[float]:
    """``[height, width]`` factor the GT was resampled by onto the prediction grid.

    For RGB and rays, whose GT goes onto the prediction grid; ``[1, 1]`` when
    it was not resampled (none, a crop).
    """
    if method == "resize":
        return [pred_shape[0] / gt_shape[0], pred_shape[1] / gt_shape[1]]
    if method == WARP_METHOD and isinstance(alignment, SourceGrid):
        return [alignment.sy, alignment.sx]
    return [1, 1]


def _changed(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Pixels whose value differs (NaN on both sides counts as unchanged)."""
    with np.errstate(invalid="ignore"):
        return ~((before == after) | (np.isnan(before) & np.isnan(after)))


def _scored_depth_mask(
    depth_gt: np.ndarray, depth_pred: np.ndarray, valid_mask: Optional[np.ndarray]
) -> np.ndarray:
    """The pixels the standard depth metrics score (their default valid mask)."""
    if valid_mask is not None:
        return valid_mask
    return (
        (depth_gt > 0)
        & (depth_pred > 0)
        & np.isfinite(depth_gt)
        & np.isfinite(depth_pred)
    )


class _CapClipping:
    """Count scored pixels whose GT or prediction the depth cap changed.

    Per branch (``raw``, ``aligned``): the pixels a branch scored, and how
    many of them the cap clipped or filled (``--sky-depth``). The
    ``depth.cap.clipped`` observation is the largest fraction over the
    emitted spaces, so a cap that changed nothing anywhere reads ``0``.
    """

    def __init__(self) -> None:
        self.counts: dict[str, list[int]] = {}

    def add(self, branch: str, scored: np.ndarray, changed: np.ndarray) -> None:
        counts = self.counts.setdefault(branch, [0, 0])
        counts[0] += int(np.count_nonzero(scored & changed))
        counts[1] += int(np.count_nonzero(scored))

    def fraction(self, branches: Iterable[str]) -> float:
        fractions = [
            self.counts[branch][0] / self.counts[branch][1]
            for branch in branches
            if branch in self.counts and self.counts[branch][1]
        ]
        return float(max(fractions)) if fractions else 0.0


def _item_id(hierarchy: list[str], entry_id: str) -> str:
    """The ``euler.item_id/1`` of a per-file entry (path joined with ``~``)."""
    return "~".join((*hierarchy, entry_id))


def _per_file_standard(metrics: dict) -> dict:
    """Per-file values of the standard depth metrics (``None`` when undefined)."""
    return {
        key: float(value) if np.isfinite(value) else None
        for key, value in metrics.items()
    }


def _space_statistics(
    branch_stats: dict, emitted: Iterable[str], aligned: bool
) -> dict:
    """Map per-item ``raw``/``aligned`` statistics onto the emitted spaces.

    ``native`` is the raw prediction; ``metric`` the aligned one when an
    alignment ran, else the raw prediction as well.
    """
    sources = {"native": "raw", "metric": "aligned" if aligned else "raw"}
    out = {}
    for item, branches in branch_stats.items():
        values = {}
        for space in emitted:
            for name, value in branches.get(sources[space], {}).items():
                values[f"{space}.{name}"] = value
        out[item] = values
    return out


def _apply_sky_depth(
    depth_gt: np.ndarray,
    depth_pred_raw: np.ndarray,
    depth_pred_aligned: np.ndarray,
    sky_depth: Optional[float],
    pred_sky_mask: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cap evaluation depths and fill predicted sky after conversion/alignment.

    Preserve the shared prediction object when no alignment was needed, since
    evaluators use its identity to avoid computing the same metrics twice.
    NaNs and nonpositive values remain invalid unless filled by the sky mask;
    positive infinity is truncated to the cap like any other larger depth.
    """
    if sky_depth is None:
        return depth_gt, depth_pred_raw, depth_pred_aligned

    def _cap_prediction(depth):
        capped = np.minimum(depth, sky_depth)
        if pred_sky_mask is not None:
            capped[pred_sky_mask] = sky_depth
        return capped

    aligned_is_raw = depth_pred_aligned is depth_pred_raw
    depth_gt = np.minimum(depth_gt, sky_depth)
    depth_pred_raw = _cap_prediction(depth_pred_raw)
    depth_pred_aligned = (
        depth_pred_raw if aligned_is_raw else _cap_prediction(depth_pred_aligned)
    )
    return depth_gt, depth_pred_raw, depth_pred_aligned


# Calibration extraction lives in euler_eval.calibration (imported above with
# private aliases that tests import from euler_eval.evaluators).


# ---------------------------------------------------------------------------
# Hierarchy extraction from sample
# ---------------------------------------------------------------------------


def _extract_hierarchy(sample: dict) -> tuple[list[str], str]:
    """Return (hierarchy_path_list, file_id) from a MultiModalDataset sample."""
    file_id = sample["id"]
    full_id = sample.get("full_id", f"/{file_id}")
    parts = [p for p in full_id.strip("/").split("/") if p]
    if len(parts) > 1:
        return parts[:-1], parts[-1]
    return [], file_id


def _reduce_metric_dicts(dict_list: list, reducer) -> dict:
    """Recursively reduce a list of like-shaped metric dicts leaf-wise.

    Shared by the dense and sparse ``points_3d`` evaluators to aggregate
    per-image metric dicts (e.g. ``image_mean`` / ``image_median`` of the
    per-file point-error blocks) into a single dataset-level dict, skipping
    ``None`` and non-finite leaves.
    """
    keys: list = []
    for d in dict_list:
        if isinstance(d, dict):
            for k in d:
                if k not in keys:
                    keys.append(k)
    out: dict = {}
    for k in keys:
        vals = [
            d[k]
            for d in dict_list
            if isinstance(d, dict) and d.get(k) is not None
        ]
        if not vals:
            continue
        if isinstance(vals[0], dict):
            sub = _reduce_metric_dicts(vals, reducer)
            if sub:
                out[k] = sub
        else:
            finite = [
                float(v)
                for v in vals
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and np.isfinite(v)
            ]
            if finite:
                out[k] = float(reducer(finite))
    return out


# ---------------------------------------------------------------------------
# Depth evaluation
# ---------------------------------------------------------------------------


def evaluate_depth_samples(
    dataset: MultiModalDataset,
    is_radial: bool,
    gt_name: str = "GT",
    pred_name: str = "Pred",
    device: str = "cuda",
    batch_size: int = 16,
    num_workers: int = 4,
    verbose: bool = False,
    sanity_checker: Optional[SanityChecker] = None,
    sky_mask_enabled: bool = False,
    alignment_mode: str = "auto_affine",
    benchmark_depth_range: Optional[tuple[float, float]] = None,
    input_space_hint: Optional[str] = None,
    sky_depth: Optional[float] = None,
    distribution_config: Optional[DistributionConfig] = None,
    sky_iou: bool = False,
    pred_sky_mask_enabled: bool = False,
    spatial_alignment: str = "auto",
) -> dict:
    """Evaluate all depth metrics from a MultiModalDataset.

    The dataset must yield samples with ``"gt"`` and ``"pred"`` keys
    containing depth data (tensors or arrays).

    Args:
        dataset: The MultiModalDataset to iterate.
        is_radial: Whether depth is already radial/euclidean.
        gt_name: GT dataset display name.
        pred_name: Prediction dataset display name.
        device: Computation device.
        batch_size: Batch size for batched metrics.
        num_workers: Data loading workers.
        verbose: Enable verbose output.
        sanity_checker: Optional SanityChecker.
        sky_mask_enabled: If True, use segmentation for sky masking.
        alignment_mode: One of ``none``, ``auto_affine``, ``affine``.
            ``auto_affine`` aligns only if predictions look normalized.
        benchmark_depth_range: Optional ``(min_meters, max_meters)`` tuple.
            When set, also computes depth metrics for pixels within this
            range, subdivided into square-root-scaled near/mid/far bins.
        input_space_hint: Optional declaration from the prediction config.
            ``relative`` or ``affine`` makes ``auto_affine`` run alignment
            even when values are outside the normalized range.
        sky_depth: Optional finite positive maximum evaluation depth in meters.
            After conversion/alignment, cap GT and both prediction branches and
            fill ``sample["pred_sky_mask"]`` pixels (True = sky) with this value.
            Predicted sky is excluded from affine fitting, but remains scored
            unless excluded by GT validity, ``sky_mask_enabled`` or
            ``pred_sky_mask_enabled``.
        distribution_config: Enable RMSE error-magnitude histograms with shared
            bins, per sample and pooled over valid pixels. Disabled by default.
            With a benchmark range, use its inclusive GT selection after
            sky-depth capping, matching the benchmark ``all`` population.
        sky_iou: Score predicted sky against ``sample["segmentation"]`` (GT
            sky). The explicit variant uses ``sample["pred_sky_mask"]``; the
            implicit variant uses ``depth >= sky_depth`` on metric predictions
            before calibration and capping. Read-only: no depth metric
            changes. Adds ``sky_segmentation`` (summaries and per-file values)
            and ``sky_segmentation_info`` (provenance) to the result.
        pred_sky_mask_enabled: Exclude ``sample["pred_sky_mask"]`` pixels
            (the prediction's own sky) from every metric and the affine fit,
            like ``sky_mask_enabled`` does for GT sky. Samples without a mask
            are scored in full. Adds ``pred_sky_masking`` (how many evaluable
            GT pixels were excluded) to the result.
        spatial_alignment: How a GT/prediction resolution mismatch is
            reconciled: ``auto``, ``crop`` or ``resize``
            (:func:`~euler_eval.data.classify_spatial_alignment`). Metrics
            run on the GT grid: a crop trims the GT to the region the
            prediction covers, a resize moves the prediction onto the GT
            (:func:`~euler_eval.data.align_to_ground_truth`), so GT depth
            is never interpolated.

    Returns:
        Dictionary containing depth aggregate/per-file metrics with:
        optional ``depth_native`` and/or ``depth_metric`` semantic branches,
        backward-compatible canonical ``depth``, and optionally
        per-space ``depth_benchmark`` summaries and ``sky_segmentation``.
    """
    validate_sky_depth(sky_depth)
    valid_alignment_modes = {"none", "auto_affine", "affine"}
    if alignment_mode not in valid_alignment_modes:
        raise ValueError(
            f"Invalid alignment_mode '{alignment_mode}'. "
            f"Expected one of {sorted(valid_alignment_modes)}."
        )
    valid_input_space_hints = {None, "relative", "affine"}
    if input_space_hint not in valid_input_space_hints:
        raise ValueError(
            f"Invalid input_space_hint '{input_space_hint}'. "
            "Expected None, 'relative', or 'affine'."
        )

    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("Dataset has no matched samples")

    print(f"Initializing depth metrics (device: {device})...")
    lpips_metric = LPIPSMetric(device=device)
    fid_kid_metric = FIDKIDMetric(device=device)

    def _init_metric_store(temp_dir: Path, name: str) -> dict:
        return {
            "psnr_values": [],
            "ssim_values": [],
            "lpips_values": [],
            "silog_full_values": [],
            "edge_f1_results": [],
            "pred_depth_paths": [],
            "absrel_store": _StreamingValueStore(str(temp_dir / f"{name}_absrel.bin")),
            "rmse_store": _StreamingValueStore(str(temp_dir / f"{name}_rmse.bin")),
            "distribution": (
                ErrorDistribution(distribution_config) if distribution_config else None
            ),
            "silog_store": _StreamingValueStore(str(temp_dir / f"{name}_silog.bin")),
            "normal_store": _StreamingValueStore(str(temp_dir / f"{name}_normal.bin")),
            "normal_below_11_25": 0,
            "normal_below_22_5": 0,
            "normal_below_30": 0,
            "standard_store": init_standard_depth_store(),
        }

    def _compute_branch_metrics(
        depth_gt: np.ndarray,
        depth_pred: np.ndarray,
        valid_mask: Optional[np.ndarray],
        defer_to_batcher: bool = False,
        *,
        intrinsics: Optional[np.ndarray] = None,
        depth_is_radial: bool = False,
        distribution_mask: Optional[np.ndarray] = None,
    ) -> dict:
        standard_metrics, standard_pool_stats = compute_standard_depth_metrics(
            depth_pred, depth_gt, valid_mask=valid_mask
        )
        if defer_to_batcher:
            # Batched on GPU by depth_metrics_batcher; callback patches.
            psnr_val = float("nan")
            psnr_meta: dict = {}
            ssim_val = float("nan")
            ssim_meta = {}
            absrel_arr = None
            absrel_meta = {}
            rmse_arr = None
            silog_arr = None
            silog_val = float("nan")
        else:
            psnr_val, psnr_meta = compute_psnr(
                depth_pred, depth_gt, valid_mask=valid_mask, return_metadata=True
            )
            ssim_val, ssim_meta = compute_ssim(
                depth_pred, depth_gt, return_metadata=True
            )
            absrel_arr, absrel_meta = compute_absrel(
                depth_pred, depth_gt, valid_mask=valid_mask, return_metadata=True
            )
            rmse_arr = compute_rmse_per_pixel(
                depth_pred, depth_gt, valid_mask=valid_mask
            )
            silog_arr = compute_silog_per_pixel(
                depth_pred, depth_gt, valid_mask=valid_mask
            )
            silog_val = compute_scale_invariant_log_error(
                depth_pred, depth_gt, valid_mask=valid_mask
            )
        normal_angles, normal_meta = compute_normal_angles(
            depth_pred,
            depth_gt,
            valid_mask,
            intrinsics=intrinsics,
            is_radial=depth_is_radial,
            return_metadata=True,
        )
        edge_f1 = compute_depth_edge_f1(depth_pred, depth_gt, valid_mask=valid_mask)

        return {
            "distribution_errors": (
                depth_error_magnitudes(
                    depth_pred, depth_gt, valid_mask, selection_mask=distribution_mask
                )
                if distribution_config else None
            ),
            "psnr_val": psnr_val,
            "psnr_meta": psnr_meta,
            "ssim_val": ssim_val,
            "ssim_meta": ssim_meta,
            # LPIPS is computed later in batches via _LPIPSBatcher for GPU
            # efficiency; a NaN placeholder keeps _append_metrics and
            # _build_per_file_depth_value index-aligned until the batcher
            # patches the real values.
            "lpips_val": float("nan"),
            "absrel_arr": absrel_arr,
            "absrel_meta": absrel_meta,
            "rmse_arr": rmse_arr,
            "silog_arr": silog_arr,
            "silog_full": silog_val,
            "standard_metrics": standard_metrics,
            "standard_pool_stats": standard_pool_stats,
            "normal_angles": normal_angles,
            "normal_meta": normal_meta,
            "edge_f1": edge_f1,
        }

    def _append_metrics(store: dict, metrics: dict, pred_depth_path: str) -> None:
        if store["distribution"] is not None:
            metrics["distributions"] = store["distribution"].add(
                metrics.pop("distribution_errors")
            )
        store["psnr_values"].append(metrics["psnr_val"])
        store["ssim_values"].append(metrics["ssim_val"])
        store["lpips_values"].append(metrics["lpips_val"])
        store["silog_full_values"].append(metrics["silog_full"])
        store["edge_f1_results"].append(metrics["edge_f1"])
        store["pred_depth_paths"].append(pred_depth_path)
        append_standard_depth_metrics(
            store["standard_store"],
            metrics["standard_metrics"],
            metrics["standard_pool_stats"],
        )
        # When deferred to the GPU depth batcher, these per-pixel arrays are
        # appended from the enqueue callback instead (order-invariant for
        # quantile aggregation).
        if metrics["absrel_arr"] is not None:
            store["absrel_store"].append(metrics["absrel_arr"])
        if metrics["rmse_arr"] is not None:
            store["rmse_store"].append(np.sqrt(metrics["rmse_arr"]))
        if metrics["silog_arr"] is not None:
            store["silog_store"].append(metrics["silog_arr"])
        store["normal_store"].append(metrics["normal_angles"])
        if len(metrics["normal_angles"]) > 0:
            store["normal_below_11_25"] += int(np.sum(metrics["normal_angles"] < 11.25))
            store["normal_below_22_5"] += int(np.sum(metrics["normal_angles"] < 22.5))
            store["normal_below_30"] += int(np.sum(metrics["normal_angles"] < 30.0))

    def _build_valid_mask(
        depth_gt: np.ndarray, depth_pred: np.ndarray, sky_valid: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        if sky_valid is None:
            return None
        return (
            (depth_gt > 0)
            & (depth_pred > 0)
            & np.isfinite(depth_gt)
            & np.isfinite(depth_pred)
            & sky_valid
        )

    def _safe_mean(values: list[float]) -> Optional[float]:
        valid = [float(v) for v in values if np.isfinite(v)]
        if not valid:
            return None
        return float(np.mean(valid))

    def _build_depth_summary(store: dict, gt_depth_paths: list[str]) -> dict:
        absrel_median, absrel_p90 = store["absrel_store"].quantiles([0.5, 0.9])
        rmse_median, rmse_p90 = store["rmse_store"].quantiles([0.5, 0.9])
        silog_median, silog_p90 = store["silog_store"].quantiles([0.5, 0.9])
        normal_median = store["normal_store"].quantiles([0.5])[0]
        normal_count = store["normal_store"].count
        edge_f1_agg = aggregate_edge_f1(store["edge_f1_results"])

        fid_value = fid_kid_metric.compute_fid(
            gt_depth_paths, store["pred_depth_paths"], batch_size, num_workers
        )
        kid_mean, kid_std = fid_kid_metric.compute_kid(
            gt_depth_paths, store["pred_depth_paths"], batch_size, num_workers
        )

        if normal_count > 0:
            normal_mean = store["normal_store"].mean()
            pct_11_25 = store["normal_below_11_25"] / normal_count * 100.0
            pct_22_5 = store["normal_below_22_5"] / normal_count * 100.0
            pct_30 = store["normal_below_30"] / normal_count * 100.0
        else:
            normal_mean = float("nan")
            pct_11_25 = float("nan")
            pct_22_5 = float("nan")
            pct_30 = float("nan")

        return {
            **_distribution_summary(store),
            "image_quality": {
                "psnr": _safe_mean(store["psnr_values"]),
                "ssim": _safe_mean(store["ssim_values"]),
                "lpips": _safe_mean(store["lpips_values"]),
                "fid": fid_value,
                "kid_mean": kid_mean,
                "kid_std": kid_std,
            },
            "standard": summarize_standard_depth_store(store["standard_store"]),
            "depth_metrics": {
                "absrel": {"median": absrel_median, "p90": absrel_p90},
                "rmse": {"median": rmse_median, "p90": rmse_p90},
                "silog": {
                    "mean": _safe_mean(store["silog_full_values"]),
                    "median": silog_median,
                    "p90": silog_p90,
                },
            },
            "geometric_metrics": {
                "normal_consistency": {
                    "mean_angle": normal_mean,
                    "median_angle": normal_median,
                    "percent_below_11_25": pct_11_25,
                    "percent_below_22_5": pct_22_5,
                    "percent_below_30": pct_30,
                },
                "depth_edge_f1": {
                    "precision": edge_f1_agg["precision"],
                    "recall": edge_f1_agg["recall"],
                    "f1": edge_f1_agg["f1"],
                },
            },
        }

    def _build_per_file_depth_value(metrics: dict) -> dict:
        absrel_arr = metrics["absrel_arr"]
        rmse_arr = metrics["rmse_arr"]
        normal_angles = metrics["normal_angles"]
        edge_f1 = metrics["edge_f1"]

        return {
            **(
                {"distributions": metrics["distributions"]}
                if distribution_config else {}
            ),
            "image_quality": {
                "psnr": float(metrics["psnr_val"])
                if np.isfinite(metrics["psnr_val"])
                else None,
                "ssim": float(metrics["ssim_val"])
                if np.isfinite(metrics["ssim_val"])
                else None,
                "lpips": float(metrics["lpips_val"])
                if np.isfinite(metrics["lpips_val"])
                else None,
            },
            "standard": _per_file_standard(metrics["standard_metrics"]),
            "depth_metrics": {
                # absrel/rmse start None when the depth batcher is deferred; the
                # enqueue callback patches them with the batched values.
                "absrel": float(np.mean(absrel_arr))
                if absrel_arr is not None and len(absrel_arr) > 0
                else None,
                "rmse": float(np.sqrt(np.mean(rmse_arr)))
                if rmse_arr is not None and len(rmse_arr) > 0
                else None,
                "silog": float(metrics["silog_full"])
                if np.isfinite(metrics["silog_full"])
                else None,
            },
            "geometric_metrics": {
                "normal_consistency": {
                    "mean_angle": float(np.mean(normal_angles))
                    if len(normal_angles) > 0
                    else None,
                },
                "depth_edge_f1": {
                    "precision": float(edge_f1["precision"]),
                    "recall": float(edge_f1["recall"]),
                    "f1": float(edge_f1["f1"]),
                },
            },
        }

    def _apply_depth_batch_result(
        result: dict, metrics: dict, store: dict, slot: int, per_file: dict
    ) -> None:
        """Patch deferred depth-metric placeholders with batched GPU results."""
        psnr_val = result["psnr_val"]
        ssim_val = result["ssim_val"]
        absrel_arr = result["absrel_arr"]
        rmse_arr = result["rmse_arr"]
        silog_arr = result["silog_arr"]
        silog_full = result["silog_full"]

        metrics["psnr_val"] = psnr_val
        metrics["psnr_meta"] = result["psnr_meta"]
        metrics["ssim_val"] = ssim_val
        metrics["ssim_meta"] = result["ssim_meta"]
        metrics["absrel_arr"] = absrel_arr
        metrics["absrel_meta"] = result["absrel_meta"]
        metrics["rmse_arr"] = rmse_arr
        metrics["silog_arr"] = silog_arr
        metrics["silog_full"] = silog_full

        store["psnr_values"][slot] = psnr_val
        store["ssim_values"][slot] = ssim_val
        store["silog_full_values"][slot] = silog_full

        # Streaming-store appends are order-invariant for quantile aggregation.
        store["absrel_store"].append(absrel_arr)
        store["rmse_store"].append(np.sqrt(rmse_arr))
        store["silog_store"].append(silog_arr)

        per_file["image_quality"]["psnr"] = (
            float(psnr_val) if np.isfinite(psnr_val) else None
        )
        per_file["image_quality"]["ssim"] = (
            float(ssim_val) if np.isfinite(ssim_val) else None
        )
        per_file["depth_metrics"]["absrel"] = (
            float(np.mean(absrel_arr)) if len(absrel_arr) > 0 else None
        )
        per_file["depth_metrics"]["rmse"] = (
            float(np.sqrt(np.mean(rmse_arr))) if len(rmse_arr) > 0 else None
        )
        per_file["depth_metrics"]["silog"] = (
            float(silog_full) if np.isfinite(silog_full) else None
        )

    def _run_deferred_depth_sanity(
        checker, metrics: dict, entry_id: str
    ) -> None:
        """Sanity checks that depend on the batched PSNR/SSIM/AbsRel/RMSE/SILog."""
        pm = metrics["psnr_meta"]
        if pm.get("max_val_used") is not None:
            checker.validate_depth_psnr(
                metrics["psnr_val"], pm["max_val_used"], entry_id
            )
        sm = metrics["ssim_meta"]
        if sm.get("depth_range") is not None:
            checker.validate_depth_ssim(
                metrics["ssim_val"], sm["depth_range"], entry_id
            )
        am = metrics["absrel_meta"]
        if am.get("median") is not None:
            checker.validate_depth_absrel(am["median"], am["p90"], entry_id)
        if sm.get("depth_range") is not None and len(metrics["rmse_arr"]) > 0:
            rmse_val = float(np.sqrt(np.mean(metrics["rmse_arr"])))
            checker.validate_depth_rmse(rmse_val, sm["depth_range"], entry_id)
        sv = metrics["silog_full"]
        if np.isfinite(sv):
            checker.validate_depth_silog(sv, entry_id)

    logged_stats = False
    logged_alignment = False
    normalized_predictions = False
    alignment_applied = False
    input_space_detected = "unknown"
    gt_native_dims: Optional[tuple[int, int]] = None
    pred_native_dims: Optional[tuple[int, int]] = None
    evaluated_dims: Optional[tuple[int, int]] = None
    spatial_method = "none"
    # Protocol bookkeeping: how samples were put on the GT grid, what the
    # depth cap changed, and per-item pixel counts (pooling weights).
    spatial_tracker = _SpatialTracker()
    crop_origin: Optional[tuple[int, int]] = None
    prediction_resample: list = [1, 1]
    cap_clipping = _CapClipping()
    branch_stats: dict = {}

    if alignment_mode == "none":
        print("Depth alignment mode: none")
    elif alignment_mode == "auto_affine":
        print("Depth alignment mode: auto_affine (normalized-depth detection)")
    else:
        print("Depth alignment mode: affine (always apply scale-and-shift)")

    with tempfile.TemporaryDirectory(prefix="euler_eval_depth_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        gt_depth_dir = temp_dir / "gt_depth"
        raw_pred_dir = temp_dir / "raw_pred"
        aligned_pred_dir = temp_dir / "aligned_pred"
        gt_depth_dir.mkdir()
        raw_pred_dir.mkdir()
        aligned_pred_dir.mkdir()

        stores = {
            "raw": _init_metric_store(temp_dir, "raw"),
            "aligned": _init_metric_store(temp_dir, "aligned"),
        }
        gt_depth_paths: list[str] = []
        per_file_metrics = {}

        lpips_batcher = _LPIPSBatcher(lpips_metric, batch_size=batch_size)
        depth_metrics_batcher = (
            GPUDepthMetricsBatcher(device=device, batch_size=batch_size)
            if GPUDepthMetricsBatcher.is_available(device)
            else None
        )

        benchmark_stores = None
        benchmark_boundaries = None
        if benchmark_depth_range is not None:
            bm_min, bm_max = benchmark_depth_range
            print(
                f"Benchmark depth range: [{bm_min}, {bm_max}] meters "
                f"(square-root-scaled near/mid/far bins)"
            )
            benchmark_stores = {
                "native": {
                    bn: _init_benchmark_bin_store(
                        temp_dir, f"bench_native_{bn}", distribution_config
                    )
                    for bn in _BENCHMARK_BIN_NAMES
                },
                "metric": {
                    bn: _init_benchmark_bin_store(
                        temp_dir, f"bench_metric_{bn}", distribution_config
                    )
                    for bn in _BENCHMARK_BIN_NAMES
                },
            }

        try:
            print("Computing per-image depth metrics...")
            depth_iter = _prefetched_iter(dataset, num_workers)
            sky_coverage = _SkyMaskCoverage()
            sky_iou_scores = _SkyIoU(sky_depth, spatial_alignment) if sky_iou else None
            pred_sky_masking = (
                _PredictedSkyMasking() if pred_sky_mask_enabled else None
            )
            head_grid = pred_head_source_grid(dataset)
            # Declared invalid sentinels never count as measurements.
            gt_sentinel = declared_invalid_sentinel(dataset, "gt")
            pred_sentinel = declared_invalid_sentinel(dataset, "pred")
            reported_mode = spatial_alignment
            for i, sample in tqdm(
                depth_iter,
                total=num_samples,
                desc="Processing depth pairs",
            ):
                # A prediction's recorded source_grid beats the shape guess of 'auto'.
                alignment = sample_spatial_alignment(sample, spatial_alignment, head_grid)
                if i == 0:
                    reported_mode = spatial_alignment_mode(alignment)
                hierarchy, entry_id = _extract_hierarchy(sample)

                depth_gt = mask_invalid_sentinel(
                    to_numpy_depth(sample["gt"]), gt_sentinel, fill=0.0
                )
                depth_pred = mask_invalid_sentinel(
                    to_numpy_depth(sample["pred"]), pred_sentinel, fill=np.nan
                )

                gt_shape, pred_shape = depth_gt.shape[:2], depth_pred.shape[:2]
                # The GT stays as measured: a crop trims it to the region the
                # prediction covers, a resize moves the prediction onto it.
                depth_pred, depth_gt, sample_method = align_to_ground_truth(
                    depth_pred, depth_gt, spatial_alignment=alignment
                )
                sample_origin = _crop_origin(sample_method, alignment, pred_shape)
                spatial_tracker.add(
                    sample_method, gt_shape, pred_shape, depth_gt.shape[:2],
                    sample_origin or (0, 0),
                )
                if i == 0:
                    gt_native_dims, pred_native_dims = gt_shape, pred_shape
                    spatial_method = sample_method
                    evaluated_dims = depth_gt.shape[:2]
                    crop_origin = sample_origin
                    prediction_resample = _prediction_resample(
                        sample_method, alignment, gt_shape, pred_shape
                    )
                if sample_method != "none" and not logged_alignment:
                    print(
                        f"  Aligning GT {gt_shape} and pred {pred_shape} "
                        f"({sample_method}): evaluated on {depth_gt.shape[:2]}"
                    )
                    logged_alignment = True

                intrinsics_K = _get_intrinsics_K(sample)
                # Intrinsics describe the GT grid, which is the evaluated grid:
                # a crop keeps its pixel origin and a resize moves only the
                # prediction.
                evaluated_K = intrinsics_K
                # process_depth() converts planar depth to radial whenever
                # intrinsics are available, so both maps are radial from here
                # on unless the dataset had neither.
                depth_is_radial = bool(is_radial or intrinsics_K is not None)

                sky_valid = None
                if sky_mask_enabled:
                    sky_valid = _get_sky_mask(sample)
                    sky_coverage.add(sky_valid)
                    if (
                        sky_valid is not None
                        and sky_valid.shape[:2] != depth_pred.shape[:2]
                    ):
                        sky_valid = align_to_prediction(
                            sky_valid, depth_pred, spatial_alignment=alignment
                        )

                if i == 0:
                    pred_min = float(np.nanmin(depth_pred))
                    pred_max = float(np.nanmax(depth_pred))
                    if input_space_hint in {"relative", "affine"}:
                        normalized_predictions = True
                        input_space_detected = input_space_hint
                        print(
                            f"  Detected native depth space: {input_space_hint} "
                            f"(declared; range [{pred_min:.3f}, {pred_max:.3f}])"
                        )
                    elif pred_max <= 1.0 + 1e-3 and pred_min >= -1.0 - 1e-3:
                        normalized_predictions = True
                        input_space_detected = "normalized"
                        print(
                            f"  Detected native depth space: normalized "
                            f"(range [{pred_min:.3f}, {pred_max:.3f}])"
                        )
                    else:
                        input_space_detected = "metric"
                        print(
                            f"  Detected native depth space: metric "
                            f"(range [{pred_min:.1f}, {pred_max:.1f}])"
                        )
                        if alignment_mode == "auto_affine":
                            print("  Scale-and-shift: skipping calibration")

                depth_gt = process_depth(depth_gt, is_radial, intrinsics_K)
                depth_pred_raw = process_depth(depth_pred, is_radial, intrinsics_K)
                pred_sky_mask = (
                    _get_prediction_sky_mask(sample, depth_pred, alignment)
                    if sky_depth is not None
                    else None
                )
                # Sky IoU reads the converted prediction before calibration
                # and capping; it never modifies depth or masks.
                sky_iou_values = None
                if sky_iou_scores is not None:
                    if i == 0:
                        sky_iou_scores.set_input_space(
                            normalized_predictions, input_space_detected
                        )
                    sky_iou_values = sky_iou_scores.add(
                        sample, depth_pred, depth_pred_raw, alignment
                    )
                gt_sky_valid = sky_valid
                sky_valid, masked_pred_sky = _mask_predicted_sky(
                    pred_sky_masking, sample, depth_pred, sky_valid, alignment
                )

                if alignment_mode == "none":
                    depth_pred_aligned = depth_pred_raw
                else:
                    do_alignment = alignment_mode == "affine" or normalized_predictions
                    if do_alignment:
                        if sky_mask_enabled and i == 0:
                            print(
                                "  Scale-and-shift: fitting on GT depth <= P95 "
                                "when sky masking is enabled"
                            )
                        fit_source = depth_pred if normalized_predictions else depth_pred_raw
                        fit_mask = (
                            (depth_gt > 0)
                            & np.isfinite(depth_gt)
                            & np.isfinite(fit_source)
                        )
                        if sky_valid is not None:
                            fit_mask = fit_mask & sky_valid
                        if pred_sky_mask is not None:
                            fit_mask &= ~pred_sky_mask
                        depth_pred_aligned, s, t = compute_scale_and_shift(
                            fit_source,
                            depth_gt,
                            fit_mask,
                            max_gt_percentile=(
                                SKY_MASK_ALIGNMENT_MAX_GT_PERCENTILE
                                if sky_mask_enabled
                                else None
                            ),
                        )
                        alignment_applied = True
                        if verbose and not logged_stats:
                            print(f"  Fitted scale={s:.4f}, shift={t:.4f}")
                    else:
                        depth_pred_aligned = depth_pred_raw

                uncapped = (depth_gt, depth_pred_raw, depth_pred_aligned)
                depth_gt, depth_pred_raw, depth_pred_aligned = _apply_sky_depth(
                    depth_gt, depth_pred_raw, depth_pred_aligned,
                    sky_depth, pred_sky_mask,
                )
                if pred_sky_masking is not None:
                    pred_sky_masking.add(
                        masked_pred_sky, _evaluable_gt(depth_gt, gt_sky_valid)
                    )

                # The default histogram and benchmark metrics must select the
                # same evaluated GT, after conversion/alignment and depth caps.
                bm_bins = None
                if benchmark_stores is not None:
                    bm_bins = get_benchmark_depth_bins(
                        depth_gt, *benchmark_depth_range
                    )
                    if benchmark_boundaries is None:
                        benchmark_boundaries = bm_bins["boundaries"]
                distribution_mask = bm_bins["all"] if bm_bins is not None else None

                if verbose and not logged_stats:
                    _log_sample_stats(depth_gt, depth_pred_aligned, "DEPTH")
                    logged_stats = True

                gt_depth_path = _write_npy_array(str(gt_depth_dir), i, depth_gt)
                raw_pred_path = _write_npy_array(str(raw_pred_dir), i, depth_pred_raw)
                gt_depth_paths.append(gt_depth_path)

                defer_depth = depth_metrics_batcher is not None
                raw_valid_mask = _build_valid_mask(depth_gt, depth_pred_raw, sky_valid)
                raw_metrics = _compute_branch_metrics(
                    depth_gt,
                    depth_pred_raw,
                    raw_valid_mask,
                    defer_to_batcher=defer_depth,
                    intrinsics=evaluated_K,
                    depth_is_radial=depth_is_radial,
                    distribution_mask=distribution_mask,
                )
                _append_metrics(stores["raw"], raw_metrics, raw_pred_path)

                if depth_pred_aligned is depth_pred_raw:
                    aligned_metrics = raw_metrics
                    aligned_valid_mask = raw_valid_mask
                else:
                    aligned_valid_mask = _build_valid_mask(
                        depth_gt, depth_pred_aligned, sky_valid
                    )
                    aligned_metrics = _compute_branch_metrics(
                        depth_gt,
                        depth_pred_aligned,
                        aligned_valid_mask,
                        defer_to_batcher=defer_depth,
                        intrinsics=evaluated_K,
                        depth_is_radial=depth_is_radial,
                        distribution_mask=distribution_mask,
                    )
                    aligned_pred_path = _write_npy_array(
                        str(aligned_pred_dir), i, depth_pred_aligned
                    )
                    _append_metrics(stores["aligned"], aligned_metrics, aligned_pred_path)

                if sky_depth is not None:
                    gt_capped = _changed(uncapped[0], depth_gt)
                    cap_clipping.add(
                        "raw",
                        _scored_depth_mask(depth_gt, depth_pred_raw, raw_valid_mask),
                        gt_capped | _changed(uncapped[1], depth_pred_raw),
                    )
                    if depth_pred_aligned is not depth_pred_raw:
                        cap_clipping.add(
                            "aligned",
                            _scored_depth_mask(
                                depth_gt, depth_pred_aligned, aligned_valid_mask
                            ),
                            gt_capped | _changed(uncapped[2], depth_pred_aligned),
                        )
                item_stats = {
                    "raw": {
                        "standard.count": int(raw_metrics["standard_pool_stats"]["count"])
                    }
                }
                item_stats["aligned"] = (
                    item_stats["raw"]
                    if aligned_metrics is raw_metrics
                    else {
                        "standard.count": int(
                            aligned_metrics["standard_pool_stats"]["count"]
                        )
                    }
                )
                branch_stats[_item_id(hierarchy, entry_id)] = item_stats

                raw_value = _build_per_file_depth_value(raw_metrics)
                metric_value = (
                    raw_value
                    if aligned_metrics is raw_metrics
                    else _build_per_file_depth_value(aligned_metrics)
                )
                emit_native = alignment_applied or normalized_predictions
                emit_metric = alignment_applied or not normalized_predictions
                canonical_value = metric_value if emit_metric else raw_value
                file_metrics = {
                    "depth": canonical_value,
                }
                if emit_native:
                    file_metrics["depth_native"] = raw_value
                if emit_metric:
                    file_metrics["depth_metric"] = metric_value
                if sky_iou_values is not None:
                    file_metrics["sky_segmentation"] = sky_iou_values
                set_value(
                    per_file_metrics,
                    hierarchy,
                    entry_id,
                    {
                        "id": entry_id,
                        "metrics": file_metrics,
                    },
                )

                # -- Enqueue batched LPIPS; callbacks patch the placeholders --
                raw_lpips_slot = len(stores["raw"]["lpips_values"]) - 1

                def _raw_lpips_cb(
                    v,
                    _store=stores["raw"],
                    _slot=raw_lpips_slot,
                    _per_file=raw_value,
                ):
                    val = float(v) if np.isfinite(v) else float("nan")
                    _store["lpips_values"][_slot] = val
                    _per_file["image_quality"]["lpips"] = (
                        val if np.isfinite(val) else None
                    )

                lpips_batcher.enqueue(depth_pred_raw, depth_gt, _raw_lpips_cb)

                if aligned_metrics is not raw_metrics:
                    aligned_lpips_slot = len(stores["aligned"]["lpips_values"]) - 1

                    def _aligned_lpips_cb(
                        v,
                        _store=stores["aligned"],
                        _slot=aligned_lpips_slot,
                        _per_file=metric_value,
                    ):
                        val = float(v) if np.isfinite(v) else float("nan")
                        _store["lpips_values"][_slot] = val
                        _per_file["image_quality"]["lpips"] = (
                            val if np.isfinite(val) else None
                        )

                    lpips_batcher.enqueue(
                        depth_pred_aligned, depth_gt, _aligned_lpips_cb
                    )

                # -- Enqueue batched GPU depth metrics; callbacks patch the
                # placeholders that _compute_branch_metrics(defer_to_batcher=True)
                # left behind and run the deferred sanity checks on the
                # canonical emitted branch.
                if defer_depth:
                    raw_depth_slot = len(stores["raw"]["psnr_values"]) - 1
                    # When aligned == raw, there is only one enqueue; run the
                    # aligned sanity inside the raw callback since aligned_metrics
                    # is the same dict.
                    run_sanity_in_raw = (
                        aligned_metrics is raw_metrics and sanity_checker is not None
                    )

                    def _raw_depth_cb(
                        result,
                        _metrics=raw_metrics,
                        _store=stores["raw"],
                        _slot=raw_depth_slot,
                        _pf=raw_value,
                        _sanity_in_cb=run_sanity_in_raw,
                        _sanity=sanity_checker,
                        _entry_id=entry_id,
                    ):
                        _apply_depth_batch_result(
                            result, _metrics, _store, _slot, _pf
                        )
                        if _sanity_in_cb:
                            _run_deferred_depth_sanity(
                                _sanity, _metrics, _entry_id
                            )

                    depth_metrics_batcher.enqueue(
                        depth_pred_raw, depth_gt, raw_valid_mask, _raw_depth_cb
                    )

                    if aligned_metrics is not raw_metrics:
                        aligned_depth_slot = (
                            len(stores["aligned"]["psnr_values"]) - 1
                        )

                        def _aligned_depth_cb(
                            result,
                            _metrics=aligned_metrics,
                            _store=stores["aligned"],
                            _slot=aligned_depth_slot,
                            _pf=metric_value,
                            _sanity=sanity_checker,
                            _entry_id=entry_id,
                        ):
                            _apply_depth_batch_result(
                                result, _metrics, _store, _slot, _pf
                            )
                            if _sanity is not None:
                                _run_deferred_depth_sanity(
                                    _sanity, _metrics, _entry_id
                                )

                        depth_metrics_batcher.enqueue(
                            depth_pred_aligned,
                            depth_gt,
                            aligned_valid_mask,
                            _aligned_depth_cb,
                        )

                # -- Benchmark depth-range metrics per emitted semantic space --
                # Per-file values of the standard metrics per bin (and their
                # pixel counts, the pooling weights) let consumers recompute
                # the bin aggregates on any subset of files.
                if benchmark_stores is not None:
                    for bn in _BENCHMARK_BIN_NAMES:
                        native_bin_mask = bm_bins[bn].copy()
                        native_bin_mask &= (depth_pred_raw > 0) & np.isfinite(
                            depth_pred_raw
                        )
                        if sky_valid is not None:
                            native_bin_mask &= sky_valid
                        item_stats["raw"][f"standard.{bn}.count"] = int(
                            np.count_nonzero(native_bin_mask)
                        )
                        if native_bin_mask.any():
                            bm_store = benchmark_stores["native"][bn]
                            bm_absrel = compute_absrel(
                                depth_pred_raw, depth_gt, valid_mask=native_bin_mask
                            )
                            bm_rmse = compute_rmse_per_pixel(
                                depth_pred_raw, depth_gt, valid_mask=native_bin_mask
                            )
                            bm_silog_arr = compute_silog_per_pixel(
                                depth_pred_raw, depth_gt, valid_mask=native_bin_mask
                            )
                            bm_silog_val = compute_scale_invariant_log_error(
                                depth_pred_raw, depth_gt, valid_mask=native_bin_mask
                            )
                            bm_standard, bm_standard_pool = compute_standard_depth_metrics(
                                depth_pred_raw, depth_gt, valid_mask=native_bin_mask
                            )
                            raw_value["standard"][bn] = _per_file_standard(bm_standard)
                            bm_normals = compute_normal_angles(
                                depth_pred_raw,
                                depth_gt,
                                native_bin_mask,
                                intrinsics=evaluated_K,
                                is_radial=depth_is_radial,
                            )

                            bm_store["absrel_store"].append(bm_absrel)
                            bm_store["rmse_store"].append(np.sqrt(bm_rmse))
                            if bm_store["distribution"] is not None:
                                bm_store["distribution"].add(
                                    depth_error_magnitudes(
                                        depth_pred_raw, depth_gt, native_bin_mask
                                    )
                                )
                            bm_store["silog_store"].append(bm_silog_arr)
                            bm_store["silog_full_values"].append(bm_silog_val)
                            append_standard_depth_metrics(
                                bm_store["standard_store"],
                                bm_standard,
                                bm_standard_pool,
                            )
                            bm_store["normal_store"].append(bm_normals)
                            if len(bm_normals) > 0:
                                bm_store["normal_below_11_25"] += int(
                                    np.sum(bm_normals < 11.25)
                                )
                                bm_store["normal_below_22_5"] += int(
                                    np.sum(bm_normals < 22.5)
                                )
                                bm_store["normal_below_30"] += int(
                                    np.sum(bm_normals < 30.0)
                                )

                        if aligned_metrics is not raw_metrics:
                            metric_bin_mask = bm_bins[bn].copy()
                            metric_bin_mask &= (depth_pred_aligned > 0) & np.isfinite(
                                depth_pred_aligned
                            )
                            if sky_valid is not None:
                                metric_bin_mask &= sky_valid
                            item_stats["aligned"][f"standard.{bn}.count"] = int(
                                np.count_nonzero(metric_bin_mask)
                            )
                            if metric_bin_mask.any():
                                bm_store = benchmark_stores["metric"][bn]
                                bm_absrel = compute_absrel(
                                    depth_pred_aligned,
                                    depth_gt,
                                    valid_mask=metric_bin_mask,
                                )
                                bm_rmse = compute_rmse_per_pixel(
                                    depth_pred_aligned,
                                    depth_gt,
                                    valid_mask=metric_bin_mask,
                                )
                                bm_silog_arr = compute_silog_per_pixel(
                                    depth_pred_aligned,
                                    depth_gt,
                                    valid_mask=metric_bin_mask,
                                )
                                bm_silog_val = compute_scale_invariant_log_error(
                                    depth_pred_aligned,
                                    depth_gt,
                                    valid_mask=metric_bin_mask,
                                )
                                bm_standard, bm_standard_pool = compute_standard_depth_metrics(
                                    depth_pred_aligned,
                                    depth_gt,
                                    valid_mask=metric_bin_mask,
                                )
                                metric_value["standard"][bn] = _per_file_standard(
                                    bm_standard
                                )
                                bm_normals = compute_normal_angles(
                                    depth_pred_aligned,
                                    depth_gt,
                                    metric_bin_mask,
                                    intrinsics=evaluated_K,
                                    is_radial=depth_is_radial,
                                )

                                bm_store["absrel_store"].append(bm_absrel)
                                bm_store["rmse_store"].append(np.sqrt(bm_rmse))
                                if bm_store["distribution"] is not None:
                                    bm_store["distribution"].add(
                                        depth_error_magnitudes(
                                            depth_pred_aligned, depth_gt, metric_bin_mask
                                        )
                                    )
                                bm_store["silog_store"].append(bm_silog_arr)
                                bm_store["silog_full_values"].append(bm_silog_val)
                                append_standard_depth_metrics(
                                    bm_store["standard_store"],
                                    bm_standard,
                                    bm_standard_pool,
                                )
                                bm_store["normal_store"].append(bm_normals)
                                if len(bm_normals) > 0:
                                    bm_store["normal_below_11_25"] += int(
                                        np.sum(bm_normals < 11.25)
                                    )
                                    bm_store["normal_below_22_5"] += int(
                                        np.sum(bm_normals < 22.5)
                                    )
                                    bm_store["normal_below_30"] += int(
                                        np.sum(bm_normals < 30.0)
                                    )

                if sanity_checker is not None:
                    canonical_pred = depth_pred_aligned if (
                        alignment_applied or not normalized_predictions
                    ) else depth_pred_raw
                    canonical_metrics = aligned_metrics if (
                        alignment_applied or not normalized_predictions
                    ) else raw_metrics
                    sanity_checker.validate_depth_input(
                        depth_gt, canonical_pred, entry_id
                    )
                    if not defer_depth:
                        # When deferred, the batcher callback runs these.
                        _run_deferred_depth_sanity(
                            sanity_checker, canonical_metrics, entry_id
                        )
                    nm = canonical_metrics["normal_meta"]
                    if nm["mean_angle"] is not None:
                        sanity_checker.validate_normal_consistency(
                            nm["mean_angle"], nm["valid_pixels_after_erosion"], entry_id
                        )
                    ef = canonical_metrics["edge_f1"]
                    sanity_checker.validate_depth_edge_f1(
                        ef["pred_edge_pixels"],
                        ef["gt_edge_pixels"],
                        ef["total_pixels"],
                        ef["f1"],
                        entry_id,
                    )

            sky_coverage.warn_if_empty("depth")
            if sky_iou_scores is not None:
                sky_iou_scores.warn("depth")
            if pred_sky_masking is not None:
                pred_sky_masking.warn_if_empty("depth")

            if depth_metrics_batcher is not None:
                print("Computing batched GPU depth metrics (tail flush)...")
                depth_metrics_batcher.finalize()

            print("Computing batched LPIPS (tail flush)...")
            lpips_batcher.finalize()

            print("Computing FID/KID (this may take a while)...")
            print("Aggregating depth results...")

            emit_native = alignment_applied or normalized_predictions
            emit_metric = alignment_applied or not normalized_predictions

            native_summary = (
                _build_depth_summary(stores["raw"], gt_depth_paths)
                if emit_native or (emit_metric and not alignment_applied)
                else None
            )
            metric_summary = None
            if emit_metric:
                if alignment_applied:
                    metric_summary = _build_depth_summary(
                        stores["aligned"], gt_depth_paths
                    )
                else:
                    metric_summary = copy.deepcopy(native_summary)
            depth_summary = metric_summary if emit_metric else native_summary

            # -- Benchmark aggregation --
            depth_benchmark = None
            if benchmark_stores is not None:
                print("Aggregating benchmark depth results...")
                depth_benchmark = {"boundaries": benchmark_boundaries}
                if emit_native or (emit_metric and not alignment_applied):
                    native_benchmark = {
                        bn: _build_benchmark_bin_summary(
                            benchmark_stores["native"][bn]
                        )
                        for bn in _BENCHMARK_BIN_NAMES
                    }
                else:
                    native_benchmark = None
                if emit_native:
                    depth_benchmark["native"] = native_benchmark
                if emit_metric:
                    if alignment_applied:
                        depth_benchmark["metric"] = {
                            bn: _build_benchmark_bin_summary(
                                benchmark_stores["metric"][bn]
                            )
                            for bn in _BENCHMARK_BIN_NAMES
                        }
                    else:
                        depth_benchmark["metric"] = copy.deepcopy(native_benchmark)

            emitted_spaces = []
            if emit_native:
                emitted_spaces.append("native")
            if emit_metric:
                emitted_spaces.append("metric")

            result = {
                "depth_native": native_summary if emit_native else None,
                "depth_metric": metric_summary if emit_metric else None,
                "depth": depth_summary,
                "depth_benchmark": depth_benchmark,
                "per_file_metrics": per_file_metrics,
                "dataset_info": {
                    "num_pairs": num_samples,
                    "gt_name": gt_name,
                    "pred_name": pred_name,
                },
                "space_info": {
                    "input_space_detected": input_space_detected,
                    "metric_space_source": (
                        "scale_shift"
                        if alignment_applied
                        else ("native" if emit_metric else None)
                    ),
                    "calibration_mode": alignment_mode,
                    "calibration_applied": alignment_applied,
                    "emitted_spaces": emitted_spaces,
                    "canonical_space": "metric" if emit_metric else "native",
                },
                "spatial_info": {
                    "gt_dimensions": {"height": gt_native_dims[0], "width": gt_native_dims[1]}
                    if gt_native_dims
                    else None,
                    "pred_dimensions": {"height": pred_native_dims[0], "width": pred_native_dims[1]}
                    if pred_native_dims
                    else None,
                    "mode": reported_mode,
                    "method": spatial_method,
                    "evaluated_dimensions": {
                        "height": evaluated_dims[0],
                        "width": evaluated_dims[1],
                    }
                    if evaluated_dims
                    else None,
                    "crop_origin": list(crop_origin) if crop_origin else None,
                    "prediction_resample": prediction_resample,
                    "uniform": spatial_tracker.uniform,
                },
                "item_statistics": _space_statistics(
                    branch_stats, emitted_spaces, alignment_applied
                ),
                "depth_cap": {
                    "clipped_fraction": cap_clipping.fraction(
                        ["raw"]
                        + (["aligned"] if alignment_applied and emit_metric else [])
                    ),
                },
            }
            if sky_iou_scores is not None:
                result["sky_segmentation"] = sky_iou_scores.summary()
                result["sky_segmentation_info"] = sky_iou_scores.info()
            if pred_sky_masking is not None:
                result["pred_sky_masking"] = pred_sky_masking.info()
            if sky_mask_enabled:
                result["gt_sky_masking"] = sky_coverage.info()
            return _finalize_depth_distributions(
                result, distribution_config, "depth", benchmark_depth_range, sky_depth
            )
        finally:
            for branch_store in stores.values():
                branch_store["absrel_store"].close()
                branch_store["rmse_store"].close()
                branch_store["silog_store"].close()
                branch_store["normal_store"].close()
            if benchmark_stores is not None:
                _close_benchmark_stores(benchmark_stores)


# ---------------------------------------------------------------------------
# Sparse pointcloud depth evaluation
# ---------------------------------------------------------------------------


def evaluate_sparse_depth_samples(
    dataset: MultiModalDataset,
    pred_is_radial: bool,
    gt_name: str = "GT",
    pred_name: str = "Pred",
    num_workers: int = 4,
    verbose: bool = False,
    sanity_checker: Optional[SanityChecker] = None,
    sky_mask_enabled: bool = False,
    alignment_mode: str = "auto_affine",
    benchmark_depth_range: Optional[tuple[float, float]] = None,
    input_space_hint: Optional[str] = None,
    sky_depth: Optional[float] = None,
    distribution_config: Optional[DistributionConfig] = None,
    sky_iou: bool = False,
    pred_sky_mask_enabled: bool = False,
    spatial_alignment: str = "auto",
) -> dict:
    """Evaluate dense depth predictions against sparse pointcloud GT.

    Sparse GT points are transformed into the camera frame, projected into the
    dense prediction image plane, and metrics are computed only at projected
    valid pixels. The emitted metric categories intentionally exclude dense
    image/geometric metrics such as SSIM, LPIPS, FID, normals, and edge F1.
    ``sky_depth`` caps projected GT and predictions and fills optional
    ``sample["pred_sky_mask"]`` pixels, as in :func:`evaluate_depth_samples`.
    ``distribution_config`` enables per-sample and pooled RMSE histograms of
    the evaluated projected pixels, using the same bins in every space and
    restricting GT to the benchmark range after sky-depth capping, if enabled.
    ``sky_iou`` scores predicted sky against GT segmentation on the dense
    prediction grid, as in :func:`evaluate_depth_samples`; sparse GT depth
    plays no part in it. ``pred_sky_mask_enabled`` drops projected points
    inside the prediction's own ``sky_mask`` from the metrics and the fit.
    ``spatial_alignment`` (``auto``, ``crop`` or ``resize``) decides whether
    a GT segmentation of another size is cropped or resized onto the
    prediction grid.
    """
    validate_sky_depth(sky_depth)
    valid_alignment_modes = {"none", "auto_affine", "affine"}
    if alignment_mode not in valid_alignment_modes:
        raise ValueError(
            f"Invalid alignment_mode '{alignment_mode}'. "
            f"Expected one of {sorted(valid_alignment_modes)}."
        )
    valid_input_space_hints = {None, "relative", "affine"}
    if input_space_hint not in valid_input_space_hints:
        raise ValueError(
            f"Invalid input_space_hint '{input_space_hint}'. "
            "Expected None, 'relative', or 'affine'."
        )

    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("Dataset has no matched samples")

    def _init_sparse_store(temp_dir: Path, name: str) -> dict:
        return {
            "silog_full_values": [],
            "pred_depth_paths": [],
            "absrel_store": _StreamingValueStore(str(temp_dir / f"{name}_absrel.bin")),
            "rmse_store": _StreamingValueStore(str(temp_dir / f"{name}_rmse.bin")),
            "distribution": (
                ErrorDistribution(distribution_config) if distribution_config else None
            ),
            "silog_store": _StreamingValueStore(str(temp_dir / f"{name}_silog.bin")),
            "standard_store": init_standard_depth_store(),
        }

    def _compute_sparse_metrics(
        depth_gt: np.ndarray,
        depth_pred: np.ndarray,
        valid_mask: np.ndarray,
        *,
        distribution_mask: Optional[np.ndarray] = None,
    ) -> dict:
        standard_metrics, standard_pool_stats = compute_standard_depth_metrics(
            depth_pred, depth_gt, valid_mask=valid_mask
        )
        absrel_arr, absrel_meta = compute_absrel(
            depth_pred, depth_gt, valid_mask=valid_mask, return_metadata=True
        )
        rmse_arr = compute_rmse_per_pixel(depth_pred, depth_gt, valid_mask=valid_mask)
        silog_arr = compute_silog_per_pixel(depth_pred, depth_gt, valid_mask=valid_mask)
        silog_val = compute_scale_invariant_log_error(
            depth_pred, depth_gt, valid_mask=valid_mask
        )
        return {
            "distribution_errors": (
                depth_error_magnitudes(
                    depth_pred, depth_gt, valid_mask, selection_mask=distribution_mask
                )
                if distribution_config else None
            ),
            "absrel_arr": absrel_arr,
            "absrel_meta": absrel_meta,
            "rmse_arr": rmse_arr,
            "silog_arr": silog_arr,
            "silog_full": silog_val,
            "standard_metrics": standard_metrics,
            "standard_pool_stats": standard_pool_stats,
            "valid_pixel_count": int(valid_mask.sum()),
        }

    def _append_sparse_metrics(store: dict, metrics: dict, pred_depth_path: str) -> None:
        if store["distribution"] is not None:
            metrics["distributions"] = store["distribution"].add(
                metrics.pop("distribution_errors")
            )
        store["silog_full_values"].append(metrics["silog_full"])
        store["pred_depth_paths"].append(pred_depth_path)
        append_standard_depth_metrics(
            store["standard_store"],
            metrics["standard_metrics"],
            metrics["standard_pool_stats"],
        )
        store["absrel_store"].append(metrics["absrel_arr"])
        store["rmse_store"].append(np.sqrt(metrics["rmse_arr"]))
        store["silog_store"].append(metrics["silog_arr"])

    def _build_sparse_valid_mask(
        depth_gt: np.ndarray,
        depth_pred: np.ndarray,
        sparse_mask: np.ndarray,
        sky_valid: Optional[np.ndarray],
    ) -> np.ndarray:
        valid_mask = (
            sparse_mask
            & (depth_gt > 0)
            & (depth_pred > 0)
            & np.isfinite(depth_gt)
            & np.isfinite(depth_pred)
        )
        if sky_valid is not None:
            valid_mask &= sky_valid
        return valid_mask

    def _safe_mean(values: list[float]) -> Optional[float]:
        valid = [float(v) for v in values if np.isfinite(v)]
        if not valid:
            return None
        return float(np.mean(valid))

    def _build_sparse_summary(store: dict) -> dict:
        absrel_median, absrel_p90 = store["absrel_store"].quantiles([0.5, 0.9])
        rmse_median, rmse_p90 = store["rmse_store"].quantiles([0.5, 0.9])
        silog_median, silog_p90 = store["silog_store"].quantiles([0.5, 0.9])
        return {
            **_distribution_summary(store),
            "standard": summarize_standard_depth_store(store["standard_store"]),
            "depth_metrics": {
                "absrel": {"median": absrel_median, "p90": absrel_p90},
                "rmse": {"median": rmse_median, "p90": rmse_p90},
                "silog": {
                    "mean": _safe_mean(store["silog_full_values"]),
                    "median": silog_median,
                    "p90": silog_p90,
                },
            },
        }

    def _build_per_file_sparse_value(metrics: dict) -> dict:
        absrel_arr = metrics["absrel_arr"]
        rmse_arr = metrics["rmse_arr"]
        return {
            **(
                {"distributions": metrics["distributions"]}
                if distribution_config else {}
            ),
            "standard": _per_file_standard(metrics["standard_metrics"]),
            "depth_metrics": {
                "valid_pixel_count": metrics["valid_pixel_count"],
                "absrel": float(np.mean(absrel_arr)) if len(absrel_arr) > 0 else None,
                "rmse": (
                    float(np.sqrt(np.mean(rmse_arr))) if len(rmse_arr) > 0 else None
                ),
                "silog": (
                    float(metrics["silog_full"])
                    if np.isfinite(metrics["silog_full"])
                    else None
                ),
            },
        }

    logged_stats = False
    normalized_predictions = False
    alignment_applied = False
    input_space_detected = "unknown"
    pred_native_dims: Optional[tuple[int, int]] = None
    total_input_points = 0
    total_projected_pixels = 0
    total_evaluated_pixels = 0
    projection_extrinsics_source: Optional[str] = None
    spatial_tracker = _SpatialTracker()
    cap_clipping = _CapClipping()
    branch_stats: dict = {}

    if alignment_mode == "none":
        print("Sparse depth alignment mode: none")
    elif alignment_mode == "auto_affine":
        print("Sparse depth alignment mode: auto_affine (normalized-depth detection)")
    else:
        print("Sparse depth alignment mode: affine (always apply scale-and-shift)")

    with tempfile.TemporaryDirectory(prefix="euler_eval_sparse_depth_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        raw_pred_dir = temp_dir / "raw_pred"
        aligned_pred_dir = temp_dir / "aligned_pred"
        raw_pred_dir.mkdir()
        aligned_pred_dir.mkdir()

        stores = {
            "raw": _init_sparse_store(temp_dir, "raw"),
            "aligned": _init_sparse_store(temp_dir, "aligned"),
        }
        per_file_metrics = {}

        benchmark_stores = None
        benchmark_boundaries = None
        if benchmark_depth_range is not None:
            bm_min, bm_max = benchmark_depth_range
            print(
                f"Sparse benchmark depth range: [{bm_min}, {bm_max}] meters "
                f"(square-root-scaled near/mid/far bins)"
            )
            benchmark_stores = {
                "native": {
                    bn: _init_sparse_store(temp_dir, f"bench_native_{bn}")
                    for bn in _BENCHMARK_BIN_NAMES
                },
                "metric": {
                    bn: _init_sparse_store(temp_dir, f"bench_metric_{bn}")
                    for bn in _BENCHMARK_BIN_NAMES
                },
            }

        try:
            print("Computing sparse pointcloud depth metrics...")
            depth_iter = _prefetched_iter(dataset, num_workers)
            sky_coverage = _SkyMaskCoverage()
            sky_iou_scores = _SkyIoU(sky_depth, spatial_alignment) if sky_iou else None
            pred_sky_masking = (
                _PredictedSkyMasking() if pred_sky_mask_enabled else None
            )
            head_grid = pred_head_source_grid(dataset)
            pred_sentinel = declared_invalid_sentinel(dataset, "pred")
            reported_mode = spatial_alignment
            for i, sample in tqdm(
                depth_iter,
                total=num_samples,
                desc="Processing sparse depth pairs",
            ):
                # A prediction's recorded source_grid beats the shape guess of 'auto'.
                alignment = sample_spatial_alignment(sample, spatial_alignment, head_grid)
                if i == 0:
                    reported_mode = spatial_alignment_mode(alignment)
                hierarchy, entry_id = _extract_hierarchy(sample)

                point_cloud = to_numpy_point_cloud(sample["gt"])
                depth_pred = mask_invalid_sentinel(
                    to_numpy_depth(sample["pred"]), pred_sentinel, fill=np.nan
                )
                intrinsics_K = _get_intrinsics_K(sample)
                camera_extrinsics, extrinsics_source = (
                    _get_pointcloud_to_camera_extrinsics(sample)
                )
                if intrinsics_K is None:
                    raise ValueError(
                        f"Sample {entry_id!r} is missing intrinsics for sparse depth projection."
                    )
                # The intrinsics describe the input image; a recorded
                # source_grid moves them onto the prediction grid the cloud is
                # projected onto (and the prediction is converted on).
                intrinsics_K = prediction_intrinsics(intrinsics_K, alignment)
                if camera_extrinsics is None:
                    raise ValueError(
                        f"Sample {entry_id!r} is missing usable camera_extrinsics "
                        "for sparse depth projection. Provide a direct "
                        "source-to-camera transform (for MUSES, lidar2rgb) or "
                        "separate lidar_extrinsics and camera_extrinsics sensor poses."
                    )
                if projection_extrinsics_source is None:
                    projection_extrinsics_source = extrinsics_source

                spatial_tracker.add("pointcloud_projection", depth_pred.shape[:2])
                if i == 0:
                    pred_native_dims = depth_pred.shape[:2]
                    finite_pred = depth_pred[np.isfinite(depth_pred)]
                    if input_space_hint in {"relative", "affine"} and finite_pred.size:
                        normalized_predictions = True
                        input_space_detected = input_space_hint
                        print(
                            f"  Detected native depth space: {input_space_hint} "
                            f"(declared; range [{float(finite_pred.min()):.3f}, {float(finite_pred.max()):.3f}])"
                        )
                    elif finite_pred.size and finite_pred.max() <= 1.0 + 1e-3 and finite_pred.min() >= -1.0 - 1e-3:
                        normalized_predictions = True
                        input_space_detected = "normalized"
                        print(
                            f"  Detected native depth space: normalized "
                            f"(range [{float(finite_pred.min()):.3f}, {float(finite_pred.max()):.3f}])"
                        )
                    elif finite_pred.size:
                        input_space_detected = "metric"
                        print(
                            f"  Detected native depth space: metric "
                            f"(range [{float(finite_pred.min()):.1f}, {float(finite_pred.max()):.1f}])"
                        )
                        if alignment_mode == "auto_affine":
                            print("  Scale-and-shift: skipping calibration")

                sparse_depth_gt, sparse_mask, projection_meta = (
                    project_point_cloud_to_depth_map(
                        point_cloud,
                        intrinsics_K,
                        camera_extrinsics,
                        depth_pred.shape[:2],
                    )
                )
                total_input_points += projection_meta["input_points"]
                total_projected_pixels += projection_meta["projected_pixels"]

                sky_valid = None
                if sky_mask_enabled:
                    sky_valid = _get_sky_mask(sample)
                    sky_coverage.add(sky_valid)
                    if sky_valid is not None and sky_valid.shape[:2] != depth_pred.shape[:2]:
                        sky_valid = align_to_prediction(
                            sky_valid, depth_pred, spatial_alignment=alignment
                        )

                depth_pred_raw = process_depth(
                    depth_pred, pred_is_radial, intrinsics_K
                )
                pred_sky_mask = (
                    _get_prediction_sky_mask(sample, depth_pred, alignment)
                    if sky_depth is not None
                    else None
                )
                sky_iou_values = None
                if sky_iou_scores is not None:
                    if i == 0:
                        sky_iou_scores.set_input_space(
                            normalized_predictions, input_space_detected
                        )
                    sky_iou_values = sky_iou_scores.add(
                        sample, depth_pred, depth_pred_raw, alignment
                    )
                gt_sky_valid = sky_valid
                sky_valid, masked_pred_sky = _mask_predicted_sky(
                    pred_sky_masking, sample, depth_pred, sky_valid, alignment
                )

                if alignment_mode == "none":
                    depth_pred_aligned = depth_pred_raw
                else:
                    do_alignment = alignment_mode == "affine" or normalized_predictions
                    if do_alignment:
                        fit_source = depth_pred if normalized_predictions else depth_pred_raw
                        fit_mask = (
                            sparse_mask
                            & (sparse_depth_gt > 0)
                            & np.isfinite(sparse_depth_gt)
                            & np.isfinite(fit_source)
                        )
                        if sky_valid is not None:
                            fit_mask &= sky_valid
                        if pred_sky_mask is not None:
                            fit_mask &= ~pred_sky_mask
                        depth_pred_aligned, s, t = compute_scale_and_shift(
                            fit_source,
                            sparse_depth_gt,
                            fit_mask,
                            max_gt_percentile=(
                                SKY_MASK_ALIGNMENT_MAX_GT_PERCENTILE
                                if sky_mask_enabled
                                else None
                            ),
                        )
                        alignment_applied = True
                        if verbose and not logged_stats:
                            print(f"  Fitted scale={s:.4f}, shift={t:.4f}")
                    else:
                        depth_pred_aligned = depth_pred_raw

                uncapped = (sparse_depth_gt, depth_pred_raw, depth_pred_aligned)
                sparse_depth_gt, depth_pred_raw, depth_pred_aligned = _apply_sky_depth(
                    sparse_depth_gt, depth_pred_raw, depth_pred_aligned,
                    sky_depth, pred_sky_mask,
                )
                if pred_sky_masking is not None:
                    pred_sky_masking.add(
                        masked_pred_sky,
                        _evaluable_gt(sparse_depth_gt, gt_sky_valid, sparse_mask),
                    )

                bm_bins = None
                if benchmark_stores is not None:
                    bm_bins = get_benchmark_depth_bins(
                        sparse_depth_gt, *benchmark_depth_range
                    )
                    if benchmark_boundaries is None:
                        benchmark_boundaries = bm_bins["boundaries"]
                distribution_mask = bm_bins["all"] if bm_bins is not None else None

                if verbose and not logged_stats:
                    _log_sample_stats(sparse_depth_gt, depth_pred_aligned, "SPARSE DEPTH")
                    logged_stats = True

                raw_pred_path = _write_npy_array(str(raw_pred_dir), i, depth_pred_raw)
                raw_valid_mask = _build_sparse_valid_mask(
                    sparse_depth_gt, depth_pred_raw, sparse_mask, sky_valid
                )
                raw_metrics = _compute_sparse_metrics(
                    sparse_depth_gt, depth_pred_raw, raw_valid_mask,
                    distribution_mask=distribution_mask,
                )
                _append_sparse_metrics(stores["raw"], raw_metrics, raw_pred_path)

                if depth_pred_aligned is depth_pred_raw:
                    aligned_metrics = raw_metrics
                    aligned_valid_mask = raw_valid_mask
                else:
                    aligned_valid_mask = _build_sparse_valid_mask(
                        sparse_depth_gt, depth_pred_aligned, sparse_mask, sky_valid
                    )
                    aligned_metrics = _compute_sparse_metrics(
                        sparse_depth_gt, depth_pred_aligned, aligned_valid_mask,
                        distribution_mask=distribution_mask,
                    )
                    aligned_pred_path = _write_npy_array(
                        str(aligned_pred_dir), i, depth_pred_aligned
                    )
                    _append_sparse_metrics(
                        stores["aligned"], aligned_metrics, aligned_pred_path
                    )

                canonical_valid_mask = (
                    aligned_valid_mask
                    if (alignment_applied or not normalized_predictions)
                    else raw_valid_mask
                )
                total_evaluated_pixels += int(canonical_valid_mask.sum())

                if sky_depth is not None:
                    gt_capped = _changed(uncapped[0], sparse_depth_gt)
                    cap_clipping.add(
                        "raw",
                        raw_valid_mask,
                        gt_capped | _changed(uncapped[1], depth_pred_raw),
                    )
                    if depth_pred_aligned is not depth_pred_raw:
                        cap_clipping.add(
                            "aligned",
                            aligned_valid_mask,
                            gt_capped | _changed(uncapped[2], depth_pred_aligned),
                        )
                item_stats = {
                    "raw": {
                        "standard.count": int(raw_metrics["standard_pool_stats"]["count"])
                    }
                }
                item_stats["aligned"] = (
                    item_stats["raw"]
                    if aligned_metrics is raw_metrics
                    else {
                        "standard.count": int(
                            aligned_metrics["standard_pool_stats"]["count"]
                        )
                    }
                )
                branch_stats[_item_id(hierarchy, entry_id)] = item_stats

                raw_value = _build_per_file_sparse_value(raw_metrics)
                metric_value = (
                    raw_value
                    if aligned_metrics is raw_metrics
                    else _build_per_file_sparse_value(aligned_metrics)
                )
                emit_native = alignment_applied or normalized_predictions
                emit_metric = alignment_applied or not normalized_predictions
                canonical_value = metric_value if emit_metric else raw_value
                file_metrics = {
                    "sparse_depth": canonical_value,
                }
                if emit_native:
                    file_metrics["sparse_depth_native"] = raw_value
                if emit_metric:
                    file_metrics["sparse_depth_metric"] = metric_value
                if sky_iou_values is not None:
                    file_metrics["sky_segmentation"] = sky_iou_values
                set_value(
                    per_file_metrics,
                    hierarchy,
                    entry_id,
                    {
                        "id": entry_id,
                        "metrics": file_metrics,
                    },
                )

                if benchmark_stores is not None:
                    for bn in _BENCHMARK_BIN_NAMES:
                        native_bin_mask = bm_bins[bn].copy()
                        native_bin_mask &= raw_valid_mask
                        item_stats["raw"][f"standard.{bn}.count"] = int(
                            np.count_nonzero(native_bin_mask)
                        )
                        if native_bin_mask.any():
                            bm_metrics = _compute_sparse_metrics(
                                sparse_depth_gt, depth_pred_raw, native_bin_mask
                            )
                            raw_value["standard"][bn] = _per_file_standard(
                                bm_metrics["standard_metrics"]
                            )
                            _append_sparse_metrics(
                                benchmark_stores["native"][bn],
                                bm_metrics,
                                raw_pred_path,
                            )

                        if aligned_metrics is not raw_metrics:
                            metric_bin_mask = bm_bins[bn].copy()
                            metric_bin_mask &= aligned_valid_mask
                            item_stats["aligned"][f"standard.{bn}.count"] = int(
                                np.count_nonzero(metric_bin_mask)
                            )
                            if metric_bin_mask.any():
                                bm_metrics = _compute_sparse_metrics(
                                    sparse_depth_gt,
                                    depth_pred_aligned,
                                    metric_bin_mask,
                                )
                                metric_value["standard"][bn] = _per_file_standard(
                                    bm_metrics["standard_metrics"]
                                )
                                _append_sparse_metrics(
                                    benchmark_stores["metric"][bn],
                                    bm_metrics,
                                    stores["aligned"]["pred_depth_paths"][-1],
                                )

                if sanity_checker is not None:
                    canonical_pred = (
                        depth_pred_aligned
                        if (alignment_applied or not normalized_predictions)
                        else depth_pred_raw
                    )
                    sanity_checker.validate_depth_input(
                        sparse_depth_gt, canonical_pred, entry_id
                    )
                    canonical_metrics = (
                        aligned_metrics
                        if (alignment_applied or not normalized_predictions)
                        else raw_metrics
                    )
                    am = canonical_metrics["absrel_meta"]
                    if am.get("median") is not None:
                        sanity_checker.validate_depth_absrel(
                            am["median"], am["p90"], entry_id
                        )
                    if len(canonical_metrics["rmse_arr"]) > 0:
                        rmse_val = float(np.sqrt(np.mean(canonical_metrics["rmse_arr"])))
                        gt_valid = sparse_depth_gt[
                            _build_sparse_valid_mask(
                                sparse_depth_gt, canonical_pred, sparse_mask, sky_valid
                            )
                        ]
                        if gt_valid.size > 0:
                            depth_range = float(gt_valid.max() - gt_valid.min())
                            sanity_checker.validate_depth_rmse(
                                rmse_val, depth_range, entry_id
                            )
                    sv = canonical_metrics["silog_full"]
                    if np.isfinite(sv):
                        sanity_checker.validate_depth_silog(sv, entry_id)

            sky_coverage.warn_if_empty("sparse depth")
            if sky_iou_scores is not None:
                sky_iou_scores.warn("sparse depth")
            if pred_sky_masking is not None:
                pred_sky_masking.warn_if_empty("sparse depth")

            print("Aggregating sparse depth results...")

            emit_native = alignment_applied or normalized_predictions
            emit_metric = alignment_applied or not normalized_predictions

            native_summary = (
                _build_sparse_summary(stores["raw"])
                if emit_native or (emit_metric and not alignment_applied)
                else None
            )
            metric_summary = None
            if emit_metric:
                if alignment_applied:
                    metric_summary = _build_sparse_summary(stores["aligned"])
                else:
                    metric_summary = copy.deepcopy(native_summary)
            sparse_summary = metric_summary if emit_metric else native_summary

            sparse_benchmark = None
            if benchmark_stores is not None:
                print("Aggregating sparse benchmark depth results...")
                sparse_benchmark = {"boundaries": benchmark_boundaries}
                if emit_native or (emit_metric and not alignment_applied):
                    native_benchmark = {
                        bn: _build_sparse_summary(benchmark_stores["native"][bn])
                        for bn in _BENCHMARK_BIN_NAMES
                    }
                else:
                    native_benchmark = None
                if emit_native:
                    sparse_benchmark["native"] = native_benchmark
                if emit_metric:
                    if alignment_applied:
                        sparse_benchmark["metric"] = {
                            bn: _build_sparse_summary(benchmark_stores["metric"][bn])
                            for bn in _BENCHMARK_BIN_NAMES
                        }
                    else:
                        sparse_benchmark["metric"] = copy.deepcopy(native_benchmark)

            emitted_spaces = []
            if emit_native:
                emitted_spaces.append("native")
            if emit_metric:
                emitted_spaces.append("metric")

            result = {
                "sparse_depth_native": native_summary if emit_native else None,
                "sparse_depth_metric": metric_summary if emit_metric else None,
                "sparse_depth": sparse_summary,
                "sparse_depth_benchmark": sparse_benchmark,
                "per_file_metrics": per_file_metrics,
                "dataset_info": {
                    "num_pairs": num_samples,
                    "gt_name": gt_name,
                    "pred_name": pred_name,
                    "gt_representation": "point_cloud",
                    "input_points": total_input_points,
                    "projected_pixels": total_projected_pixels,
                    "evaluated_pixels": total_evaluated_pixels,
                },
                "space_info": {
                    "input_space_detected": input_space_detected,
                    "metric_space_source": (
                        "scale_shift"
                        if alignment_applied
                        else ("native" if emit_metric else None)
                    ),
                    "calibration_mode": alignment_mode,
                    "calibration_applied": alignment_applied,
                    "emitted_spaces": emitted_spaces,
                    "canonical_space": "metric" if emit_metric else "native",
                },
                "spatial_info": {
                    "gt_dimensions": None,
                    "pred_dimensions": {
                        "height": pred_native_dims[0],
                        "width": pred_native_dims[1],
                    }
                    if pred_native_dims
                    else None,
                    "mode": reported_mode,
                    "method": "pointcloud_projection",
                    "extrinsics_source": projection_extrinsics_source,
                    "evaluated_dimensions": {
                        "height": pred_native_dims[0],
                        "width": pred_native_dims[1],
                    }
                    if pred_native_dims
                    else None,
                    "uniform": spatial_tracker.uniform,
                },
                "item_statistics": _space_statistics(
                    branch_stats, emitted_spaces, alignment_applied
                ),
                "depth_cap": {
                    "clipped_fraction": cap_clipping.fraction(
                        ["raw"]
                        + (["aligned"] if alignment_applied and emit_metric else [])
                    ),
                },
            }
            if sky_iou_scores is not None:
                result["sky_segmentation"] = sky_iou_scores.summary()
                result["sky_segmentation_info"] = sky_iou_scores.info()
            if pred_sky_masking is not None:
                result["pred_sky_masking"] = pred_sky_masking.info()
            if sky_mask_enabled:
                result["gt_sky_masking"] = sky_coverage.info()
            return _finalize_depth_distributions(
                result, distribution_config, "sparse_depth",
                benchmark_depth_range, sky_depth,
            )
        finally:
            for branch_store in stores.values():
                branch_store["absrel_store"].close()
                branch_store["rmse_store"].close()
                branch_store["silog_store"].close()
            if benchmark_stores is not None:
                for space_stores in benchmark_stores.values():
                    for bin_name in _BENCHMARK_BIN_NAMES:
                        branch_store = space_stores[bin_name]
                        branch_store["absrel_store"].close()
                        branch_store["rmse_store"].close()
                        branch_store["silog_store"].close()


# ---------------------------------------------------------------------------
# RGB evaluation
# ---------------------------------------------------------------------------


def evaluate_rgb_samples(
    dataset: MultiModalDataset,
    depth_meta: Optional[dict] = None,
    gt_name: str = "GT",
    pred_name: str = "Pred",
    device: str = "cuda",
    batch_size: int = 16,
    num_workers: int = 4,
    verbose: bool = False,
    sanity_checker: Optional[SanityChecker] = None,
    sky_mask_enabled: bool = False,
    fid_backend: str = "builtin",
    benchmark_depth_range: Optional[tuple[float, float]] = None,
    domains: Optional[tuple[str, ...]] = None,
    spatial_alignment: str = "auto",
) -> dict:
    """Evaluate all RGB metrics from a MultiModalDataset.

    The dataset must yield samples with a ``"pred"`` key and at least one
    reference: ``"gt"``, the clear image, and/or ``"input"``, the degraded
    input the prediction restores. Optionally ``"gt_depth"`` for depth-binned
    metrics, ``"segmentation"`` for sky masking, and ``"calibration"``.

    What is computed depends on the references. Full-reference metrics
    (PSNR, SSIM, LPIPS, FID, SCE, edge F1, tail errors, high-frequency energy,
    depth-binned and benchmark errors) need ``"gt"``; scoring a restoration
    against its degraded input with them would reward changing nothing.
    A domain's no-reference metrics are always computed and its
    input-referenced metrics need ``"input"``.

    Args:
        dataset: The MultiModalDataset to iterate.
        depth_meta: Depth metadata dict containing ``radial_depth`` for
                    depth-binned metrics. None to skip.
        gt_name: GT dataset display name.
        pred_name: Prediction dataset display name.
        device: Computation device.
        batch_size: Batch size for batched metrics.
        num_workers: Data loading workers.
        verbose: Enable verbose output.
        sanity_checker: Optional SanityChecker.
        sky_mask_enabled: If True, use segmentation for sky masking.
        fid_backend: RGB FID backend. One of ``"builtin"`` or ``"clean-fid"``.
        benchmark_depth_range: Optional ``(min_meters, max_meters)`` tuple.
            When set and depth is available, computes RGB photometric error
            for pixels within this range, subdivided into square-root-scaled bins.
        domains: Optional additive metric-domain names. The ``core`` metric set
            is always evaluated. For example, ``("dehazing",)`` adds the
            prediction-only NIQE, FADE, MUSIQ and CLIP-IQA metrics.
        spatial_alignment: How a GT/prediction resolution mismatch is
            reconciled: ``auto``, ``crop`` or ``resize``
            (:func:`~euler_eval.data.classify_spatial_alignment`). The
            input goes onto the prediction the same way
            (:func:`~euler_eval.data.align_with_input`).

    Returns:
        Dictionary containing aggregate and per-file metrics, and
        optionally ``rgb_benchmark``.
    """

    def _warn_metric_failure(metric_name: str, entry_id: str, exc: Exception) -> None:
        print(f"Warning: Failed to compute {metric_name} for {entry_id}: {exc}")

    def _safe_compute(metric_name: str, entry_id: str, func, *args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            _warn_metric_failure(metric_name, entry_id, exc)
            return None

    def _safe_mean(values: list, metric_name: str) -> Optional[float]:
        valid = [float(v) for v in values if v is not None and np.isfinite(v)]
        if not valid:
            print(f"Warning: No valid values for {metric_name}; setting to None.")
            return None
        return float(np.mean(valid))

    def _none_if_nan(value) -> Optional[float]:
        if value is None or not np.isfinite(value):
            return None
        return float(value)

    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("Dataset has no matched samples")

    valid_fid_backends = {"builtin", "clean-fid"}
    if fid_backend not in valid_fid_backends:
        raise ValueError(
            f"Invalid fid_backend '{fid_backend}'. "
            f"Expected one of {sorted(valid_fid_backends)}."
        )

    modality_paths = dataset.modality_paths()
    has_gt = "gt" in modality_paths
    has_input = "input" in modality_paths
    if not has_gt and not has_input:
        raise ValueError(
            "RGB evaluation needs a 'gt' (clear) or 'input' (degraded input) "
            "reference modality"
        )

    metric_sets = resolve_metric_sets(domains)
    domain_metric_sets = [
        metric_set for metric_set in metric_sets if metric_set.category is not None
    ]
    domain_metric_values = {}
    for metric_set in domain_metric_sets:
        names = [metric.name for metric in metric_set.rgb_no_reference]
        if has_input:
            names += [
                output.name
                for metric in metric_set.rgb_input_reference
                for output in metric.outputs
            ]
        elif metric_set.rgb_input_reference:
            skipped = ", ".join(
                output.display_name
                for metric in metric_set.rgb_input_reference
                for output in metric.outputs
            )
            print(
                f"Note: --domain {metric_set.name}: {skipped} need gt.input_rgb "
                "and are not computed."
            )
        domain_metric_values[metric_set.category] = {name: [] for name in names}

    has_depth = has_gt and "gt_depth" in modality_paths and depth_meta is not None

    print(f"Initializing RGB metrics (device: {device})...")
    lpips_metric = None
    fid_metric = None
    if has_gt:
        try:
            lpips_metric = RGBLPIPSMetric(device=device)
        except WeightsUnavailableError:
            raise  # an offline node: the fix is euler-eval.init, not a missing metric
        except Exception as exc:
            print(f"Warning: Failed to initialize LPIPS metric: {exc}")
        if fid_backend == "builtin":
            fid_metric = FIDKIDMetric(device=device)
    else:
        print(
            "  No gt.rgb: full-reference metrics (PSNR, SSIM, LPIPS, FID, ...) "
            "are not computed."
        )

    # Model-backed domain metrics load their networks once, on this device.
    # A domain the caller asked for must not silently lose metrics, so load
    # failures stop the evaluation.
    domain_scorers = {}
    for metric_set in domain_metric_sets:
        bound = [
            (metric, metric.name, metric.load is not None)
            for metric in metric_set.rgb_no_reference
        ]
        if has_input:
            bound += [
                (metric, metric.name, False)
                for metric in metric_set.rgb_input_reference
            ]
        for metric, name, loads_model in bound:
            label = f"{metric_set.name}.{name}"
            if loads_model:
                print(f"Loading {metric.display_name} ({label}) on {device}...")
            try:
                scorer = metric.bind(device)
            except ImportError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load {label}: {exc}. Offline machines need "
                    "the model weights cached first; see `euler-eval.init`."
                ) from exc
            domain_scorers[(metric_set.category, name)] = scorer
    scores_input = has_input and any(
        metric_set.rgb_input_reference for metric_set in domain_metric_sets
    )

    psnr_values = []
    ssim_values = []
    lpips_values = []
    sce_values = []
    edge_f1_results = []
    high_freq_results = []
    depth_binned_results = []
    benchmark_rgb_results = []
    benchmark_rgb_boundaries = None

    logged_stats = False
    logged_alignment = False
    logged_input_alignment = False
    gt_native_dims: Optional[tuple[int, int]] = None
    pred_native_dims: Optional[tuple[int, int]] = None
    input_native_dims: Optional[tuple[int, int]] = None
    spatial_method = "none"
    input_alignment: Optional[str] = None
    spatial_tracker = _SpatialTracker()
    gt_resample: list = [1, 1]

    with tempfile.TemporaryDirectory(prefix="euler_eval_rgb_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        tail_error_store = _StreamingValueStore(str(temp_dir / "tail_errors.bin"))
        fid_gt_dir = temp_dir / "fid_gt"
        fid_pred_dir = temp_dir / "fid_pred"
        fid_gt_dir.mkdir()
        fid_pred_dir.mkdir()
        fid_gt_inputs: list[str] = []
        fid_pred_inputs: list[str] = []
        per_file_metrics = {}

        rgb_lpips_batcher = (
            _LPIPSBatcher(lpips_metric, batch_size=batch_size)
            if lpips_metric is not None
            else None
        )
        rgb_image_batcher = (
            GPUImageMetricsBatcher(
                device=device, batch_size=batch_size, modality="rgb"
            )
            if has_gt and GPUImageMetricsBatcher.is_available(device)
            else None
        )

        try:
            print("Computing per-image RGB metrics...")
            rgb_iter = _prefetched_iter(dataset, num_workers)
            sky_coverage = _SkyMaskCoverage()
            head_grid = pred_head_source_grid(dataset)
            reported_mode = spatial_alignment
            for i, sample in tqdm(
                rgb_iter,
                total=num_samples,
                desc="Processing RGB pairs",
            ):
                # A prediction's recorded source_grid beats the shape guess of 'auto'.
                alignment = sample_spatial_alignment(sample, spatial_alignment, head_grid)
                if i == 0:
                    reported_mode = spatial_alignment_mode(alignment)
                hierarchy, entry_id = _extract_hierarchy(sample)

                img_pred = to_numpy_rgb(sample["pred"])
                img_gt = to_numpy_rgb(sample["gt"]) if has_gt else None
                img_input = to_numpy_rgb(sample["input"]) if has_input else None

                if has_gt:
                    sample_method = classify_spatial_alignment(
                        *img_gt.shape[:2], *img_pred.shape[:2], mode=alignment
                    )
                    spatial_tracker.add(
                        sample_method,
                        img_gt.shape[:2],
                        img_pred.shape[:2],
                        _crop_origin(sample_method, alignment, img_pred.shape[:2])
                        or (0, 0),
                    )
                else:
                    spatial_tracker.add("none", img_pred.shape[:2])
                if i == 0:
                    pred_native_dims = img_pred.shape[:2]
                    if has_gt:
                        gt_native_dims = img_gt.shape[:2]
                        spatial_method = sample_method
                        gt_resample = _gt_resample(
                            spatial_method, alignment, gt_native_dims, pred_native_dims
                        )
                    if has_input:
                        input_native_dims = img_input.shape[:2]
                        input_alignment = classify_input_alignment(
                            pred_native_dims,
                            input_native_dims,
                            spatial_alignment=alignment,
                        )

                # Domain metrics score the prediction itself, or against its
                # degraded input. They intentionally use the unmasked
                # prediction: filling a masked region would add artificial
                # edges and flat areas that change the image statistics and
                # perceived quality these metrics measure. Input-referenced
                # metrics compare pixels, so the prediction first goes onto
                # its input the way it goes onto the GT: a crop is compared
                # with the input pixels it covers, and a resize upscales the
                # smaller of the two onto the other's grid.
                input_pair = None
                if scores_input:
                    aligned = _safe_compute(
                        "input_alignment",
                        entry_id,
                        align_with_input,
                        img_pred,
                        img_input,
                        spatial_alignment=alignment,
                    )
                    if aligned is not None:
                        aligned_pred, aligned_input, method = aligned
                        input_pair = (aligned_pred, aligned_input)
                        if method != "none" and not logged_input_alignment:
                            print(
                                f"  Aligning input {img_input.shape[:2]} and pred "
                                f"{img_pred.shape[:2]}: {method}"
                            )
                            logged_input_alignment = True
                domain_metrics = {}
                for metric_set in domain_metric_sets:
                    category = metric_set.category
                    category_metrics = {}
                    for metric in metric_set.rgb_no_reference:
                        value = _none_if_nan(
                            _safe_compute(
                                f"{metric_set.name}.{metric.name}",
                                entry_id,
                                domain_scorers[(category, metric.name)],
                                img_pred,
                            )
                        )
                        domain_metric_values[category][metric.name].append(value)
                        category_metrics[metric.name] = value
                    input_metrics = metric_set.rgb_input_reference if has_input else ()
                    for metric in input_metrics:
                        scores = None
                        if input_pair is not None:
                            scores = _safe_compute(
                                f"{metric_set.name}.{metric.name}",
                                entry_id,
                                domain_scorers[(category, metric.name)],
                                *input_pair,
                            )
                        for output in metric.outputs:
                            value = (
                                _none_if_nan(scores.get(output.name))
                                if scores
                                else None
                            )
                            domain_metric_values[category][output.name].append(value)
                            category_metrics[output.name] = value
                    domain_metrics[category] = category_metrics

                if not has_gt:
                    if not logged_stats:
                        _log_sample_stats(img_input, img_pred, "RGB", "Input")
                        logged_stats = True
                    if sanity_checker is not None:
                        sanity_checker.validate_rgb_input(img_input, img_pred, entry_id)
                    set_value(
                        per_file_metrics,
                        hierarchy,
                        entry_id,
                        {"id": entry_id, "metrics": {"rgb": domain_metrics}},
                    )
                    continue

                if img_gt.shape[:2] != img_pred.shape[:2]:
                    if not logged_alignment:
                        print(
                            f"  Aligning GT {img_gt.shape[:2]} -> pred {img_pred.shape[:2]}"
                        )
                        logged_alignment = True
                    img_gt = align_to_prediction(
                        img_gt, img_pred, spatial_alignment=alignment
                    )

                if not logged_stats:
                    _log_sample_stats(img_gt, img_pred, "RGB")
                    logged_stats = True

                sky_valid = None
                if sky_mask_enabled:
                    sky_valid = _get_sky_mask(sample)
                    sky_coverage.add(sky_valid)
                    if sky_valid is not None and sky_valid.shape[:2] != img_pred.shape[:2]:
                        sky_valid = align_to_prediction(
                            sky_valid, img_pred, spatial_alignment=alignment
                        )

                if sanity_checker is not None:
                    sanity_checker.validate_rgb_input(img_gt, img_pred, entry_id)

                gt_masked = img_gt
                pred_masked = img_pred
                if sky_valid is not None:
                    mask_3c = np.stack([sky_valid] * 3, axis=-1)
                    gt_masked = img_gt * mask_3c
                    pred_masked = img_pred * mask_3c

                if fid_backend == "builtin":
                    fid_gt_inputs.append(_write_npy_array(str(fid_gt_dir), i, gt_masked))
                    fid_pred_inputs.append(
                        _write_npy_array(str(fid_pred_dir), i, pred_masked)
                    )
                else:
                    _write_png_image(str(fid_gt_dir), i, gt_masked)
                    _write_png_image(str(fid_pred_dir), i, pred_masked)

                if rgb_image_batcher is not None:
                    # Values patched later via enqueue callback (batched on GPU).
                    psnr_val = float("nan")
                    ssim_val = float("nan")
                else:
                    psnr_val = _safe_compute(
                        "psnr", entry_id, compute_rgb_psnr, pred_masked, gt_masked
                    )
                    ssim_val = _safe_compute(
                        "ssim", entry_id, compute_rgb_ssim, pred_masked, gt_masked
                    )
                sce_val = _safe_compute(
                    "sce", entry_id, compute_sce, pred_masked, gt_masked
                )
                # LPIPS is computed later in batches via _LPIPSBatcher for GPU
                # efficiency. The placeholder is patched in the enqueue callback.
                lpips_val = float("nan") if lpips_metric is not None else None

                edge_f1 = _safe_compute(
                    "edge_f1", entry_id, compute_rgb_edge_f1, pred_masked, gt_masked
                )
                tail_arr = _safe_compute(
                    "tail_errors",
                    entry_id,
                    lambda pred, gt: np.abs(pred - gt).mean(axis=-1),
                    pred_masked,
                    gt_masked,
                )
                if tail_arr is not None:
                    tail_error_store.append(tail_arr)
                high_freq = _safe_compute(
                    "high_frequency",
                    entry_id,
                    compute_high_freq_energy_comparison,
                    pred_masked,
                    gt_masked,
                )

                depth_binned_entry = None
                bm_entry = None
                if has_depth:
                    try:
                        gt_depth_raw = mask_invalid_sentinel(
                            to_numpy_depth(sample["gt_depth"]),
                            depth_meta.get("invalid_sentinel"),
                            fill=0.0,
                        )
                        intrinsics_K = _get_intrinsics_K(sample)
                        gt_depth = process_depth(
                            gt_depth_raw,
                            depth_meta["radial_depth"],
                            intrinsics_K,
                        )
                        if gt_depth.shape[:2] != img_pred.shape[:2]:
                            gt_depth = align_to_prediction(
                                gt_depth,
                                img_pred,
                                spatial_alignment=alignment,
                                sparse=bool(depth_meta.get("sparse", False)),
                            )
                        depth_binned_entry = compute_depth_binned_photometric_error(
                            pred_masked, gt_masked, gt_depth
                        )
                        depth_binned_results.append(depth_binned_entry)

                        # Benchmark depth-binned RGB metrics
                        if benchmark_depth_range is not None:
                            bm_bins = get_benchmark_depth_bins(
                                gt_depth,
                                benchmark_depth_range[0],
                                benchmark_depth_range[1],
                            )
                            if benchmark_rgb_boundaries is None:
                                benchmark_rgb_boundaries = bm_bins["boundaries"]
                            abs_error = np.abs(
                                pred_masked.astype(np.float64)
                                - gt_masked.astype(np.float64)
                            ).mean(axis=-1)
                            sq_error = (
                                (
                                    pred_masked.astype(np.float64)
                                    - gt_masked.astype(np.float64)
                                )
                                ** 2
                            ).mean(axis=-1)
                            # An empty bin has no value: it is left out of
                            # the per-file entry and of the bin's mean.
                            bm_entry = {"mae": {}, "mse": {}}
                            for bn in _BENCHMARK_BIN_NAMES:
                                bm_mask = bm_bins[bn]
                                if sky_valid is not None:
                                    bm_mask = bm_mask & sky_valid
                                if bm_mask.any():
                                    bm_entry["mae"][bn] = float(
                                        np.mean(abs_error[bm_mask])
                                    )
                                    bm_entry["mse"][bn] = float(
                                        np.mean(sq_error[bm_mask])
                                    )
                            benchmark_rgb_results.append(bm_entry)
                    except Exception as exc:
                        _warn_metric_failure("depth_binned_photometric", entry_id, exc)

                psnr_values.append(psnr_val)
                ssim_values.append(ssim_val)
                sce_values.append(sce_val)
                lpips_values.append(lpips_val)
                edge_f1_results.append(edge_f1)
                high_freq_results.append(high_freq)

                tail_p95 = (
                    float(np.percentile(tail_arr, 95))
                    if tail_arr is not None and len(tail_arr) > 0
                    else None
                )
                tail_p99 = (
                    float(np.percentile(tail_arr, 99))
                    if tail_arr is not None and len(tail_arr) > 0
                    else None
                )

                rgb_metrics = {
                    "image_quality": {
                        "psnr": _none_if_nan(psnr_val),
                        "ssim": _none_if_nan(ssim_val),
                        "sce": _none_if_nan(sce_val),
                        "lpips": _none_if_nan(lpips_val),
                    },
                    "edge_f1": {
                        "precision": _none_if_nan(edge_f1["precision"]) if edge_f1 else None,
                        "recall": _none_if_nan(edge_f1["recall"]) if edge_f1 else None,
                        "f1": _none_if_nan(edge_f1["f1"]) if edge_f1 else None,
                    },
                    "tail_errors": {
                        "p95": tail_p95,
                        "p99": tail_p99,
                    },
                    "high_frequency": {
                        "pred_hf_ratio": _none_if_nan(high_freq["pred_hf_ratio"])
                        if high_freq
                        else None,
                        "gt_hf_ratio": _none_if_nan(high_freq["gt_hf_ratio"])
                        if high_freq
                        else None,
                        "relative_diff": _none_if_nan(high_freq["relative_diff"])
                        if high_freq
                        else None,
                    },
                }
                rgb_metrics.update(domain_metrics)
                if depth_binned_entry is not None:
                    rgb_metrics["depth_binned_photometric"] = depth_binned_entry
                if bm_entry is not None:
                    # Per-file benchmark bins: rgb.eval.{bin}.{mae,mse}.
                    for bn in _BENCHMARK_BIN_NAMES:
                        if bn in bm_entry["mae"]:
                            rgb_metrics[bn] = {
                                "mae": bm_entry["mae"][bn],
                                "mse": bm_entry["mse"][bn],
                            }

                set_value(
                    per_file_metrics,
                    hierarchy,
                    entry_id,
                    {"id": entry_id, "metrics": {"rgb": rgb_metrics}},
                )

                # -- Enqueue batched LPIPS; callback patches the placeholder --
                if rgb_lpips_batcher is not None:
                    lpips_slot = len(lpips_values) - 1

                    def _rgb_lpips_cb(
                        v,
                        _slot=lpips_slot,
                        _per_file=rgb_metrics,
                        _entry_id=entry_id,
                    ):
                        val = float(v) if np.isfinite(v) else float("nan")
                        lpips_values[_slot] = val
                        _per_file["image_quality"]["lpips"] = (
                            val if np.isfinite(val) else None
                        )
                        if sanity_checker is not None and np.isfinite(val):
                            sanity_checker.validate_rgb_lpips(val, _entry_id)

                    rgb_lpips_batcher.enqueue(pred_masked, gt_masked, _rgb_lpips_cb)

                # -- Enqueue batched PSNR/SSIM on GPU; callback patches placeholders --
                if rgb_image_batcher is not None:
                    rgb_pssim_slot = len(psnr_values) - 1

                    def _rgb_pssim_cb(
                        p,
                        s,
                        _slot=rgb_pssim_slot,
                        _per_file=rgb_metrics,
                        _entry_id=entry_id,
                    ):
                        pv = float(p) if np.isfinite(p) else float("nan")
                        sv = float(s) if np.isfinite(s) else float("nan")
                        psnr_values[_slot] = pv
                        ssim_values[_slot] = sv
                        iq = _per_file["image_quality"]
                        iq["psnr"] = pv if np.isfinite(pv) else None
                        iq["ssim"] = sv if np.isfinite(sv) else None
                        if sanity_checker is not None:
                            if np.isfinite(pv):
                                sanity_checker.validate_rgb_psnr(pv, _entry_id)
                            if np.isfinite(sv):
                                sanity_checker.validate_rgb_ssim(sv, _entry_id)

                    rgb_image_batcher.enqueue(
                        pred_masked, gt_masked, _rgb_pssim_cb
                    )

                if sanity_checker is not None:
                    if rgb_image_batcher is None:
                        if psnr_val is not None and np.isfinite(psnr_val):
                            sanity_checker.validate_rgb_psnr(psnr_val, entry_id)
                        if ssim_val is not None and np.isfinite(ssim_val):
                            sanity_checker.validate_rgb_ssim(ssim_val, entry_id)
                    if tail_p99 is not None and np.isfinite(tail_p99):
                        sanity_checker.validate_tail_errors(tail_p99, entry_id)
                    if high_freq is not None and np.isfinite(
                        high_freq.get("relative_diff", float("nan"))
                    ):
                        sanity_checker.validate_high_freq_energy(
                            high_freq["relative_diff"], entry_id
                        )
                    if depth_binned_entry is not None:
                        sanity_checker.validate_depth_binned(depth_binned_entry, entry_id)

            rgb_results = {}
            if has_gt:
                sky_coverage.warn_if_empty("RGB")

                if rgb_lpips_batcher is not None:
                    print("Computing batched RGB LPIPS (tail flush)...")
                    rgb_lpips_batcher.finalize()

                if rgb_image_batcher is not None:
                    print("Computing batched RGB PSNR/SSIM (tail flush)...")
                    rgb_image_batcher.finalize()

                print(f"Computing RGB FID using backend: {fid_backend}...")
                if fid_backend == "builtin":
                    rgb_fid = fid_metric.compute_rgb_fid(
                        fid_gt_inputs, fid_pred_inputs, batch_size, num_workers
                    )
                else:
                    rgb_fid = compute_clean_fid(
                        str(fid_gt_dir),
                        str(fid_pred_dir),
                        mode="clean",
                        batch_size=batch_size,
                        num_workers=num_workers,
                        device=device,
                        verbose=verbose,
                    )

                print("Aggregating RGB results...")

                edge_f1_valid = [r for r in edge_f1_results if r is not None]
                edge_f1_agg = (
                    aggregate_rgb_edge_f1(edge_f1_valid)
                    if edge_f1_valid
                    else {"precision": None, "recall": None, "f1": None}
                )

                tail_p95, tail_p99 = tail_error_store.quantiles([0.95, 0.99])

                high_freq_valid = [r for r in high_freq_results if r is not None]
                high_freq_agg = (
                    aggregate_high_freq_metrics(high_freq_valid)
                    if high_freq_valid
                    else {
                        "pred_hf_ratio_mean": None,
                        "gt_hf_ratio_mean": None,
                        "relative_diff_mean": None,
                    }
                )

                rgb_results = {
                    "image_quality": {
                        "psnr": _safe_mean(psnr_values, "psnr"),
                        "ssim": _safe_mean(ssim_values, "ssim"),
                        "sce": _safe_mean(sce_values, "sce"),
                        "lpips": _safe_mean(lpips_values, "lpips"),
                        "fid": _none_if_nan(rgb_fid),
                    },
                    "edge_f1": {
                        "precision": _none_if_nan(edge_f1_agg["precision"]),
                        "recall": _none_if_nan(edge_f1_agg["recall"]),
                        "f1": _none_if_nan(edge_f1_agg["f1"]),
                    },
                    "tail_errors": {
                        "p95": _none_if_nan(tail_p95),
                        "p99": _none_if_nan(tail_p99),
                    },
                    "high_frequency": {
                        "pred_hf_ratio": _none_if_nan(high_freq_agg["pred_hf_ratio_mean"]),
                        "gt_hf_ratio": _none_if_nan(high_freq_agg["gt_hf_ratio_mean"]),
                        "relative_diff": _none_if_nan(high_freq_agg["relative_diff_mean"]),
                    },
                }

            for metric_set in domain_metric_sets:
                rgb_results[metric_set.category] = {
                    name: _safe_mean(values, f"{metric_set.name}.{name}")
                    for name, values in domain_metric_values[
                        metric_set.category
                    ].items()
                }

            if depth_binned_results:
                rgb_results["depth_binned_photometric"] = aggregate_depth_binned_errors(
                    depth_binned_results
                )
            elif has_depth:
                print("Warning: No valid depth_binned_photometric results.")

            # -- Benchmark RGB aggregation --
            rgb_benchmark = None
            if benchmark_rgb_results:
                print("Aggregating benchmark RGB results...")
                bm_agg = {"mae": {}, "mse": {}}
                for bn in _BENCHMARK_BIN_NAMES:
                    for metric in ("mae", "mse"):
                        vals = [
                            r[metric][bn]
                            for r in benchmark_rgb_results
                            if bn in r[metric] and np.isfinite(r[metric][bn])
                        ]
                        bm_agg[metric][bn] = (
                            float(np.mean(vals)) if vals else float("nan")
                        )
                rgb_benchmark = {
                    "boundaries": benchmark_rgb_boundaries,
                    **bm_agg,
                }

            return {
                "rgb": rgb_results,
                "rgb_benchmark": rgb_benchmark,
                "gt_sky_masking": sky_coverage.info() if sky_mask_enabled else None,
                "per_file_metrics": per_file_metrics,
                "dataset_info": {
                    "num_pairs": num_samples,
                    "gt_name": gt_name,
                    "pred_name": pred_name,
                },
                "spatial_info": {
                    "gt_dimensions": {"height": gt_native_dims[0], "width": gt_native_dims[1]}
                    if gt_native_dims
                    else None,
                    "pred_dimensions": {"height": pred_native_dims[0], "width": pred_native_dims[1]}
                    if pred_native_dims
                    else None,
                    "mode": reported_mode,
                    "method": spatial_method,
                    "evaluated_dimensions": {
                        "height": pred_native_dims[0],
                        "width": pred_native_dims[1],
                    }
                    if pred_native_dims
                    else None,
                    "input_dimensions": {
                        "height": input_native_dims[0],
                        "width": input_native_dims[1],
                    }
                    if input_native_dims
                    else None,
                    "input_alignment": input_alignment,
                    "gt_resample": gt_resample,
                    "uniform": spatial_tracker.uniform,
                },
            }
        finally:
            tail_error_store.close()


# ---------------------------------------------------------------------------
# Rays (spherical direction map) evaluation
# ---------------------------------------------------------------------------


def evaluate_rays_samples(
    dataset: MultiModalDataset,
    fov_domain: Optional[str] = None,
    gt_name: str = "GT",
    pred_name: str = "Pred",
    num_workers: int = 4,
    verbose: bool = False,
    sanity_checker: Optional[SanityChecker] = None,
    spatial_alignment: str = "auto",
) -> dict:
    """Evaluate spherical direction map (rays) metrics.

    The dataset must yield samples with ``"gt"`` and ``"pred"`` keys
    containing direction map data ``(H, W, 3)`` or ``(3, H, W)``.
    Optionally ``"calibration"`` for automatic FoV domain classification.

    The primary metric is **ρ_A**: the AUC of the angular accuracy curve
    evaluated up to a FoV-dependent threshold (15°/20°/30°).

    Args:
        dataset: The MultiModalDataset to iterate.
        fov_domain: Explicit FoV domain (``"sfov"``, ``"lfov"``, or
            ``"pano"``).  When *None*, the domain is auto-detected from
            calibration intrinsics on the first sample, falling back to
            ``"lfov"`` if no intrinsics are available.
        gt_name: GT dataset display name.
        pred_name: Prediction dataset display name.
        num_workers: Data loading workers for the prefetched per-pair
            iteration. Set to 0 to disable worker-based prefetching.
        verbose: Enable verbose output.
        sanity_checker: Optional SanityChecker.
        spatial_alignment: How a GT/prediction resolution mismatch is
            reconciled: ``auto``, ``crop`` or ``resize``
            (:func:`~euler_eval.data.classify_spatial_alignment`).

    Returns:
        Dictionary containing ``rays`` aggregate metrics, ``per_file_metrics``,
        and ``dataset_info``.
    """
    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("Dataset has no matched samples")

    rho_a_values: list[float] = []

    # Streaming aggregate stats to avoid storing all per-pixel arrays in
    # memory (which causes OOM on large datasets).
    _agg_total = 0
    _agg_sum = 0.0
    _agg_below_5 = 0
    _agg_below_10 = 0
    _agg_below_15 = 0
    _agg_below_20 = 0
    _agg_below_30 = 0
    # Histogram for approximate median (0.01° bins over [0, 180°])
    _HIST_BINS = 18000
    _HIST_MAX = 180.0
    _agg_hist = np.zeros(_HIST_BINS, dtype=np.int64)

    logged_stats = False
    logged_alignment = False
    gt_native_dims: Optional[tuple[int, int]] = None
    pred_native_dims: Optional[tuple[int, int]] = None
    spatial_method = "none"
    spatial_tracker = _SpatialTracker()
    gt_resample: list = [1, 1]
    resolved_domain: Optional[str] = fov_domain
    threshold_deg: Optional[float] = None

    if resolved_domain is not None:
        threshold_deg = get_threshold_for_domain(resolved_domain)
        print(f"FoV domain: {resolved_domain} (threshold: {threshold_deg}°)")

    per_file_metrics = {}

    print("Computing per-image rays metrics...")
    rays_iter = _prefetched_iter(dataset, num_workers)
    head_grid = pred_head_source_grid(dataset)
    reported_mode = spatial_alignment
    for i, sample in tqdm(
        rays_iter,
        total=num_samples,
        desc="Processing rays pairs",
    ):
        # A prediction's recorded source_grid beats the shape guess of 'auto'.
        alignment = sample_spatial_alignment(sample, spatial_alignment, head_grid)
        if i == 0:
            reported_mode = spatial_alignment_mode(alignment)
        hierarchy, entry_id = _extract_hierarchy(sample)

        dirs_gt = to_numpy_directions(sample["gt"])
        dirs_pred = to_numpy_directions(sample["pred"])

        sample_method = classify_spatial_alignment(
            *dirs_gt.shape[:2], *dirs_pred.shape[:2], mode=alignment
        )
        spatial_tracker.add(
            sample_method,
            dirs_gt.shape[:2],
            dirs_pred.shape[:2],
            _crop_origin(sample_method, alignment, dirs_pred.shape[:2]) or (0, 0),
        )
        # Capture native dimensions from the first sample.
        if i == 0:
            gt_native_dims = dirs_gt.shape[:2]
            pred_native_dims = dirs_pred.shape[:2]
            spatial_method = sample_method
            gt_resample = _gt_resample(
                spatial_method, alignment, gt_native_dims, pred_native_dims
            )

        # Align GT to prediction dimensions if needed
        if dirs_gt.shape[:2] != dirs_pred.shape[:2]:
            if not logged_alignment:
                print(
                    f"  Aligning GT {dirs_gt.shape[:2]} -> "
                    f"pred {dirs_pred.shape[:2]}"
                )
                logged_alignment = True
            dirs_gt = align_to_prediction(
                dirs_gt, dirs_pred, spatial_alignment=alignment
            )

        # Auto-detect FoV domain from intrinsics on first sample
        if resolved_domain is None and i == 0:
            intrinsics_K = _get_intrinsics_K(sample)
            if intrinsics_K is not None:
                # The intrinsics describe the GT image as loaded.
                h, w = gt_native_dims
                resolved_domain = classify_fov_domain(intrinsics_K, h, w)
                print(
                    f"  FoV domain auto-detected: {resolved_domain} "
                    f"(from intrinsics)"
                )
            else:
                resolved_domain = "lfov"
                print(
                    "  FoV domain: defaulting to lfov "
                    "(no intrinsics available)"
                )
            threshold_deg = get_threshold_for_domain(resolved_domain)
            print(f"  Angular threshold: {threshold_deg}°")

        if verbose and not logged_stats:
            _log_sample_stats(
                np.linalg.norm(dirs_gt, axis=-1),
                np.linalg.norm(dirs_pred, axis=-1),
                "RAYS (norm)",
            )
            logged_stats = True

        # Compute angular errors
        angles, meta = compute_angular_errors(
            dirs_pred, dirs_gt, return_metadata=True
        )

        # Compute per-image metrics immediately (no need to store full array)
        per_image_mean = float(np.mean(angles)) if len(angles) > 0 else None
        per_image_median = (
            float(np.median(angles)) if len(angles) > 0 else None
        )

        # Update streaming aggregate stats
        if len(angles) > 0:
            n = len(angles)
            _agg_total += n
            _agg_sum += float(np.sum(angles))
            _agg_below_5 += int(np.sum(angles < 5.0))
            _agg_below_10 += int(np.sum(angles < 10.0))
            _agg_below_15 += int(np.sum(angles < 15.0))
            _agg_below_20 += int(np.sum(angles < 20.0))
            _agg_below_30 += int(np.sum(angles < 30.0))
            bin_idx = np.clip(
                (angles / _HIST_MAX * _HIST_BINS).astype(np.int64),
                0,
                _HIST_BINS - 1,
            )
            np.add.at(_agg_hist, bin_idx, 1)

        # Compute ρ_A
        rho_a = compute_rho_a(angles, threshold_deg)
        rho_a_values.append(rho_a)

        # Sanity check
        if sanity_checker is not None:
            sanity_checker.validate_rays_input(dirs_gt, dirs_pred, entry_id)
            if meta["mean_angular_error"] is not None:
                sanity_checker.validate_rays_rho_a(
                    rho_a, meta["mean_angular_error"], entry_id
                )

        # Build per-file entry inline
        rays_metrics = {
            "rho_a": float(rho_a) if np.isfinite(rho_a) else None,
            "angular_error": {
                "mean": per_image_mean,
                "median": per_image_median,
            },
        }

        set_value(
            per_file_metrics,
            hierarchy,
            entry_id,
            {"id": entry_id, "metrics": {"rays": rays_metrics}},
        )

    # Aggregate
    print("Aggregating rays results...")
    rho_a_agg = aggregate_rho_a(rho_a_values)

    if _agg_total > 0:
        # Approximate median from histogram
        cumsum = np.cumsum(_agg_hist)
        median_bin = int(np.searchsorted(cumsum, _agg_total / 2.0))
        approx_median = (median_bin + 0.5) * _HIST_MAX / _HIST_BINS

        angular_agg = {
            "mean_angle": _agg_sum / _agg_total,
            "median_angle": approx_median,
            "percent_below_5": _agg_below_5 / _agg_total * 100,
            "percent_below_10": _agg_below_10 / _agg_total * 100,
            "percent_below_15": _agg_below_15 / _agg_total * 100,
            "percent_below_20": _agg_below_20 / _agg_total * 100,
            "percent_below_30": _agg_below_30 / _agg_total * 100,
        }
    else:
        angular_agg = aggregate_angular_errors([])

    rays_results = {
        "rho_a": rho_a_agg,
        "angular_error": angular_agg,
    }

    return {
        "rays": rays_results,
        "per_file_metrics": per_file_metrics,
        "dataset_info": {
            "num_pairs": num_samples,
            "gt_name": gt_name,
            "pred_name": pred_name,
            "fov_domain": resolved_domain,
            "threshold_deg": threshold_deg,
        },
        "spatial_info": {
            "gt_dimensions": {"height": gt_native_dims[0], "width": gt_native_dims[1]}
            if gt_native_dims
            else None,
            "pred_dimensions": {"height": pred_native_dims[0], "width": pred_native_dims[1]}
            if pred_native_dims
            else None,
            "mode": reported_mode,
            "method": spatial_method,
            "evaluated_dimensions": {"height": pred_native_dims[0], "width": pred_native_dims[1]}
            if pred_native_dims
            else None,
            "gt_resample": gt_resample,
            "uniform": spatial_tracker.uniform,
        },
    }


# ---------------------------------------------------------------------------
# Points-3D (per-pixel 3D point map) evaluation
# ---------------------------------------------------------------------------


def _points_3d_max_gt_depth(
    dataset: MultiModalDataset,
    *,
    gt_is_depth: bool,
    gt_depth_is_radial: bool,
) -> float:
    """Scan the GT once for the dataset maximum radial 3D depth."""
    gt_sentinel = declared_invalid_sentinel(dataset, "gt") if gt_is_depth else None
    max_depth = 0.0
    for index in range(len(dataset)):
        sample = dataset[index]
        if gt_is_depth:
            intrinsics = _get_intrinsics_K(sample)
            if intrinsics is None:
                _, entry_id = _extract_hierarchy(sample)
                raise ValueError(
                    f"Sample {entry_id!r}: points_3d GT synthesis from depth "
                    "requires intrinsics (gt.intrinsics or gt.calibration)."
                )
            gt_points = unproject_depth_to_points(
                mask_invalid_sentinel(to_numpy_depth(sample["gt"]), gt_sentinel, fill=0.0),
                intrinsics,
                depth_is_radial=gt_depth_is_radial,
            )
        else:
            gt_points = to_numpy_points_3d(sample["gt"])
        finite = np.isfinite(gt_points).all(axis=-1)
        if np.any(finite):
            depths = np.linalg.norm(gt_points[finite], axis=-1)
            positive = depths[depths > 0]
            if positive.size:
                max_depth = max(max_depth, float(np.max(positive)))
    return max_depth


def evaluate_points_3d_samples(
    dataset: MultiModalDataset,
    fov_domain: Optional[str] = None,
    gt_name: str = "GT",
    pred_name: str = "Pred",
    num_workers: int = 4,
    verbose: bool = False,
    sanity_checker: Optional[SanityChecker] = None,
    sky_mask_enabled: bool = False,
    alignment_mode: str = "auto",
    input_space_hint: Optional[str] = None,
    max_cloud_points: int = POINTS3D_DEFAULT_MAX_POINTS,
    gt_is_depth: bool = False,
    gt_depth_is_radial: bool = True,
    distribution_config: Optional[DistributionConfig] = None,
    spatial_alignment: str = "auto",
) -> dict:
    """Evaluate per-pixel 3D point map (``points_3d``) predictions.

    The ``"pred"`` samples are ``(H, W, 3)`` camera-frame point maps in metres.
    The ``"gt"`` samples are either ``(H, W, 3)`` point maps (``gt_is_depth=False``)
    or ``(H, W)`` depth maps that are unprojected to a point map on the fly using
    the sample intrinsics (``gt_is_depth=True``; ``gt_depth_is_radial`` selects
    radial vs planar GT depth).  Metrics are emitted in two semantic spaces —
    ``native`` (raw prediction) and, when a gauge alignment is applied, ``metric``
    (after resolving the unknown similarity gauge) — with a canonical alias,
    mirroring the depth pipeline.

    Categories:
      - ``point_error``: Euclidean 3D agreement (EPE/RMSE/percentiles/δ-acc),
        with ``image_mean``/``image_median``/``pixel_pool`` reducers.
      - ``error_decomposition``: radial (≈depth) vs lateral (≈camera-model)
        split, ``lateral_fraction``, plus angular ray error and ρ_A computed on
        the native point-map directions (the camera-faithful frame).
      - ``geometric``: true-3D surface normals and 3D discontinuity F1.
      - ``cloud_distance``: Chamfer and F-score (correspondence-free).

    Args:
        dataset: MultiModalDataset yielding ``gt``/``pred`` point maps.
        fov_domain: Explicit FoV domain for the angular sub-metrics; auto-detected
            from calibration intrinsics on the first sample when *None*.
        alignment_mode: ``none``/``scale``/``similarity``/``auto``.  ``auto``
            applies ``similarity`` only when ``input_space_hint == 'relative'``,
            else ``none`` (metric models are scored natively).
        input_space_hint: Optional declared input space (``'metric'`` or
            ``'relative'``) that drives ``auto`` alignment.
        max_cloud_points: Per-cloud subsample cap for the cloud_distance KD-tree.
        distribution_config: Optional shared bins for per-sample and pooled
            ``rmse3d.distribution`` counts of Euclidean correspondence errors.
        spatial_alignment: How a GT/prediction resolution mismatch is
            reconciled: ``auto``, ``crop`` or ``resize``
            (:func:`~euler_eval.data.classify_spatial_alignment`). Metrics
            run on the GT grid: a crop trims the GT to the region the
            prediction covers, a resize moves the prediction onto the GT
            (:func:`~euler_eval.data.align_to_ground_truth`), so GT point maps
            are never interpolated.

    Returns:
        Dict with ``points_3d_native``/``points_3d_metric``/``points_3d``
        summaries, ``per_file_metrics``, ``dataset_info``, ``space_info`` and
        ``spatial_info``.
    """
    valid_alignment_modes = {"none", "scale", "similarity", "auto"}
    if alignment_mode not in valid_alignment_modes:
        raise ValueError(
            f"Invalid alignment_mode '{alignment_mode}'. "
            f"Expected one of {sorted(valid_alignment_modes)}."
        )
    valid_input_space_hints = {None, "metric", "relative"}
    if input_space_hint not in valid_input_space_hints:
        raise ValueError(
            f"Invalid input_space_hint '{input_space_hint}'. "
            "Expected None, 'metric', or 'relative'."
        )

    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("Dataset has no matched samples")

    print("Scanning points_3d GT depth range for F_A...")
    dataset_max_depth = _points_3d_max_gt_depth(
        dataset,
        gt_is_depth=gt_is_depth,
        gt_depth_is_radial=gt_depth_is_radial,
    )
    f_a_max_threshold = dataset_max_depth / 20.0

    # Resolve the gauge alignment to apply.
    if alignment_mode == "auto":
        resolved_mode = "similarity" if input_space_hint == "relative" else "none"
    else:
        resolved_mode = alignment_mode
    alignment_applied = resolved_mode in {"scale", "similarity"}
    emit_native = True
    emit_metric = alignment_applied
    spaces = ["native"] + (["metric"] if emit_metric else [])
    input_space_detected = input_space_hint or (
        "relative" if alignment_applied else "metric"
    )

    mode_note = f" -> {resolved_mode}" if alignment_mode == "auto" else ""
    print(f"Points-3D alignment mode: {alignment_mode}{mode_note}")

    resolved_domain: Optional[str] = fov_domain
    threshold_deg: Optional[float] = (
        get_threshold_for_domain(resolved_domain) if resolved_domain else None
    )

    _reduce_dicts = _reduce_metric_dicts

    def _init_space(temp_dir: Path, name: str) -> dict:
        return {
            "pe_images": [],
            "dec_images": [],
            "edge_images": [],
            "cloud_images": [],
            "e_store": _StreamingValueStore(str(temp_dir / f"{name}_e.bin")),
            "distribution": (
                ErrorDistribution(distribution_config, "rmse3d")
                if distribution_config else None
            ),
            "rel_store": _StreamingValueStore(str(temp_dir / f"{name}_rel.bin")),
            "normal_store": _StreamingValueStore(str(temp_dir / f"{name}_normal.bin")),
            "acc_counts": {tau: 0 for tau in POINTS3D_ABS_THRESHOLDS},
            "acc_rel_counts": {tau: 0 for tau in POINTS3D_REL_THRESHOLDS},
            "n_points": 0,
            "normal_below": {11.25: 0, 22.5: 0, 30.0: 0},
            "normal_count": 0,
        }

    def _summarize_space(store: dict, angular_agg: dict, rho_a_agg: dict) -> dict:
        point_error: dict = {}
        pe_image_mean = _reduce_dicts(store["pe_images"], np.mean)
        pe_image_median = _reduce_dicts(store["pe_images"], np.median)
        if pe_image_mean:
            point_error["image_mean"] = pe_image_mean
        if pe_image_median:
            point_error["image_median"] = pe_image_median
        n_pts = store["n_points"]
        if n_pts > 0:
            e_med, e_p90, e_p95 = store["e_store"].quantiles([0.5, 0.9, 0.95])
            rel_med, rel_p90 = store["rel_store"].quantiles([0.5, 0.9])
            pixel_pool = {
                "mae3d": store["e_store"].mean(),
                "median3d": e_med,
                "p90": e_p90,
                "p95": e_p95,
                "rel_median": rel_med,
                "rel_p90": rel_p90,
            }
            for tau in POINTS3D_ABS_THRESHOLDS:
                pixel_pool[points3d_threshold_key("acc", tau)] = (
                    store["acc_counts"][tau] / n_pts * 100.0
                )
            for tau in POINTS3D_REL_THRESHOLDS:
                pixel_pool[points3d_threshold_key("acc_rel", tau)] = (
                    store["acc_rel_counts"][tau] / n_pts * 100.0
                )
            point_error["pixel_pool"] = pixel_pool

        decomposition = _reduce_dicts(store["dec_images"], np.mean)
        decomposition["angular_error"] = angular_agg
        decomposition["rho_a"] = rho_a_agg

        geometric: dict = {}
        if store["normal_count"] > 0:
            (n_med,) = store["normal_store"].quantiles([0.5])
            geometric["normal_consistency"] = {
                "mean_angle": store["normal_store"].mean(),
                "median_angle": n_med,
                "percent_below_11_25": store["normal_below"][11.25]
                / store["normal_count"]
                * 100.0,
                "percent_below_22_5": store["normal_below"][22.5]
                / store["normal_count"]
                * 100.0,
                "percent_below_30": store["normal_below"][30.0]
                / store["normal_count"]
                * 100.0,
            }
        edge_agg = _reduce_dicts(store["edge_images"], np.mean)
        if edge_agg:
            geometric["point_edge_f1"] = edge_agg

        cloud = _reduce_dicts(store["cloud_images"], np.mean)

        summary: dict = _distribution_summary(store)
        if point_error:
            summary["point_error"] = point_error
        if decomposition:
            summary["error_decomposition"] = decomposition
        if geometric:
            summary["geometric"] = geometric
        if cloud:
            summary["cloud_distance"] = cloud
        return summary

    # Native-frame angular accumulators (rays-style streaming).
    _agg_total = 0
    _agg_sum = 0.0
    _agg_below = {5: 0, 10: 0, 15: 0, 20: 0, 30: 0}
    _HIST_BINS = 18000
    _HIST_MAX = 180.0
    _agg_hist = np.zeros(_HIST_BINS, dtype=np.int64)
    rho_a_values: list[float] = []

    per_file_metrics: dict = {}
    gt_native_dims: Optional[tuple[int, int]] = None
    pred_native_dims: Optional[tuple[int, int]] = None
    evaluated_dims: Optional[tuple[int, int]] = None
    spatial_method = "none"
    logged_alignment = False
    total_evaluated_points = 0
    canonical_sp = "metric" if emit_metric else "native"
    spatial_tracker = _SpatialTracker()
    crop_origin: Optional[tuple[int, int]] = None
    prediction_resample: list = [1, 1]
    item_statistics: dict = {}

    with tempfile.TemporaryDirectory(prefix="euler_eval_points_3d_") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        stores = {sp: _init_space(temp_dir, sp) for sp in spaces}
        try:
            print("Computing per-image points_3d metrics...")
            points_iter = _prefetched_iter(dataset, num_workers)
            sky_coverage = _SkyMaskCoverage()
            head_grid = pred_head_source_grid(dataset)
            gt_sentinel = declared_invalid_sentinel(dataset, "gt")
            reported_mode = spatial_alignment
            for i, sample in tqdm(
                points_iter,
                total=num_samples,
                desc="Processing points_3d pairs",
            ):
                # A prediction's recorded source_grid beats the shape guess of 'auto'.
                alignment = sample_spatial_alignment(sample, spatial_alignment, head_grid)
                if i == 0:
                    reported_mode = spatial_alignment_mode(alignment)
                hierarchy, entry_id = _extract_hierarchy(sample)
                pts_pred = to_numpy_points_3d(sample["pred"])
                if gt_is_depth:
                    intrinsics_gt = _get_intrinsics_K(sample)
                    if intrinsics_gt is None:
                        raise ValueError(
                            f"Sample {entry_id!r}: points_3d GT synthesis from "
                            "depth requires intrinsics (gt.intrinsics or "
                            "gt.calibration)."
                        )
                    pts_gt = unproject_depth_to_points(
                        mask_invalid_sentinel(
                            to_numpy_depth(sample["gt"]), gt_sentinel, fill=0.0
                        ),
                        intrinsics_gt,
                        depth_is_radial=gt_depth_is_radial,
                    )
                else:
                    pts_gt = to_numpy_points_3d(sample["gt"])

                gt_shape, pred_shape = pts_gt.shape[:2], pts_pred.shape[:2]
                # As for dense depth, the GT stays as measured; invalid GT
                # points never blend into valid ones.
                pts_pred, pts_gt, sample_method = align_to_ground_truth(
                    pts_pred, pts_gt, spatial_alignment=alignment
                )
                sample_origin = _crop_origin(sample_method, alignment, pred_shape)
                spatial_tracker.add(
                    sample_method, gt_shape, pred_shape, pts_gt.shape[:2],
                    sample_origin or (0, 0),
                )
                if i == 0:
                    gt_native_dims, pred_native_dims = gt_shape, pred_shape
                    spatial_method = sample_method
                    evaluated_dims = pts_gt.shape[:2]
                    crop_origin = sample_origin
                    prediction_resample = _prediction_resample(
                        sample_method, alignment, gt_shape, pred_shape
                    )
                if sample_method != "none" and not logged_alignment:
                    print(
                        f"  Aligning GT {gt_shape} and pred {pred_shape} "
                        f"({sample_method}): evaluated on {pts_gt.shape[:2]}"
                    )
                    logged_alignment = True

                if resolved_domain is None and i == 0:
                    intrinsics_K = _get_intrinsics_K(sample)
                    if intrinsics_K is not None:
                        h, w = pts_gt.shape[:2]
                        resolved_domain = classify_fov_domain(intrinsics_K, h, w)
                        print(f"  FoV domain auto-detected: {resolved_domain}")
                    else:
                        resolved_domain = "lfov"
                        print("  FoV domain: defaulting to lfov (no intrinsics)")
                    threshold_deg = get_threshold_for_domain(resolved_domain)

                finite = (
                    np.isfinite(pts_gt).all(axis=-1)
                    & np.isfinite(pts_pred).all(axis=-1)
                )
                gt_norm = np.linalg.norm(pts_gt, axis=-1)
                valid = finite & (gt_norm > 0)
                if sky_mask_enabled:
                    sky_valid = _get_sky_mask(sample)
                    sky_coverage.add(sky_valid)
                    if sky_valid is not None:
                        if sky_valid.shape[:2] != pts_pred.shape[:2]:
                            sky_valid = align_to_prediction(
                                sky_valid, pts_pred, spatial_alignment=alignment
                            )
                        valid = valid & sky_valid

                if sanity_checker is not None:
                    sanity_checker.validate_points_3d_input(
                        pts_pred, pts_gt, entry_id
                    )

                gv = pts_gt[valid]
                pv = pts_pred[valid]

                # Angular ray error on native directions (camera-faithful).
                angles = compute_angular_errors(pts_pred, pts_gt, valid_mask=valid)
                per_img_ang_mean = float(np.mean(angles)) if angles.size else None
                per_img_ang_median = (
                    float(np.median(angles)) if angles.size else None
                )
                if angles.size:
                    _agg_total += int(angles.size)
                    _agg_sum += float(np.sum(angles))
                    for thr in (5, 10, 15, 20, 30):
                        _agg_below[thr] += int(np.sum(angles < thr))
                    bin_idx = np.clip(
                        (angles / _HIST_MAX * _HIST_BINS).astype(np.int64),
                        0,
                        _HIST_BINS - 1,
                    )
                    np.add.at(_agg_hist, bin_idx, 1)
                rho_a_img = (
                    compute_rho_a(angles, threshold_deg)
                    if (threshold_deg is not None and angles.size)
                    else float("nan")
                )
                rho_a_values.append(rho_a_img)
                total_evaluated_points += int(valid.sum())

                file_space_values: dict = {}
                for sp in spaces:
                    if sp == "native" or gv.shape[0] < 3:
                        scale, rot, trans = (
                            1.0,
                            np.eye(3, dtype=np.float32),
                            np.zeros(3, dtype=np.float32),
                        )
                    elif resolved_mode == "scale":
                        scale = fit_scale_transform(pv, gv)
                        rot = np.eye(3, dtype=np.float32)
                        trans = np.zeros(3, dtype=np.float32)
                    else:
                        scale, rot, trans = fit_similarity_transform(
                            pv, gv, with_scale=True
                        )

                    if sp == "native":
                        pred_map_sp = pts_pred
                        pv_sp = pv
                    else:
                        pred_map_sp = apply_point_transform(
                            pts_pred, scale, rot, trans
                        )
                        pv_sp = apply_point_transform(pv, scale, rot, trans)

                    pe = dec = cd = ef = None
                    distribution_errors = np.empty(0)
                    per_img_normal_mean = None
                    # Correspondences scored: the pixel_pool weight.
                    item_statistics.setdefault(_item_id(hierarchy, entry_id), {})[
                        f"{sp}.point_error.count"
                    ] = int(pv_sp.shape[0])
                    if pv_sp.shape[0] > 0:
                        st = stores[sp]
                        dd = decompose_point_errors(pv_sp, gv)
                        if distribution_config is not None:
                            distribution_errors = point_error_magnitudes(pv_sp, gv)
                        pe = compute_point_error_metrics(
                            dd["euclidean"], dd["relative"]
                        )
                        dec = compute_decomposition_metrics(
                            dd["radial"], dd["lateral"]
                        )
                        st["e_store"].append(dd["euclidean"])
                        st["rel_store"].append(dd["relative"])
                        st["n_points"] += int(dd["euclidean"].size)
                        for tau in POINTS3D_ABS_THRESHOLDS:
                            st["acc_counts"][tau] += int(
                                np.sum(dd["euclidean"] < tau)
                            )
                        for tau in POINTS3D_REL_THRESHOLDS:
                            st["acc_rel_counts"][tau] += int(
                                np.sum(dd["relative"] < tau)
                            )
                        if pe:
                            st["pe_images"].append(pe)
                        if dec:
                            st["dec_images"].append(dec)

                        normal_angles, normal_meta = compute_point_normal_angles(
                            pred_map_sp, pts_gt, valid_mask=valid,
                            return_metadata=True,
                        )
                        if normal_angles.size:
                            st["normal_store"].append(normal_angles)
                            st["normal_count"] += int(normal_angles.size)
                            st["normal_below"][11.25] += int(
                                np.sum(normal_angles < 11.25)
                            )
                            st["normal_below"][22.5] += int(
                                np.sum(normal_angles < 22.5)
                            )
                            st["normal_below"][30.0] += int(
                                np.sum(normal_angles < 30.0)
                            )
                            per_img_normal_mean = normal_meta["mean_angle"]
                        edge_full = compute_point_edge_f1(
                            pred_map_sp, pts_gt, valid_mask=valid
                        )
                        ef = {k: edge_full[k] for k in ("precision", "recall", "f1")}
                        st["edge_images"].append(ef)

                        cd = compute_cloud_distance_metrics(
                            pv_sp,
                            gv,
                            max_points=max_cloud_points,
                            fscore_auc_max_threshold=f_a_max_threshold,
                        )
                        if cd:
                            st["cloud_images"].append(cd)

                    fval: dict = {}
                    if stores[sp]["distribution"] is not None:
                        fval["distributions"] = stores[sp]["distribution"].add(
                            distribution_errors
                        )
                    if pe:
                        fval["point_error"] = pe
                    dval = dict(dec) if dec else {}
                    if per_img_ang_mean is not None:
                        dval["angular_error"] = {
                            "mean": per_img_ang_mean,
                            "median": per_img_ang_median,
                        }
                    if np.isfinite(rho_a_img):
                        dval["rho_a"] = float(rho_a_img)
                    if dval:
                        fval["error_decomposition"] = dval
                    gval: dict = {}
                    if per_img_normal_mean is not None:
                        gval["normal_consistency"] = {
                            "mean_angle": per_img_normal_mean
                        }
                    if ef:
                        gval["point_edge_f1"] = ef
                    if gval:
                        fval["geometric"] = gval
                    if cd:
                        fval["cloud_distance"] = cd
                    file_space_values[sp] = fval

                canon = file_space_values.get(canonical_sp, {})
                if sanity_checker is not None and canon:
                    pe_c = canon.get("point_error", {})
                    dec_c = canon.get("error_decomposition", {})
                    sanity_checker.validate_points_3d_metrics(
                        mae3d=pe_c.get("mae3d"),
                        lateral_fraction=dec_c.get("lateral_fraction"),
                        rho_a=dec_c.get("rho_a"),
                        mean_angle=per_img_ang_mean,
                        file_id=entry_id,
                    )

                metrics_dict = {"points_3d": file_space_values.get(canonical_sp, {})}
                if emit_native:
                    metrics_dict["points_3d_native"] = file_space_values.get(
                        "native", {}
                    )
                if emit_metric:
                    metrics_dict["points_3d_metric"] = file_space_values.get(
                        "metric", {}
                    )
                set_value(
                    per_file_metrics,
                    hierarchy,
                    entry_id,
                    {"id": entry_id, "metrics": metrics_dict},
                )

            sky_coverage.warn_if_empty("points_3d")

            print("Aggregating points_3d results...")
            if _agg_total > 0:
                cumsum = np.cumsum(_agg_hist)
                median_bin = int(np.searchsorted(cumsum, _agg_total / 2.0))
                approx_median = (median_bin + 0.5) * _HIST_MAX / _HIST_BINS
                angular_agg = {
                    "mean_angle": _agg_sum / _agg_total,
                    "median_angle": approx_median,
                    "percent_below_5": _agg_below[5] / _agg_total * 100,
                    "percent_below_10": _agg_below[10] / _agg_total * 100,
                    "percent_below_15": _agg_below[15] / _agg_total * 100,
                    "percent_below_20": _agg_below[20] / _agg_total * 100,
                    "percent_below_30": _agg_below[30] / _agg_total * 100,
                }
            else:
                angular_agg = aggregate_angular_errors([])
            rho_a_agg = aggregate_rho_a(rho_a_values)

            native_summary = _summarize_space(
                stores["native"], angular_agg, rho_a_agg
            )
            metric_summary = (
                _summarize_space(stores["metric"], angular_agg, rho_a_agg)
                if emit_metric
                else None
            )
            canonical_summary = metric_summary if emit_metric else native_summary
            emitted_spaces = ["native"] + (["metric"] if emit_metric else [])

            result = {
                "points_3d_native": native_summary,
                "points_3d_metric": metric_summary,
                "points_3d": canonical_summary,
                "per_file_metrics": per_file_metrics,
                "dataset_info": {
                    "num_pairs": num_samples,
                    "gt_name": gt_name,
                    "pred_name": pred_name,
                    "fov_domain": resolved_domain,
                    "threshold_deg": threshold_deg,
                    "evaluated_points": total_evaluated_points,
                    "gt_synthesized_from_depth": gt_is_depth,
                    "max_depth": dataset_max_depth,
                    "f_a_max_threshold": f_a_max_threshold,
                },
                "space_info": {
                    "input_space_detected": input_space_detected,
                    "metric_space_source": (
                        resolved_mode if alignment_applied else None
                    ),
                    "calibration_mode": alignment_mode,
                    "calibration_applied": alignment_applied,
                    "emitted_spaces": emitted_spaces,
                    "canonical_space": "metric" if emit_metric else "native",
                },
                "spatial_info": {
                    "gt_dimensions": {
                        "height": gt_native_dims[0],
                        "width": gt_native_dims[1],
                    }
                    if gt_native_dims
                    else None,
                    "pred_dimensions": {
                        "height": pred_native_dims[0],
                        "width": pred_native_dims[1],
                    }
                    if pred_native_dims
                    else None,
                    "mode": reported_mode,
                    "method": spatial_method,
                    "evaluated_dimensions": {
                        "height": evaluated_dims[0],
                        "width": evaluated_dims[1],
                    }
                    if evaluated_dims
                    else None,
                    "crop_origin": list(crop_origin) if crop_origin else None,
                    "prediction_resample": prediction_resample,
                    "uniform": spatial_tracker.uniform,
                },
                "item_statistics": item_statistics,
            }
            if sky_mask_enabled:
                result["gt_sky_masking"] = sky_coverage.info()
            return finalize_distributions(result, distribution_config, "rmse3d", "points_3d")
        finally:
            for st in stores.values():
                st["e_store"].close()
                st["rel_store"].close()
                st["normal_store"].close()


def evaluate_points_3d_sparse_samples(
    dataset: MultiModalDataset,
    pred_is_radial: bool = True,
    fov_domain: Optional[str] = None,
    gt_name: str = "GT",
    pred_name: str = "Pred",
    num_workers: int = 4,
    verbose: bool = False,
    sanity_checker: Optional[SanityChecker] = None,
    sky_mask_enabled: bool = False,
    alignment_mode: str = "auto_affine",
    input_space_hint: Optional[str] = None,
    max_cloud_points: int = POINTS3D_DEFAULT_MAX_POINTS,
    pred_is_depth: bool = True,
    sky_depth: Optional[float] = None,
    distribution_config: Optional[DistributionConfig] = None,
    spatial_alignment: str = "auto",
) -> dict:
    """Evaluate a depth **or** ``points_3d`` prediction against sparse GT.

    The sparse-LiDAR counterpart of :func:`evaluate_points_3d_samples`.
    ``distribution_config`` enables per-sample and pooled ``rmse3d`` histograms
    of Euclidean errors at the evaluated projected correspondences.
    The ground truth is a sparse
    point cloud (``gt.sparse_depth``), transformed into the camera frame and
    projected into the prediction plane to yield both a visible GT point cloud
    and per-pixel correspondences.  The prediction is one of:

      - **dense depth** (``pred_is_depth=True``, the default): unprojected with
        the GT intrinsics into a point map.  The ``native``/``metric`` gauge is
        the depth affine scale-and-shift selected by ``alignment_mode``
        (``none``/``auto_affine``/``affine``); ``metric`` unprojects the
        calibrated depth.
      - **native ``points_3d`` map** (``pred_is_depth=False``): the predicted
        ``(H, W, 3)`` points are scored *directly* — no unprojection.  Because
        such "predict-your-own-camera" points live in the model's own frame, the
        gauge is the 3D similarity resolved by ``alignment_mode``
        (``none``/``scale``/``similarity``/``auto``) over the correspondences,
        mirroring the dense :func:`evaluate_points_3d_samples` path.

    Emitted metric categories (all under the ``points3d`` namespace, in
    ``native``/``metric`` gauge spaces with a canonical alias):

      - ``cloud_distance`` — the **primary** geometry metric here.  Because the
        GT is sparse and the prediction dense, only the correspondence-free
        ``gt→pred`` direction is used for the fixed-threshold diagnostics, so
        these report **completeness** (mean/median nearest-predicted distance
        per GT return) and **recall**.  ``f_a`` additionally performs the
        symmetric comparison required for F-score AUC (see
        :func:`compute_sparse_cloud_distance_metrics`).
      - ``point_error`` — Euclidean 3D agreement (EPE/RMSE/percentiles/δ-acc)
        computed at the projected sparse correspondences.
      - ``error_decomposition`` — radial (≈depth) vs lateral (≈camera-model)
        split, ``lateral_fraction``, plus ray angular error and ρ_A on the
        native point-map directions.

    Dense-neighbourhood ``geometric`` metrics (normals, edge F1) are omitted,
    exactly as the sparse-depth pipeline omits SSIM/normals/edge F1.

    Args:
        dataset: MultiModalDataset with a sparse ``gt`` point cloud, a ``pred``
            dense depth map (``pred_is_depth=True``) or ``(H, W, 3)`` point map
            (``pred_is_depth=False``), and hierarchical ``intrinsics`` /
            ``camera_extrinsics`` (optionally ``lidar_extrinsics`` /
            ``segmentation``).
        pred_is_radial: Whether a *depth* prediction stores radial (Euclidean)
            depth.  Ignored when ``pred_is_depth`` is False.
        alignment_mode: Depth calibration mode (``none``/``auto_affine``/
            ``affine``) when ``pred_is_depth``; otherwise the points gauge mode
            (``none``/``scale``/``similarity``/``auto``).
        input_space_hint: Declared prediction space that forces calibration:
            ``relative``/``affine`` for depth, ``relative``/``metric`` for
            points.
        max_cloud_points: Per-cloud subsample cap for the cloud-distance query.
        pred_is_depth: Whether the prediction is a dense depth map (unprojected)
            or a native ``points_3d`` map (scored directly).
        sky_depth: Optional depth cap and predicted-sky fill value, supported
            for depth predictions. GT points are capped radially, preserving
            their directions, to match the sparse-depth evaluation range.
        spatial_alignment: How a GT/prediction resolution mismatch is
            reconciled: ``auto``, ``crop`` or ``resize``
            (:func:`~euler_eval.data.classify_spatial_alignment`).

    Returns:
        Dict shaped like :func:`evaluate_points_3d_samples`:
        ``points_3d_native`` / ``points_3d_metric`` / ``points_3d`` summaries,
        ``per_file_metrics``, ``dataset_info``, ``space_info`` and
        ``spatial_info``.
    """
    validate_sky_depth(sky_depth)
    if sky_depth is not None and not pred_is_depth:
        raise ValueError("sky_depth is only supported for depth predictions")
    if pred_is_depth:
        valid_alignment_modes = {"none", "auto_affine", "affine"}
        valid_input_space_hints = {None, "relative", "affine"}
    else:
        valid_alignment_modes = {"none", "scale", "similarity", "auto"}
        valid_input_space_hints = {None, "relative", "metric"}
    if alignment_mode not in valid_alignment_modes:
        raise ValueError(
            f"Invalid alignment_mode '{alignment_mode}'. "
            f"Expected one of {sorted(valid_alignment_modes)}."
        )
    if input_space_hint not in valid_input_space_hints:
        raise ValueError(
            f"Invalid input_space_hint '{input_space_hint}'. "
            f"Expected one of {sorted(str(v) for v in valid_input_space_hints)}."
        )

    num_samples = len(dataset)
    if num_samples == 0:
        raise ValueError("Dataset has no matched samples")

    print("Scanning sparse points_3d GT depth range for F_A...")
    dataset_max_depth = 0.0
    for sample_index in range(num_samples):
        range_sample = dataset[sample_index]
        range_cloud = to_numpy_point_cloud(range_sample["gt"])
        if pred_is_depth:
            range_shape = to_numpy_depth(range_sample["pred"]).shape[:2]
        else:
            range_shape = to_numpy_points_3d(range_sample["pred"]).shape[:2]
        range_intrinsics = _get_intrinsics_K(range_sample)
        range_extrinsics, _ = _get_pointcloud_to_camera_extrinsics(range_sample)
        if range_intrinsics is None or range_extrinsics is None:
            # The main evaluation loop emits the detailed sample-specific
            # configuration error; do not duplicate it in this range scan.
            continue
        range_map, range_mask, _ = project_point_cloud_to_point_map(
            range_cloud,
            range_intrinsics,
            range_extrinsics,
            range_shape,
        )
        if np.any(range_mask):
            range_depths = np.linalg.norm(range_map[range_mask], axis=-1)
            finite_depths = range_depths[
                np.isfinite(range_depths) & (range_depths > 0)
            ]
            if finite_depths.size:
                dataset_max_depth = max(
                    dataset_max_depth,
                    float(np.max(finite_depths)),
                )
    if sky_depth is not None:
        dataset_max_depth = min(dataset_max_depth, sky_depth)
    f_a_max_threshold = dataset_max_depth / 20.0

    resolved_domain: Optional[str] = fov_domain
    threshold_deg: Optional[float] = (
        get_threshold_for_domain(resolved_domain) if resolved_domain else None
    )

    def _init_space(temp_dir: Path, name: str) -> dict:
        return {
            "pe_images": [],
            "dec_images": [],
            "cloud_images": [],
            "e_store": _StreamingValueStore(str(temp_dir / f"p3ds_{name}_e.bin")),
            "distribution": (
                ErrorDistribution(distribution_config, "rmse3d")
                if distribution_config else None
            ),
            "rel_store": _StreamingValueStore(str(temp_dir / f"p3ds_{name}_rel.bin")),
            "acc_counts": {tau: 0 for tau in POINTS3D_ABS_THRESHOLDS},
            "acc_rel_counts": {tau: 0 for tau in POINTS3D_REL_THRESHOLDS},
            "n_points": 0,
        }

    def _summarize_space(store: dict, angular_agg: dict, rho_a_agg: dict) -> dict:
        point_error: dict = {}
        pe_image_mean = _reduce_metric_dicts(store["pe_images"], np.mean)
        pe_image_median = _reduce_metric_dicts(store["pe_images"], np.median)
        if pe_image_mean:
            point_error["image_mean"] = pe_image_mean
        if pe_image_median:
            point_error["image_median"] = pe_image_median
        n_pts = store["n_points"]
        if n_pts > 0:
            e_med, e_p90, e_p95 = store["e_store"].quantiles([0.5, 0.9, 0.95])
            rel_med, rel_p90 = store["rel_store"].quantiles([0.5, 0.9])
            pixel_pool = {
                "mae3d": store["e_store"].mean(),
                "median3d": e_med,
                "p90": e_p90,
                "p95": e_p95,
                "rel_median": rel_med,
                "rel_p90": rel_p90,
            }
            for tau in POINTS3D_ABS_THRESHOLDS:
                pixel_pool[points3d_threshold_key("acc", tau)] = (
                    store["acc_counts"][tau] / n_pts * 100.0
                )
            for tau in POINTS3D_REL_THRESHOLDS:
                pixel_pool[points3d_threshold_key("acc_rel", tau)] = (
                    store["acc_rel_counts"][tau] / n_pts * 100.0
                )
            point_error["pixel_pool"] = pixel_pool

        decomposition = _reduce_metric_dicts(store["dec_images"], np.mean)
        decomposition["angular_error"] = angular_agg
        decomposition["rho_a"] = rho_a_agg

        cloud = _reduce_metric_dicts(store["cloud_images"], np.mean)

        summary: dict = _distribution_summary(store)
        if point_error:
            summary["point_error"] = point_error
        if decomposition:
            summary["error_decomposition"] = decomposition
        if cloud:
            summary["cloud_distance"] = cloud
        return summary

    def _compute_space_metrics(
        store, pred_map, pred_ok, gt_point_map, gt_valid, gt_cloud
    ):
        """Compute + accumulate one gauge space's metrics for a sample.

        ``pred_ok`` is the per-pixel validity of *this* gauge space's prediction
        (already intersected with the sky mask), resolved by the caller so a
        negative affine shift or a zeroed point never leaks into the
        correspondences or the cloud.
        """
        corr_valid = gt_valid & pred_ok

        fval: dict = {}
        distribution_errors = np.empty(0)
        pv = pred_map[corr_valid]
        gv = gt_point_map[corr_valid]
        if pv.shape[0] > 0:
            dd = decompose_point_errors(pv, gv)
            if distribution_config is not None:
                distribution_errors = point_error_magnitudes(pv, gv)
            pe = compute_point_error_metrics(dd["euclidean"], dd["relative"])
            dec = compute_decomposition_metrics(dd["radial"], dd["lateral"])
            store["e_store"].append(dd["euclidean"])
            store["rel_store"].append(dd["relative"])
            store["n_points"] += int(dd["euclidean"].size)
            for tau in POINTS3D_ABS_THRESHOLDS:
                store["acc_counts"][tau] += int(np.sum(dd["euclidean"] < tau))
            for tau in POINTS3D_REL_THRESHOLDS:
                store["acc_rel_counts"][tau] += int(np.sum(dd["relative"] < tau))
            if pe:
                store["pe_images"].append(pe)
                fval["point_error"] = pe
            if dec:
                store["dec_images"].append(dec)
                fval["error_decomposition"] = dict(dec)
        if store["distribution"] is not None:
            fval["distributions"] = store["distribution"].add(distribution_errors)
        cd = compute_sparse_cloud_distance_metrics(
            pred_map[pred_ok],
            gt_cloud,
            max_points=max_cloud_points,
            fscore_auc_max_threshold=f_a_max_threshold,
        )
        if cd:
            store["cloud_images"].append(cd)
            fval["cloud_distance"] = cd
        return fval, int(corr_valid.sum())

    # Native-frame angular accumulators (rays-style streaming), shared across
    # spaces because ray direction is (near-)invariant to the depth gauge.
    _agg_total = 0
    _agg_sum = 0.0
    _agg_below = {5: 0, 10: 0, 15: 0, 20: 0, 30: 0}
    _HIST_BINS = 18000
    _HIST_MAX = 180.0
    _agg_hist = np.zeros(_HIST_BINS, dtype=np.int64)
    rho_a_values: list[float] = []

    per_file_metrics: dict = {}
    pred_native_dims: Optional[tuple[int, int]] = None
    normalized_predictions = False
    alignment_applied = False
    input_space_detected = "unknown"
    logged_stats = False
    total_input_points = 0
    total_projected_pixels = 0
    total_evaluated_points = 0
    projection_extrinsics_source: Optional[str] = None
    spatial_tracker = _SpatialTracker()
    item_statistics: dict = {}

    # For a native points_3d prediction the 3D similarity gauge is resolved up
    # front (like the dense points_3d path); for a depth prediction the affine
    # gauge is decided per the runtime normalized-range detection below.
    resolved_points_mode: Optional[str] = None
    if not pred_is_depth:
        if alignment_mode == "auto":
            resolved_points_mode = (
                "similarity" if input_space_hint == "relative" else "none"
            )
        else:
            resolved_points_mode = alignment_mode
        if resolved_points_mode in {"scale", "similarity"}:
            alignment_applied = True
        input_space_detected = input_space_hint or (
            "relative" if alignment_applied else "metric"
        )

    pred_kind = "depth" if pred_is_depth else "points_3d"
    if not pred_is_depth:
        note = f" -> {resolved_points_mode}" if alignment_mode == "auto" else ""
        print(f"Sparse points_3d ({pred_kind} pred) alignment mode: "
              f"{alignment_mode}{note}")
    elif alignment_mode == "none":
        print(f"Sparse points_3d ({pred_kind} pred) alignment mode: none")
    elif alignment_mode == "auto_affine":
        print(
            f"Sparse points_3d ({pred_kind} pred) alignment mode: auto_affine "
            "(normalized-depth detection)"
        )
    else:
        print(
            f"Sparse points_3d ({pred_kind} pred) alignment mode: affine "
            "(always apply scale-and-shift)"
        )

    with tempfile.TemporaryDirectory(prefix="euler_eval_points_3d_sparse_") as td_str:
        temp_dir = Path(td_str)
        stores = {sp: _init_space(temp_dir, sp) for sp in ("native", "metric")}
        try:
            print("Computing sparse points_3d metrics...")
            points_iter = _prefetched_iter(dataset, num_workers)
            sky_coverage = _SkyMaskCoverage()
            head_grid = pred_head_source_grid(dataset)
            pred_sentinel = declared_invalid_sentinel(dataset, "pred")
            reported_mode = spatial_alignment
            for i, sample in tqdm(
                points_iter,
                total=num_samples,
                desc="Processing sparse points_3d pairs",
            ):
                # A prediction's recorded source_grid beats the shape guess of 'auto'.
                alignment = sample_spatial_alignment(sample, spatial_alignment, head_grid)
                if i == 0:
                    reported_mode = spatial_alignment_mode(alignment)
                hierarchy, entry_id = _extract_hierarchy(sample)

                point_cloud = to_numpy_point_cloud(sample["gt"])
                if pred_is_depth:
                    depth_pred = mask_invalid_sentinel(
                        to_numpy_depth(sample["pred"]), pred_sentinel, fill=np.nan
                    )
                    pred_shape = depth_pred.shape[:2]
                else:
                    pts_pred = to_numpy_points_3d(sample["pred"])
                    pred_shape = pts_pred.shape[:2]
                intrinsics_K = _get_intrinsics_K(sample)
                camera_extrinsics, extrinsics_source = (
                    _get_pointcloud_to_camera_extrinsics(sample)
                )
                if intrinsics_K is None:
                    raise ValueError(
                        f"Sample {entry_id!r} is missing intrinsics for sparse "
                        "points_3d projection/unprojection."
                    )
                # As for sparse depth: onto the prediction grid when recorded.
                intrinsics_K = prediction_intrinsics(intrinsics_K, alignment)
                if camera_extrinsics is None:
                    raise ValueError(
                        f"Sample {entry_id!r} is missing usable camera_extrinsics "
                        "for sparse points_3d projection. Provide a direct "
                        "source-to-camera transform (for MUSES, lidar2rgb) or "
                        "separate lidar_extrinsics and camera_extrinsics poses."
                    )
                if projection_extrinsics_source is None:
                    projection_extrinsics_source = extrinsics_source

                spatial_tracker.add("pointcloud_projection", pred_shape)
                if i == 0:
                    pred_native_dims = pred_shape
                    if pred_is_depth:
                        finite_pred = depth_pred[np.isfinite(depth_pred)]
                        if (
                            input_space_hint in {"relative", "affine"}
                            and finite_pred.size
                        ):
                            normalized_predictions = True
                            input_space_detected = input_space_hint
                        elif (
                            finite_pred.size
                            and finite_pred.max() <= 1.0 + 1e-3
                            and finite_pred.min() >= -1.0 - 1e-3
                        ):
                            normalized_predictions = True
                            input_space_detected = "normalized"
                        elif finite_pred.size:
                            input_space_detected = "metric"
                        print(f"  Detected native depth space: {input_space_detected}")
                    else:
                        print(f"  Points_3d input space: {input_space_detected}")

                # Project the sparse GT cloud into the prediction camera frame.
                gt_point_map, sparse_mask, projection_meta = (
                    project_point_cloud_to_point_map(
                        point_cloud,
                        intrinsics_K,
                        camera_extrinsics,
                        pred_shape,
                    )
                )
                total_input_points += projection_meta["input_points"]
                total_projected_pixels += projection_meta["projected_pixels"]

                if resolved_domain is None and i == 0:
                    resolved_domain = classify_fov_domain(
                        intrinsics_K, pred_shape[0], pred_shape[1]
                    )
                    threshold_deg = get_threshold_for_domain(resolved_domain)
                    print(f"  FoV domain auto-detected: {resolved_domain}")

                sky_valid = None
                if sky_mask_enabled:
                    sky_valid = _get_sky_mask(sample)
                    sky_coverage.add(sky_valid)
                    if sky_valid is not None and sky_valid.shape[:2] != pred_shape:
                        ref = depth_pred if pred_is_depth else pts_pred
                        sky_valid = align_to_prediction(
                            sky_valid, ref, spatial_alignment=alignment
                        )

                gt_radial = np.linalg.norm(gt_point_map, axis=-1)

                # Visible GT returns (projection ∩ sky): defines the GT cloud
                # for cloud-distance completeness, independent of the gauge.
                gt_valid = (
                    sparse_mask
                    & (gt_radial > 0)
                    & np.isfinite(gt_radial)
                )
                if sky_valid is not None:
                    gt_valid = gt_valid & sky_valid
                gt_cloud = gt_point_map[gt_valid]

                # Build the native + metric predicted point maps and their
                # per-space validity masks, per prediction kind.
                if pred_is_depth:
                    depth_pred_raw = process_depth(
                        depth_pred, pred_is_radial, intrinsics_K
                    )
                    pred_sky_mask = (
                        _get_prediction_sky_mask(sample, depth_pred, alignment)
                        if sky_depth is not None
                        else None
                    )
                    if alignment_mode == "none":
                        depth_pred_aligned = depth_pred_raw
                    else:
                        do_alignment = (
                            alignment_mode == "affine" or normalized_predictions
                        )
                        if do_alignment:
                            fit_source = (
                                depth_pred
                                if normalized_predictions
                                else depth_pred_raw
                            )
                            fit_mask = (
                                sparse_mask
                                & (gt_radial > 0)
                                & np.isfinite(gt_radial)
                                & np.isfinite(fit_source)
                            )
                            if sky_valid is not None:
                                fit_mask &= sky_valid
                            if pred_sky_mask is not None:
                                fit_mask &= ~pred_sky_mask
                            depth_pred_aligned, s_fit, t_fit = compute_scale_and_shift(
                                fit_source,
                                gt_radial,
                                fit_mask,
                                max_gt_percentile=(
                                    SKY_MASK_ALIGNMENT_MAX_GT_PERCENTILE
                                    if sky_mask_enabled
                                    else None
                                ),
                            )
                            alignment_applied = True
                            if verbose and not logged_stats:
                                print(f"  Fitted scale={s_fit:.4f}, shift={t_fit:.4f}")
                        else:
                            depth_pred_aligned = depth_pred_raw

                    if sky_depth is not None:
                        # Keep actual GT ray directions, including subpixel
                        # offsets, while limiting each point's radial depth.
                        gt_scale = np.ones_like(gt_radial)
                        beyond_cap = gt_radial > sky_depth
                        gt_scale[beyond_cap] = sky_depth / gt_radial[beyond_cap]
                        gt_point_map = gt_point_map * gt_scale[..., None]
                        gt_cloud = gt_point_map[gt_valid]
                    gt_radial, depth_pred_raw, depth_pred_aligned = _apply_sky_depth(
                        gt_radial, depth_pred_raw, depth_pred_aligned,
                        sky_depth, pred_sky_mask,
                    )

                    if verbose and not logged_stats:
                        _log_sample_stats(gt_radial, depth_pred_raw, "SPARSE POINTS_3D")
                        logged_stats = True

                    pred_map_native = unproject_depth_to_points(
                        depth_pred_raw, intrinsics_K, depth_is_radial=True
                    )
                    aligned_is_raw = depth_pred_aligned is depth_pred_raw
                    pred_map_metric = (
                        pred_map_native
                        if aligned_is_raw
                        else unproject_depth_to_points(
                            depth_pred_aligned, intrinsics_K, depth_is_radial=True
                        )
                    )
                    pred_ok_native = np.isfinite(depth_pred_raw) & (depth_pred_raw > 0)
                    pred_ok_metric = (
                        pred_ok_native
                        if aligned_is_raw
                        else np.isfinite(depth_pred_aligned)
                        & (depth_pred_aligned > 0)
                    )
                    sample_aligned = not aligned_is_raw
                else:
                    pred_map_native = pts_pred
                    pred_ok_native = (
                        np.isfinite(pts_pred).all(axis=-1)
                        & (np.linalg.norm(pts_pred, axis=-1) > 0)
                    )
                    sample_aligned = resolved_points_mode in {"scale", "similarity"}
                    if sample_aligned:
                        fit_mask = gt_valid & pred_ok_native
                        gv_fit = gt_point_map[fit_mask]
                        pv_fit = pts_pred[fit_mask]
                        if gv_fit.shape[0] < 3:
                            scale, rot, trans = (
                                1.0,
                                np.eye(3, dtype=np.float32),
                                np.zeros(3, dtype=np.float32),
                            )
                        elif resolved_points_mode == "scale":
                            scale = fit_scale_transform(pv_fit, gv_fit)
                            rot = np.eye(3, dtype=np.float32)
                            trans = np.zeros(3, dtype=np.float32)
                        else:
                            scale, rot, trans = fit_similarity_transform(
                                pv_fit, gv_fit, with_scale=True
                            )
                        pred_map_metric = apply_point_transform(
                            pts_pred, scale, rot, trans
                        )
                        pred_ok_metric = (
                            np.isfinite(pred_map_metric).all(axis=-1)
                            & (np.linalg.norm(pred_map_metric, axis=-1) > 0)
                        )
                        if verbose and not logged_stats:
                            print(f"  Fitted gauge scale={float(scale):.4f}")
                            logged_stats = True
                    else:
                        pred_map_metric = pred_map_native
                        pred_ok_metric = pred_ok_native

                if sky_valid is not None:
                    pred_ok_native = pred_ok_native & sky_valid
                    pred_ok_metric = pred_ok_metric & sky_valid

                if sanity_checker is not None:
                    # Keep the sanity-check sample accounting consistent with
                    # the dense points_3d evaluator.  Metric validation below
                    # may add warnings, but sample counting belongs to input
                    # validation so each evaluated pair is counted once.
                    sanity_checker.validate_points_3d_input(
                        pred_map_native, gt_point_map, entry_id
                    )

                # Native correspondence mask drives the shared angular metrics.
                native_corr = gt_valid & pred_ok_native
                total_evaluated_points += int(native_corr.sum())

                # Angular ray error on native directions (camera-faithful).
                angles = compute_angular_errors(
                    pred_map_native, gt_point_map, valid_mask=native_corr
                )
                per_img_ang_mean = float(np.mean(angles)) if angles.size else None
                per_img_ang_median = (
                    float(np.median(angles)) if angles.size else None
                )
                if angles.size:
                    _agg_total += int(angles.size)
                    _agg_sum += float(np.sum(angles))
                    for thr in (5, 10, 15, 20, 30):
                        _agg_below[thr] += int(np.sum(angles < thr))
                    bin_idx = np.clip(
                        (angles / _HIST_MAX * _HIST_BINS).astype(np.int64),
                        0,
                        _HIST_BINS - 1,
                    )
                    np.add.at(_agg_hist, bin_idx, 1)
                rho_a_img = (
                    compute_rho_a(angles, threshold_deg)
                    if (threshold_deg is not None and angles.size)
                    else float("nan")
                )
                rho_a_values.append(rho_a_img)

                file_space_values: dict = {}
                item_counts = item_statistics.setdefault(
                    _item_id(hierarchy, entry_id), {}
                )
                native_fval, item_counts["native.point_error.count"] = (
                    _compute_space_metrics(
                        stores["native"],
                        pred_map_native,
                        pred_ok_native,
                        gt_point_map,
                        gt_valid,
                        gt_cloud,
                    )
                )
                file_space_values["native"] = native_fval
                if sample_aligned:
                    metric_fval, item_counts["metric.point_error.count"] = (
                        _compute_space_metrics(
                            stores["metric"],
                            pred_map_metric,
                            pred_ok_metric,
                            gt_point_map,
                            gt_valid,
                            gt_cloud,
                        )
                    )
                    file_space_values["metric"] = metric_fval

                # Attach shared angular error / rho_a to each space's per-file dict.
                for fval in file_space_values.values():
                    dval = fval.get("error_decomposition", {})
                    if per_img_ang_mean is not None:
                        dval["angular_error"] = {
                            "mean": per_img_ang_mean,
                            "median": per_img_ang_median,
                        }
                    if np.isfinite(rho_a_img):
                        dval["rho_a"] = float(rho_a_img)
                    if dval:
                        fval["error_decomposition"] = dval

                canonical_sp = "metric" if sample_aligned else "native"
                canon = file_space_values.get(canonical_sp, {})
                if sanity_checker is not None and canon:
                    pe_c = canon.get("point_error", {})
                    dec_c = canon.get("error_decomposition", {})
                    sanity_checker.validate_points_3d_metrics(
                        mae3d=pe_c.get("mae3d"),
                        lateral_fraction=dec_c.get("lateral_fraction"),
                        rho_a=dec_c.get("rho_a"),
                        mean_angle=per_img_ang_mean,
                        file_id=entry_id,
                    )

                metrics_dict = {"points_3d": canon}
                metrics_dict["points_3d_native"] = file_space_values.get("native", {})
                if sample_aligned:
                    metrics_dict["points_3d_metric"] = file_space_values.get(
                        "metric", {}
                    )
                set_value(
                    per_file_metrics,
                    hierarchy,
                    entry_id,
                    {"id": entry_id, "metrics": metrics_dict},
                )

            sky_coverage.warn_if_empty("sparse points_3d")

            print("Aggregating sparse points_3d results...")
            if _agg_total > 0:
                cumsum = np.cumsum(_agg_hist)
                median_bin = int(np.searchsorted(cumsum, _agg_total / 2.0))
                approx_median = (median_bin + 0.5) * _HIST_MAX / _HIST_BINS
                angular_agg = {
                    "mean_angle": _agg_sum / _agg_total,
                    "median_angle": approx_median,
                    "percent_below_5": _agg_below[5] / _agg_total * 100,
                    "percent_below_10": _agg_below[10] / _agg_total * 100,
                    "percent_below_15": _agg_below[15] / _agg_total * 100,
                    "percent_below_20": _agg_below[20] / _agg_total * 100,
                    "percent_below_30": _agg_below[30] / _agg_total * 100,
                }
            else:
                angular_agg = aggregate_angular_errors([])
            rho_a_agg = aggregate_rho_a(rho_a_values)

            emit_metric = alignment_applied
            native_summary = _summarize_space(
                stores["native"], angular_agg, rho_a_agg
            )
            metric_summary = (
                _summarize_space(stores["metric"], angular_agg, rho_a_agg)
                if emit_metric
                else None
            )
            canonical_summary = metric_summary if emit_metric else native_summary
            emitted_spaces = ["native"] + (["metric"] if emit_metric else [])

            result = {
                "points_3d_native": native_summary,
                "points_3d_metric": metric_summary,
                "points_3d": canonical_summary,
                "per_file_metrics": per_file_metrics,
                "dataset_info": {
                    "num_pairs": num_samples,
                    "gt_name": gt_name,
                    "pred_name": pred_name,
                    "gt_representation": "point_cloud",
                    "pred_representation": "depth" if pred_is_depth else "points_3d",
                    "fov_domain": resolved_domain,
                    "threshold_deg": threshold_deg,
                    "input_points": total_input_points,
                    "projected_pixels": total_projected_pixels,
                    "evaluated_points": total_evaluated_points,
                    "gt_synthesized_from_depth": False,
                    "max_depth": dataset_max_depth,
                    "f_a_max_threshold": f_a_max_threshold,
                },
                "space_info": {
                    "input_space_detected": input_space_detected,
                    "metric_space_source": (
                        None
                        if not alignment_applied
                        else "scale_shift"
                        if pred_is_depth
                        else resolved_points_mode
                    ),
                    "calibration_mode": alignment_mode,
                    "calibration_applied": alignment_applied,
                    "emitted_spaces": emitted_spaces,
                    "canonical_space": "metric" if emit_metric else "native",
                },
                "spatial_info": {
                    "gt_dimensions": None,
                    "pred_dimensions": {
                        "height": pred_native_dims[0],
                        "width": pred_native_dims[1],
                    }
                    if pred_native_dims
                    else None,
                    "mode": reported_mode,
                    "method": "pointcloud_projection",
                    "extrinsics_source": projection_extrinsics_source,
                    "evaluated_dimensions": {
                        "height": pred_native_dims[0],
                        "width": pred_native_dims[1],
                    }
                    if pred_native_dims
                    else None,
                    "uniform": spatial_tracker.uniform,
                },
                "item_statistics": item_statistics,
            }
            if sky_mask_enabled:
                result["gt_sky_masking"] = sky_coverage.info()
            return finalize_distributions(result, distribution_config, "rmse3d", "points_3d")
        finally:
            for st in stores.values():
                st["e_store"].close()
                st["rel_store"].close()
