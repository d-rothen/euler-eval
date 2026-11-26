"""Depth evaluation package.

Public programmatic API (lazily imported so that ``import euler_eval`` stays
cheap; heavy metric backends only load on first use):

* :func:`evaluate` (:mod:`euler_eval.api`) — the CLI from Python: results in
  each prediction's ``.eval/``, the run's own files in a given directory,
  errors as exceptions (``ConfigError``, ``EvaluationError``,
  ``WeightsUnavailableError`` on an offline node: run ``euler-eval.init``).
* :func:`validation_set_for` — the in-training validation of an euler-eval task
  (``depth.dense``, ``depth.sparse``, ``rgb.restoration``) with the CLI's
  metric code, for euler-train's ``declare_validation_set`` / ``log_validation``.
* :mod:`euler_eval.validation` — in-training/programmatic depth validation
  (``evaluate_dense_depth_sample``, ``evaluate_sparse_depth_sample``,
  ``DepthValidationAggregator``, ``build_validation_gt_dataset``, and
  validation sets: ``DepthValidationSet``, ``DepthValidationPass``).
* :mod:`euler_eval.calibration` — calibration extraction from euler-loading
  samples.
* :mod:`euler_eval.metrics` — pure-array metric functions.
* :mod:`euler_eval.data` — dataset builders, converters, projection, and
  alignment helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

_VALIDATION_EXPORTS = (
    "BENCHMARK_DEPTH_BIN_NAMES",
    "DepthBenchmarkEvaluation",
    "DepthSampleEvaluation",
    "DepthValidationAggregator",
    "DepthValidationPass",
    "DepthValidationSet",
    "VALIDATION_ALIGNMENT_MODES",
    "build_validation_gt_dataset",
    "evaluate_dense_depth_sample",
    "evaluate_sparse_depth_sample",
    "summarize_reduced_state",
)
_CALIBRATION_EXPORTS = (
    "get_sample_intrinsics",
    "get_sample_pointcloud_to_camera_extrinsics",
)

_API_EXPORTS = (
    "ConfigError",
    "EvaluationError",
    "EvaluationResult",
    "check_task",
    "evaluate",
)
_WEIGHTS_EXPORTS = ("WeightsUnavailableError",)
_VALIDATION_SET_EXPORTS = ("validation_set_for",)
_RGB_VALIDATION_EXPORTS = ("RGBValidationSet", "RGBValidationPass")

__all__ = [
    *_API_EXPORTS,
    *_WEIGHTS_EXPORTS,
    *_VALIDATION_SET_EXPORTS,
    *_RGB_VALIDATION_EXPORTS,
    *_VALIDATION_EXPORTS,
    *_CALIBRATION_EXPORTS,
]

if TYPE_CHECKING:  # pragma: no cover - static import surface for type checkers
    from .calibration import (  # noqa: F401
        get_sample_intrinsics,
        get_sample_pointcloud_to_camera_extrinsics,
    )
    from .validation import (  # noqa: F401
        BENCHMARK_DEPTH_BIN_NAMES,
        VALIDATION_ALIGNMENT_MODES,
        DepthBenchmarkEvaluation,
        DepthSampleEvaluation,
        DepthValidationAggregator,
        DepthValidationPass,
        DepthValidationSet,
        build_validation_gt_dataset,
        evaluate_dense_depth_sample,
        evaluate_sparse_depth_sample,
        summarize_reduced_state,
    )


def __getattr__(name: str):
    if name in _API_EXPORTS:
        from . import api

        return getattr(api, name)
    if name in _WEIGHTS_EXPORTS:
        from . import weights

        return getattr(weights, name)
    if name in _VALIDATION_SET_EXPORTS:
        from . import validation_set

        return getattr(validation_set, name)
    if name in _RGB_VALIDATION_EXPORTS:
        from . import rgb_validation_set

        return getattr(rgb_validation_set, name)
    if name in _VALIDATION_EXPORTS:
        from . import validation

        return getattr(validation, name)
    if name in _CALIBRATION_EXPORTS:
        from . import calibration

        return getattr(calibration, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
