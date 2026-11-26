"""RGB validation sets: in-training restoration validation as contract-v2 evaluations.

The ``rgb.restoration`` counterpart of
:class:`~euler_eval.validation_set.DepthValidationSet`. A set declares the
evaluation once (the metricSet and protocol the CLI writes for the same
``gt.rgb``) and scores each validation pass in memory with the CLI's own
per-image metric code: PSNR and SSIM (``compute_rgb_psnr`` /
``compute_rgb_ssim``, the CLI's path on a CPU), averaged over the images
exactly as the CLI averages them. A pass compared with the CLI's
``eval.json`` of the same predictions reads ``same protocol``.

The learned and dataset-level metrics (LPIPS, FID/KID) and the domain metric
sets are not computed in the loop: they need weights and whole populations.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Optional, Union

import numpy as np

from .config_paths import parse_modality_path
from .data import (
    SourceGrid,
    _crop_origin,
    _modality,
    align_to_prediction,
    classify_spatial_alignment,
    to_numpy_rgb,
)
from .evaluators import _gt_resample, _SpatialTracker
from .metrics import compute_rgb_psnr, compute_rgb_ssim
from .modalities import TASKS
from .naming import EvalNamespace
from .protocol import (
    POLICIES,
    RGB_DEPTH_BIN_EDGES_M,
    protocol_block,
    read_references,
    reference_input,
    sky_gt_parameters,
    spatial_parameters,
)
from .validation_set import _KEY_RE, PER_ITEM_DEFAULT_LIMIT, DepthValidationSet, _finite

__all__ = ["RGB_VALIDATION_METRICS", "RGBValidationPass", "RGBValidationSet"]

#: The metrics a pass scores, as the CLI names them under ``rgb.eval``.
RGB_VALIDATION_METRICS = ("psnr", "ssim")
_PREFIX = "rgb.eval.image_quality"
#: Keys a pass records (resolved while scoring) and the set only describes.
_PASS_PARAMETERS = ("spatial.method", "spatial.uniform", "spatial.gt_resample")
_OBSERVATIONS = ("domain.grid",)
_AXIS_ROLES = {"category": "family", "bin": ("stratum", "depth.gt_range")}


def _none_if_nan(value: Any) -> Optional[float]:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


class RGBValidationSet:
    """An RGB restoration validation set: the clear GT, the settings and the items.

    Args:
        key: The set's key (``[a-z0-9][a-z0-9_-]{0,63}``).
        rgb_path: The clear GT images (euler-loading path, inline
            ``:split#scope=`` selectors allowed): the CLI's ``gt.rgb``.
        split: Split for a path without an inline one.
        dataset: The GT-only dataset to score (its GT modality named
            ``"rgb"``); default: one built from *rgb_path*.
        indices: Dataset indices the set evaluates (default: all).
        label: A human-readable label of the set document.
        spatial_alignment: ``auto``, ``crop``, ``resize`` or a recorded source
            grid: how a prediction at another resolution meets the GT (the
            GT goes onto the prediction's grid, as in the CLI).
        per_item: Write per-item values with every pass (default: sets of at
            most :data:`~euler_eval.validation_set.PER_ITEM_DEFAULT_LIMIT` items).
        transforms: Loader transforms for the default dataset.
    """

    def __init__(
        self,
        key: str,
        *,
        rgb_path: str,
        split: Optional[str] = None,
        dataset: Any = None,
        indices: Optional[Sequence[int]] = None,
        label: Optional[str] = None,
        spatial_alignment: Union[str, Mapping[str, Any], SourceGrid] = "auto",
        per_item: Optional[bool] = None,
        transforms: Optional[list[Callable[[dict], dict]]] = None,
    ) -> None:
        if not (isinstance(key, str) and _KEY_RE.match(key)):
            raise ValueError("a validation set key must match [a-z0-9][a-z0-9_-]{0,63}")
        if not rgb_path:
            raise ValueError("an RGB validation set needs rgb_path (the clear GT)")
        self.key = key
        self.label = label
        if isinstance(spatial_alignment, Mapping):
            spatial_alignment = SourceGrid.from_value(spatial_alignment)
        self.spatial_alignment = spatial_alignment
        self._path = rgb_path
        self._split = split
        if dataset is None:
            from euler_loading import MultiModalDataset

            fallback = None if split is None or parse_modality_path(rgb_path).split else split
            dataset = MultiModalDataset(
                modalities={"rgb": _modality(path=rgb_path, modality_key="rgb", split=fallback)},
                transforms=transforms,
            )
        self.dataset = dataset
        self.gt_modality = "rgb"
        self.indices = list(range(len(dataset))) if indices is None else [int(i) for i in indices]
        self.item_ids = [self._index_item_id(index) for index in self.indices]
        if len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("the selected items have duplicate item ids")
        self.per_item = (
            len(self.item_ids) <= PER_ITEM_DEFAULT_LIMIT if per_item is None else bool(per_item)
        )
        self.references = read_references(
            self.dataset, [reference_input("gt", "rgb", rgb_path, split, "rgb")]
        )
        self.task = TASKS["rgb.restoration"]
        self.namespace = self.task.namespace
        self._document: Optional[dict] = None

    # -- items ------------------------------------------------------------------------------

    def _index_item_id(self, index: int) -> str:
        lookup = getattr(self.dataset, "sample_full_id", None)
        if callable(lookup):
            from .validation_set import _item_id, _nfc

            parts = [part for part in str(lookup(index)).strip("/").split("/") if part]
            if parts:
                return _nfc(_item_id(parts[:-1], parts[-1]))
        return DepthValidationSet.sample_item_id(self.dataset[index])

    sample_item_id = staticmethod(DepthValidationSet.sample_item_id)

    def gt_sample(self, sample: Mapping[str, Any]) -> Mapping[str, Any]:
        """This set's own sample (its GT as loaded) of the item *sample* names (``id``, ``full_id``)."""
        from .validation_set import _gt_sample

        return _gt_sample(self, sample)

    # -- the set document --------------------------------------------------------------------

    def metric_set(self) -> dict:
        """The metricSet envelope of the set (the CLI's ``rgb.eval`` declarations)."""
        from .cli import _get_version, _rgb_eval_axes, _rgb_eval_descriptions
        from .metric_sets import resolve_metric_sets

        namespace = EvalNamespace(
            producer="euler-eval",
            producer_version=_get_version(),
            modalities=("rgb",),
            axes=_rgb_eval_axes(full_reference=True),
            descriptions=_rgb_eval_descriptions(tuple(resolve_metric_sets([]))),
        )
        envelope = namespace.metric_set_envelope(
            "rgb", metadata={"validation_set": self.key}
        )
        envelope["metricNamespace"] = self.namespace
        return envelope

    def _spatial_policy(self) -> str:
        if isinstance(self.spatial_alignment, SourceGrid):
            return "source_grid"
        return str(self.spatial_alignment)

    def parameters(self) -> dict:
        """The configured parameters: the CLI's for ``gt.rgb`` alone, with its defaults."""
        parameters = {
            **sky_gt_parameters(mask_sky=False, missing_policy=None),
            **spatial_parameters(
                self._spatial_policy(),
                {},
                **{
                    "spatial.resize_target": "prediction_grid",
                    "spatial.mask_resample": POLICIES["spatial.mask_resample"],
                },
            ),
            "rgb.fid.backend": "builtin",
            "rgb.input.alignment": None,
            "rgb.input.alignment_policy": POLICIES["rgb.input.alignment_policy"],
            "rgb.depth_bins.policy": POLICIES["rgb.depth_bins.policy"],
            "rgb.depth_bins.edges_m": list(RGB_DEPTH_BIN_EDGES_M),
            "depth.benchmark.range_m": None,
            "depth.invalid.policy": POLICIES["depth.invalid.policy"],
        }
        for key in _PASS_PARAMETERS:
            parameters.pop(key, None)
        return parameters

    def _names(self) -> list[str]:
        return [f"{_PREFIX}.{metric}" for metric in RGB_VALIDATION_METRICS]

    def declaration(self) -> dict:
        """The set document (``validation/<key>/set.json``) of euler-train."""
        if self._document is None:
            names = self._names()
            protocol = protocol_block(
                task=self.task.id,
                metric_set=self.metric_set(),
                references=self.references,
                parameters=self.parameters(),
                described=(*_PASS_PARAMETERS, *_OBSERVATIONS),
                ids=self.item_ids,
                accounting={"reference": len(self.dataset), "paired": len(self.item_ids)},
                axis_roles=_AXIS_ROLES,
                aggregate_names=names,
                per_item_names=names,
            )
            document: dict = {
                "kind": "euler.validation_set",
                "schemaVersion": "1.0",
                "key": self.key,
            }
            if self.label is not None:
                document["label"] = self.label
            document["metricSet"] = self.metric_set()
            document["protocol"] = protocol
            self._document = document
        return copy.deepcopy(self._document)

    def new_pass(self) -> "RGBValidationPass":
        """An empty pass: :meth:`RGBValidationPass.add` each sample, then ``record()``."""
        return RGBValidationPass(self)


class RGBValidationPass:
    """One validation pass of an :class:`RGBValidationSet`."""

    def __init__(self, validation_set: RGBValidationSet) -> None:
        self._set = validation_set
        self._items: dict[str, dict] = {}
        self._order: list[str] = []
        self._first: Optional[dict] = None
        self._tracker = _SpatialTracker()

    def add(self, sample: Mapping[str, Any], prediction: Any) -> dict:
        """Score *prediction* against the clear GT of *sample*; return its per-item values.

        *sample* holds the GT as loaded (``sample["rgb"]``, ``(3, H, W)`` or
        ``(H, W, 3)`` in [0, 1]) and its ``id`` / ``full_id``. *prediction*
        is the model's image in [0, 1], in either layout, at any resolution:
        the GT goes onto its grid as the CLI puts it there.
        """
        vset = self._set
        item = vset.sample_item_id(sample)
        if item in self._items:
            raise ValueError(f"item {item!r} was already scored in this pass")
        gt = to_numpy_rgb(sample[vset.gt_modality])
        pred = to_numpy_rgb(prediction)
        policy = vset.spatial_alignment
        method = classify_spatial_alignment(*gt.shape[:2], *pred.shape[:2], mode=policy)
        origin = _crop_origin(method, policy, pred.shape[:2]) or (0, 0)
        self._tracker.add(method, gt.shape[:2], pred.shape[:2], origin)
        if self._first is None:
            self._first = {
                "method": method,
                "grid": [int(pred.shape[0]), int(pred.shape[1])],
                "gt_resample": _gt_resample(method, policy, gt.shape[:2], pred.shape[:2]),
            }
        if gt.shape[:2] != pred.shape[:2]:
            gt = align_to_prediction(gt, pred, spatial_alignment=policy)
        values = {
            "psnr": compute_rgb_psnr(pred, gt),
            "ssim": compute_rgb_ssim(pred, gt),
        }
        self._items[item] = {name: float(value) for name, value in values.items()}
        self._order.append(item)
        return {f"{_PREFIX}.{name}": _none_if_nan(value) for name, value in values.items()}

    # -- multi-process --------------------------------------------------------------------

    def state(self) -> dict:
        """A picklable / JSON-ready state to gather from other processes."""
        return copy.deepcopy(
            {
                "items": self._items,
                "order": self._order,
                "first": self._first,
                "uniform": self._tracker.uniform,
                "signature": self._tracker.first,
            }
        )

    def merge(self, state: Mapping[str, Any]) -> "RGBValidationPass":
        """Add another process's :meth:`state` of the same pass."""
        for item in state["order"]:
            if item in self._items:
                raise ValueError(f"item {item!r} was scored by two processes")
            self._items[item] = copy.deepcopy(state["items"][item])
            self._order.append(item)
        if self._first is None and state.get("first") is not None:
            self._first = copy.deepcopy(state["first"])
        signature = state.get("signature")
        if signature is not None:
            signature = tuple(tuple(p) if isinstance(p, list) else p for p in signature)
            if self._tracker.first is None:
                self._tracker.first = signature
            elif signature != self._tracker.first:
                self._tracker.uniform = False
        if not state.get("uniform", True):
            self._tracker.uniform = False
        return self

    # -- the record ------------------------------------------------------------------------

    def summary(self) -> dict[str, Optional[float]]:
        """The aggregates: the mean of each metric over the images where it is finite."""
        summary: dict[str, Optional[float]] = {}
        for metric in RGB_VALIDATION_METRICS:
            values = [
                item[metric] for item in self._items.values() if np.isfinite(item[metric])
            ]
            summary[f"{_PREFIX}.{metric}"] = float(np.mean(values)) if values else None
        return summary

    def record(
        self,
        *,
        step: int,
        epoch: Optional[int] = None,
        wall_time: Optional[float] = None,
        per_item: Optional[bool] = None,
    ) -> dict:
        """The pass record (``docs/training.md`` §3.3) for ``run.log_validation``."""
        if not self._items:
            raise ValueError("a pass needs at least one scored item")
        vset = self._set
        order = {item: index for index, item in enumerate(vset.item_ids)}
        added = {item: index for index, item in enumerate(self._order)}
        ids = sorted(self._items, key=lambda item: (order.get(item, len(order)), added[item]))
        metrics = {name: value for name, value in self.summary().items() if _finite(value) is not None}
        record: dict = {
            "step": int(step),
            "epoch": None if epoch is None else int(epoch),
            "wall_time": time.time() if wall_time is None else float(wall_time),
            "metrics": dict(sorted(metrics.items())),
        }
        if record["epoch"] is None:
            del record["epoch"]
        first = self._first or {}
        record["parameters"] = {
            "spatial.method": first.get("method", "none"),
            "spatial.uniform": self._tracker.uniform,
            "spatial.gt_resample": first.get("gt_resample", [1, 1]),
        }
        record["observations"] = (
            {"domain.grid": first["grid"]} if first.get("grid") is not None else {}
        )
        if ids != vset.item_ids:
            record["population"] = {"ids": list(ids)}
        if vset.per_item if per_item is None else per_item:
            record["per_item"] = {
                f"{_PREFIX}.{metric}": [_none_if_nan(self._items[item][metric]) for item in ids]
                for metric in RGB_VALIDATION_METRICS
            }
        return record
