"""Composable core and domain-specific evaluation metric sets.

The evaluator's established metrics form the always-enabled ``core`` set.
Domains add narrowly scoped metrics without changing that baseline.  Keeping
selection here prevents the CLI and evaluation loop from accumulating
domain-specific conditionals as new domains are introduced.

Domains come from one registry (:func:`metric_set_registry`): the shipped
ones (:data:`BUILTIN_METRIC_SETS`) and the ones other packages install through
the suite's extension protocol, entry-point group ``euler.metric_sets``::

    [project.entry-points."euler.metric_sets"]
    underwater = "my_lab.euler:UNDERWATER"   # a MetricSet named "underwater"

The entry-point name is the domain (``--domain underwater``); the value is a
:class:`MetricSet` or a zero-argument callable returning one. Both kinds go
through the same registration (:func:`metric_set_problems`); a shipped domain
cannot be redefined (``shadows_builtin``), two packages offering one domain
load neither (``conflict``), and every rejection is kept in
``metric_set_registry().problems`` and named by ``--domain`` when selected.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .metrics.fade import compute_fade
from .metrics.hautiere import load_hautiere
from .metrics.learned_iqa import load_clipiqa, load_musiq
from .metrics.niqe import compute_niqe


@dataclass(frozen=True)
class NoReferenceRGBMetric:
    """A scalar RGB metric that scores a prediction without ground truth.

    Give exactly one of ``compute``, a stateless per-image function, or
    ``load``, which is called once per evaluation with the torch device and
    returns the per-image function (a network with its weights on that
    device, say). ``requires`` lists optional packages, by a name that is both
    their distribution and their import name, that the metric needs, so a
    missing one is reported before evaluation starts. ``min_value`` and
    ``max_value`` are hard bounds of the score, when it has them.
    """

    name: str
    display_name: str
    is_higher_better: bool
    compute: Callable[[np.ndarray], float] | None = None
    load: Callable[[str], Callable[[np.ndarray], float]] | None = None
    requires: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None

    def __post_init__(self) -> None:
        if (self.compute is None) == (self.load is None):
            raise ValueError(
                f"Metric {self.name!r} needs exactly one of 'compute' or 'load'"
            )

    def bind(self, device: str) -> Callable[[np.ndarray], float]:
        """Return the per-image scorer for one evaluation on ``device``."""
        if self.load is not None:
            return self.load(device)
        return self.compute


@dataclass(frozen=True)
class MetricOutput:
    """One scalar reported by a multi-output metric."""

    name: str
    display_name: str
    is_higher_better: bool
    min_value: float | None = None
    max_value: float | None = None
    scale: str | None = None


@dataclass(frozen=True)
class InputReferenceRGBMetric:
    """Scalars that score a prediction against the degraded input it restores.

    They need ``gt.input_rgb`` and are not computed without it. ``load`` is
    called once per evaluation with the torch device and returns a function
    of ``(prediction, input)``, both ``(H, W, 3)`` RGB on one pixel grid, that
    returns a value for every name in ``outputs``.
    """

    name: str
    outputs: tuple[MetricOutput, ...]
    load: Callable[
        [str], Callable[[np.ndarray, np.ndarray], Mapping[str, float]]
    ]

    def bind(
        self, device: str
    ) -> Callable[[np.ndarray, np.ndarray], Mapping[str, float]]:
        """Return the per-image scorer for one evaluation on ``device``."""
        return self.load(device)


@dataclass(frozen=True)
class MetricSet:
    """Metrics contributed by a named core or domain set.

    ``rgb_no_reference`` metrics score the prediction alone and
    ``rgb_input_reference`` metrics score it against ``gt.input_rgb``.
    ``extra`` is the pip extra of the providing distribution (euler-eval for
    a shipped set) that installs the optional packages its metrics require.
    """

    name: str
    category: str | None = None
    rgb_no_reference: tuple[NoReferenceRGBMetric, ...] = ()
    rgb_input_reference: tuple[InputReferenceRGBMetric, ...] = ()
    extra: str | None = None
    #: A registered vocabulary (euler-metric-naming, ``euler.vocabularies``)
    #: whose metric terms define this set's metrics in the protocol block;
    #: without one they get definitions derived from their descriptions.
    vocabulary: str | None = None
    #: Who registered the set: ``{"kind": "builtin" | "entry_point",
    #: "distribution", "version", ...}``; set by the registry.
    provider: Mapping[str, Any] | None = field(default=None, compare=False)

    def describe(self) -> dict[str, Any]:
        """Plain data for reports (``evaluator_capability_report``)."""
        return {
            "name": self.name,
            "category": self.category,
            "rgb_no_reference": [
                {
                    "name": metric.name,
                    "display_name": metric.display_name,
                    "higher_is_better": metric.is_higher_better,
                    "requires": list(metric.requires),
                }
                for metric in self.rgb_no_reference
            ],
            "rgb_input_reference": [
                {
                    "name": metric.name,
                    "outputs": [
                        {
                            "name": output.name,
                            "display_name": output.display_name,
                            "higher_is_better": output.is_higher_better,
                        }
                        for output in metric.outputs
                    ],
                }
                for metric in self.rgb_input_reference
            ],
            "extra": self.extra,
            "vocabulary": self.vocabulary,
            "provider": dict(self.provider) if self.provider is not None else None,
        }


CORE_METRIC_SET = MetricSet(name="core")

DEHAZING_METRIC_SET = MetricSet(
    name="dehazing",
    category="dehazing",
    rgb_no_reference=(
        NoReferenceRGBMetric(
            name="niqe",
            display_name="NIQE",
            compute=compute_niqe,
            is_higher_better=False,
        ),
        NoReferenceRGBMetric(
            name="fade",
            display_name="FADE",
            compute=compute_fade,
            is_higher_better=False,
        ),
        NoReferenceRGBMetric(
            name="musiq",
            display_name="MUSIQ",
            load=load_musiq,
            requires=("pyiqa",),
            is_higher_better=True,
        ),
        NoReferenceRGBMetric(
            name="clipiqa",
            display_name="CLIP-IQA",
            load=load_clipiqa,
            requires=("pyiqa",),
            is_higher_better=True,
            min_value=0.0,
            max_value=1.0,
        ),
    ),
    rgb_input_reference=(
        InputReferenceRGBMetric(
            name="hautiere",
            outputs=(
                MetricOutput(
                    name="hautiere_e",
                    display_name="Hautière e",
                    is_higher_better=True,
                ),
                MetricOutput(
                    name="hautiere_r",
                    display_name="Hautière r̄",
                    is_higher_better=True,
                    min_value=0.0,
                ),
                MetricOutput(
                    name="hautiere_sigma",
                    display_name="Hautière σ",
                    is_higher_better=False,
                    min_value=0.0,
                    max_value=100.0,
                    scale="percentage",
                ),
            ),
            load=load_hautiere,
        ),
    ),
    extra="dehazing",
)

#: The domains euler-eval ships. They are registered exactly like installed
#: ones (:func:`metric_set_registry`), first, so none can be redefined.
BUILTIN_METRIC_SETS: tuple[MetricSet, ...] = (DEHAZING_METRIC_SET,)

#: The extension-point group installed metric sets are declared in.
METRIC_SETS_GROUP = "euler.metric_sets"

#: Problem code (next to the protocol's ``conflict``, ``load_failed``,
#: ``invalid``, ``api_version``) of an installed set reusing a shipped name.
SHADOWS_BUILTIN = "shadows_builtin"

_METRIC_NAME = re.compile(r"^[a-z0-9_]+$")


def _metric_names(metric_set: MetricSet) -> list[str]:
    names = [metric.name for metric in metric_set.rgb_no_reference]
    for metric in metric_set.rgb_input_reference:
        names.extend(output.name for output in metric.outputs)
    return names


def metric_set_problems(metric_set: Any, name: str) -> list[str]:
    """Why *metric_set* cannot be registered as domain *name* (empty: it can)."""
    if not isinstance(metric_set, MetricSet):
        return [
            "a metric set must be a euler_eval.metric_sets.MetricSet (or a "
            f"zero-argument callable returning one), not {type(metric_set).__name__}"
        ]
    problems = []
    if metric_set.name != name:
        problems.append(
            f"the set is named {metric_set.name!r} but registered as {name!r}; "
            "name the entry point after the domain"
        )
    if name == CORE_METRIC_SET.name:
        problems.append("'core' is the always-enabled set, not a domain")
    if not _METRIC_NAME.match(name):
        problems.append("a domain name is lower-case letters, digits and '_'")
    if metric_set.category is not None and not _METRIC_NAME.match(metric_set.category):
        problems.append("the category is a metric-name segment: [a-z0-9_]+")
    names = _metric_names(metric_set)
    if not names:
        problems.append("the set contributes no metrics")
    for metric_name in names:
        if not _METRIC_NAME.match(metric_name):
            problems.append(f"metric name {metric_name!r} is not a [a-z0-9_]+ segment")
    duplicates = sorted({item for item in names if names.count(item) > 1})
    if duplicates:
        problems.append(f"metric names repeat: {', '.join(duplicates)}")
    for metric in metric_set.rgb_no_reference:
        if not isinstance(metric, NoReferenceRGBMetric):
            problems.append("rgb_no_reference holds NoReferenceRGBMetric entries only")
    for metric in metric_set.rgb_input_reference:
        if not isinstance(metric, InputReferenceRGBMetric):
            problems.append("rgb_input_reference holds InputReferenceRGBMetric entries only")
    if metric_set.vocabulary is not None:
        problems.extend(_vocabulary_problems(metric_set.vocabulary, names))
    return problems


def _vocabulary_problems(vocabulary_id: str, names: list[str]) -> list[str]:
    from euler_metric_naming.contract import load_vocabulary

    try:
        vocabulary = load_vocabulary(vocabulary_id)
    except KeyError as exc:
        return [f"vocabulary {vocabulary_id!r} is not usable: {exc}"]
    undefined = [name for name in names if name not in vocabulary.metrics]
    if undefined:
        return [
            f"vocabulary {vocabulary.tag} defines no metric {', '.join(undefined)}"
        ]
    return []


@dataclass(frozen=True)
class MetricSetRegistry:
    """Every domain metric set of this environment, and what was rejected."""

    metric_sets: Mapping[str, MetricSet]
    problems: tuple = ()

    def problem(self, name: str):
        return next((item for item in self.problems if item.name == name), None)


def _register(
    registry: dict, name: str, value: Any, provider: Mapping[str, Any]
) -> MetricSet:
    """The one registration path, for shipped and installed metric sets alike."""
    if callable(value) and not isinstance(value, MetricSet):
        value = value()
    problems = metric_set_problems(value, name)
    if problems:
        raise ValueError("; ".join(problems))
    if name in registry:
        raise ValueError(f"domain {name!r} is already registered")
    metric_set = replace(value, provider=dict(provider))
    registry[name] = metric_set
    return metric_set


def _package_version() -> str:
    try:
        return importlib.metadata.version("euler-eval")
    except importlib.metadata.PackageNotFoundError:
        return "0+unknown"


@lru_cache(maxsize=1)
def _registry() -> MetricSetRegistry:
    from euler_dataset_contract.extensions import (
        ExtensionError,
        ExtensionProblem,
        load_extensions,
        strict_mode,
    )

    registry: dict[str, MetricSet] = {}
    builtin = {"kind": "builtin", "distribution": "euler-eval", "version": _package_version()}
    for metric_set in BUILTIN_METRIC_SETS:
        # A shipped set that breaks a rule is a bug of euler-eval: raise.
        _register(registry, metric_set.name, metric_set, builtin)
    builtin_names = set(registry)

    result = load_extensions(METRIC_SETS_GROUP, strict=False)
    problems = list(result.problems)
    for item in result.loaded:
        ext = item.extension
        who = ext.distribution or "an unknown package"
        if ext.name in builtin_names:
            problems.append(
                ExtensionProblem(
                    METRIC_SETS_GROUP,
                    ext.name,
                    SHADOWS_BUILTIN,
                    f"{who} provides metric set {ext.name!r}, which euler-eval ships; "
                    "a shipped domain cannot be redefined, so it was not loaded. "
                    "Give your domain a name of its own.",
                    (ext.distribution,),
                )
            )
            continue
        provider = {
            "kind": "entry_point",
            "name": ext.name,
            "target": ext.target,
            "distribution": ext.distribution,
            "version": ext.version,
        }
        try:
            _register(registry, ext.name, item.value, provider)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            problems.append(
                ExtensionProblem(
                    METRIC_SETS_GROUP,
                    ext.name,
                    "invalid",
                    f"{who} provides an invalid metric set {ext.name!r}: {exc}",
                    (ext.distribution,),
                )
            )
    if strict_mode() and problems:
        raise ExtensionError("; ".join(problem.message for problem in problems))
    return MetricSetRegistry(dict(sorted(registry.items())), tuple(problems))


def metric_set_registry() -> MetricSetRegistry:
    """The domain metric sets of this environment (built once per process)."""
    return _registry()


def reload_metric_sets() -> MetricSetRegistry:
    """Forget the registry, so the next lookup re-reads installed metric sets."""
    _registry.cache_clear()
    return _registry()


def available_domains() -> tuple[str, ...]:
    """Return domain names accepted by the CLI in stable order."""
    return tuple(metric_set_registry().metric_sets)


def resolve_metric_sets(
    domains: Iterable[str] | str | None = None,
) -> tuple[MetricSet, ...]:
    """Resolve additive metric sets, always placing ``core`` first.

    Repeated domains are de-duplicated while preserving their first occurrence.
    Unknown names raise a user-facing error (naming why an installed set was
    rejected) rather than silently selecting no metrics; so do two selected
    domains that would report the same metric name.
    """
    if domains is None:
        requested: tuple[str, ...] = ()
    elif isinstance(domains, str):
        requested = (domains,)
    else:
        requested = tuple(domains)

    registry = metric_set_registry()
    resolved = [CORE_METRIC_SET]
    seen: set[str] = set()
    owners: dict[str, str] = {}
    for name in requested:
        if name in seen:
            continue
        metric_set = registry.metric_sets.get(name)
        if metric_set is None:
            problem = registry.problem(name)
            if problem is not None:
                raise ValueError(
                    f"Evaluation domain {name!r} is not available: {problem.message}"
                )
            choices = ", ".join(available_domains()) or "none"
            raise ValueError(
                f"Unknown evaluation domain {name!r}. Available domains: {choices}."
            )
        for metric_name in _metric_names(metric_set):
            if metric_name in owners:
                raise ValueError(
                    f"Domains {owners[metric_name]!r} and {name!r} both report "
                    f"{metric_name!r}; select one of them."
                )
            owners[metric_name] = name
        resolved.append(metric_set)
        seen.add(name)
    return tuple(resolved)


def selected_domain_categories(domains: Iterable[str] | str | None) -> tuple[str, ...]:
    """Return result categories contributed by the selected domains."""
    return tuple(
        metric_set.category
        for metric_set in resolve_metric_sets(domains)
        if metric_set.category is not None
    )


def _required_packages(metric_sets: Iterable[MetricSet]) -> list[str]:
    return sorted(
        {
            package
            for metric_set in metric_sets
            for metric in metric_set.rgb_no_reference
            for package in metric.requires
        }
    )


def check_metric_set_requirements(metric_sets: Iterable[MetricSet]) -> None:
    """Fail before any work when a selected metric needs a missing package.

    Raises:
        ValueError: Naming the domain, its metrics, the missing package and
            how to install it.
    """
    problems = []
    for metric_set in metric_sets:
        missing: dict[str, list[str]] = {}
        for metric in metric_set.rgb_no_reference:
            for package in metric.requires:
                if importlib.util.find_spec(package) is None:
                    missing.setdefault(package, []).append(metric.display_name)
        for package, metric_names in missing.items():
            distribution = (metric_set.provider or {}).get("distribution") or "euler-eval"
            install = (
                f'pip install "{distribution}[{metric_set.extra}]"'
                if metric_set.extra
                else f"pip install {package}"
            )
            problems.append(
                f"--domain {metric_set.name} needs the '{package}' package for "
                f"{', '.join(metric_names)}, but it is not installed. "
                f"Install it with `{install}`."
            )
    if problems:
        raise ValueError(" ".join(problems))


def metric_set_package_versions(
    metric_sets: Iterable[MetricSet],
) -> dict[str, str | None]:
    """Return installed versions of the optional packages the sets use."""
    versions: dict[str, str | None] = {}
    for package in _required_packages(metric_sets):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions
