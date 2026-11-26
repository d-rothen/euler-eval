"""``evaluate()``: euler-eval from Python, writing only where it is told to.

The CLI (``euler-eval config.json``) and this function run the same code::

    from euler_eval import evaluate

    result = evaluate(
        {"gt": {"depth": {"path": "/data/ds:test#scope=depth"}},
         "datasets": [{"name": "my-model", "depth": {"path": "/preds/depth"}}]},
        "outputs/evaluations/my-model",
        task="depth.dense",              # check the config scores this task
        device="cpu", depth_alignment="none",
    )
    result.results["my-model"]["depth.eval"]    # .../preds/depth/.eval/eval.json

Where things are written:

* the results, as always, into each prediction dataset's ``.eval/`` folder
  (or a dataset's ``output_file``): that is where euler-view reads them;
* everything else into *output_dir*: the configuration evaluated
  (``config.json``, when it was given as a mapping) and the sanity-check
  report. Nothing is written into the current directory.

Errors are exceptions, never exits: :class:`ConfigError` before any work
(the configuration or an option is invalid), :class:`EvaluationError` when
runs of a config with ``experiments`` or ``splits`` failed, and whatever an
evaluation raises, such as :class:`~euler_eval.weights.WeightsUnavailableError`
on an offline node without cached weights.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from .cli import (
    ConfigError,
    _build_parser,
    _execute,
    _log_package_metadata,
    _parse,
    _resolve,
)
from .modalities import task as task_spec
from .weights import configure_torch_home

PathLike = Union[str, os.PathLike]

#: The file *output_dir* receives when the config is given as a mapping.
CONFIG_FILENAME = "config.json"


class EvaluationError(RuntimeError):
    """Runs of an evaluation failed (each failure was printed as it happened)."""

    def __init__(self, message: str, failed: Sequence[Optional[str]] = ()) -> None:
        super().__init__(message)
        self.failed = list(failed)


@dataclass(frozen=True)
class EvaluationResult:
    """What :func:`evaluate` wrote.

    Attributes:
        output_dir: The directory of the run's own files.
        config_path: The configuration evaluated.
        results: Dataset name -> metric namespace (``depth.eval``,
            ``rgb.eval``, ...) -> results file, of the run without
            experiments or splits; see :attr:`runs` for those.
        runs: Run label (``None``, an experiment, ``split_<s>/<experiment>``)
            -> its :attr:`results`.
        sanity_reports: The sanity-check reports in *output_dir*.
    """

    output_dir: Path
    config_path: Path
    results: dict[str, dict[str, Path]]
    runs: dict[Optional[str], dict[str, dict[str, Path]]] = field(default_factory=dict)
    sanity_reports: list[Path] = field(default_factory=list)


def _flag_arguments(parser: Any, options: Mapping[str, Any]) -> list[str]:
    """Keyword options (the CLI's argument names) as command-line flags."""
    actions = {
        action.dest: action
        for action in parser._actions  # noqa: SLF001 - our own parser
        if action.option_strings
    }
    reserved = {"config", "output_dir", "help"}
    flags: list[str] = []
    for name, value in options.items():
        if name in reserved or name not in actions:
            known = ", ".join(sorted(set(actions) - reserved))
            raise TypeError(f"evaluate() has no option {name!r}; options: {known}")
        action = actions[name]
        flag = action.option_strings[-1]
        kind = type(action).__name__
        if kind in ("_StoreTrueAction", "_StoreFalseAction"):
            if not isinstance(value, bool):
                raise TypeError(f"evaluate(): {name} is True or False, not {value!r}")
            if name == "distributions":  # one dest, two flags
                flags.append("--distributions" if value else "--no-distributions")
            elif value is (kind == "_StoreTrueAction"):
                flags.append(flag)
            continue
        if value is None:
            continue
        if kind == "_AppendAction":
            values = [value] if isinstance(value, str) else list(value)
            for item in values:
                flags.extend([flag, str(item)])
            continue
        if action.nargs not in (None, "?"):
            flags.extend([flag, *(str(item) for item in value)])
            continue
        flags.extend([flag, str(value)])
    return flags


def check_task(task: str, config: Mapping[str, Any]) -> None:
    """Raise :class:`ConfigError` unless *config* configures what *task* scores.

    The task's GT (``gt.<key>``) and a prediction (``datasets[].<key>``) must
    be set, as the ``evaluator_capability_report`` lists them per task.
    """
    try:
        spec = task_spec(task)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    gt = config.get("gt") if isinstance(config.get("gt"), Mapping) else {}
    if spec.gt not in gt:
        raise ConfigError(
            f"task {task} scores against gt.{spec.gt}, which the config does not set"
        )
    datasets = config.get("datasets") if isinstance(config.get("datasets"), list) else []
    if not any(isinstance(entry, Mapping) and spec.prediction in entry for entry in datasets):
        raise ConfigError(
            f"task {task} scores a datasets[].{spec.prediction} entry; the config has none"
        )


def evaluate(
    config: Union[Mapping[str, Any], PathLike],
    output_dir: PathLike,
    *,
    task: Optional[str] = None,
    args: Sequence[str] = (),
    **options: Any,
) -> EvaluationResult:
    """Evaluate predictions as ``euler-eval`` does, writing only into *output_dir*.

    Args:
        config: The euler-eval configuration: a mapping, or the path of a
            ``config.json``. A mapping is written to ``<output_dir>/config.json``
            first, so the evaluated configuration is kept with the run.
        output_dir: Directory of the run's own files (created if missing).
            Results go to each prediction dataset's ``.eval/`` folder.
        task: An euler-eval task id (``depth.dense``, ``rgb.restoration``,
            ...; the ``evaluator_capability_report`` lists them). When given,
            the config must configure what it scores (:func:`check_task`).
        args: Command-line flags, exactly as the CLI takes them
            (``["--depth-alignment", "none"]``).
        **options: The same flags by their argument names, e.g.
            ``device="cpu"``, ``batch_size=8``, ``domains=["dehazing"]``,
            ``mask_sky=True``, ``benchmark_depth_range=(0, 80)``.

    Returns:
        The :class:`EvaluationResult`: the results files written and the
        sanity-check reports.

    Raises:
        ConfigError: The configuration, an option or *task* does not fit;
            nothing was evaluated.
        EvaluationError: Runs of a config with ``experiments`` or ``splits``
            failed.
        WeightsUnavailableError: An offline node without the cached weights
            of a learned metric (run ``euler-eval.init`` where there is
            internet access).
    """
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(config, Mapping):
        config_path = output_dir / CONFIG_FILENAME
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    elif isinstance(config, (str, os.PathLike)):
        config_path = Path(config).expanduser().resolve()
        if not config_path.is_file():
            raise ConfigError(f"config file not found: {config_path}")
    else:
        raise TypeError(
            f"config must be a mapping or a path, not {type(config).__name__}"
        )

    parser = _build_parser()
    argv = [
        str(config_path),
        *[str(item) for item in args],
        *_flag_arguments(parser, options),
        "--output-dir",
        str(output_dir),
    ]
    parsed = _parse(parser, argv)
    configure_torch_home()
    loaded, runs = _resolve(parser, parsed, argv)
    if task is not None:
        check_task(task, loaded)

    written: dict = {}
    failed, unwritten = _execute(
        loaded, runs, package_metadata=_log_package_metadata(), written=written
    )
    if unwritten:
        raise EvaluationError("results bound for a zip archive could not be written")
    if failed:
        raise EvaluationError(
            f"{len(failed)} of {len(runs)} runs failed: "
            + ", ".join(str(label) for label in failed),
            failed,
        )
    as_paths = {
        label: {
            dataset: {namespace: Path(path) for namespace, path in files.items()}
            for dataset, files in by_dataset.items()
        }
        for label, by_dataset in written.items()
    }
    reports = sorted(output_dir.glob("sanity_check_report*.json"))
    return EvaluationResult(
        output_dir=output_dir,
        config_path=config_path,
        results=as_paths.get(None, {}),
        runs=as_paths,
        sanity_reports=reports,
    )


__all__ = [
    "CONFIG_FILENAME",
    "ConfigError",
    "EvaluationError",
    "EvaluationResult",
    "check_task",
    "evaluate",
]
