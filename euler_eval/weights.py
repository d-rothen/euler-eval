"""Pretrained weights euler-eval's learned metrics load, and what to do offline.

LPIPS (AlexNet features) and FID/KID (Inception v3) load torchvision weights
on first use, which torch downloads into ``$TORCH_HOME/hub/checkpoints``.
Cluster nodes usually have no internet access, so the download fails deep in
an evaluation with a bare connection error. Here instead:

* :func:`configure_torch_home` derives ``TORCH_HOME`` from ``HF_HOME`` when only
  ``HF_HOME`` is set, exactly as ``euler-eval.init`` does, so the weights that
  command cached on a shared ``HF_HOME`` are found by the evaluation;
* :func:`pretrained` wraps the construction of a model with pretrained weights
  and turns a failed download into :class:`WeightsUnavailableError`, which
  says which weights are missing, where they were looked for, and that
  ``euler-eval.init`` caches them.
"""

from __future__ import annotations

import http.client
import os
import socket
import ssl
import urllib.error
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

INIT_COMMAND = "euler-eval.init"


class WeightsUnavailableError(RuntimeError):
    """Pretrained weights are not cached and cannot be downloaded (an offline node)."""


def configure_torch_home() -> tuple[Optional[Path], bool]:
    """Derive ``TORCH_HOME`` from ``HF_HOME`` when ``TORCH_HOME`` is unset.

    Returns ``(torch home or None, whether it was derived here)``. Idempotent:
    once derived, ``TORCH_HOME`` is set and later calls leave it alone.
    """
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        return Path(torch_home), False
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        return None, False
    derived = Path(hf_home) / "torch"
    os.environ["TORCH_HOME"] = str(derived)
    return derived, True


def weights_cache_dir() -> Path:
    """Where torch keeps downloaded weights (``$TORCH_HOME/hub/checkpoints``)."""
    configure_torch_home()
    import torch.hub

    return Path(torch.hub.get_dir()) / "checkpoints"


_NETWORK_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    ConnectionError,
    TimeoutError,
    socket.timeout,
    socket.gaierror,
    ssl.SSLError,
)


def _download_failure(exc: BaseException) -> Optional[BaseException]:
    """The network error behind *exc* (it or its causes), if any."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, _NETWORK_ERRORS):
            return current
        current = current.__cause__ or current.__context__
    return None


def offline_message(what: str, reason: object) -> str:
    """The sentence a newcomer acts on when *what* cannot be downloaded."""
    cache = weights_cache_dir()
    return (
        f"{what} are not in the weights cache ({cache}) and cannot be downloaded "
        f"here ({reason}). This node looks offline: run `{INIT_COMMAND}` once on a "
        "machine with internet access, with TORCH_HOME (or HF_HOME) on a "
        "filesystem this node shares, then set the same TORCH_HOME (or HF_HOME) "
        "for the evaluation."
    )


@contextmanager
def pretrained(what: str) -> Iterator[None]:
    """Build a model with pretrained *what* (e.g. ``"LPIPS's AlexNet weights"``).

    A failed download raises :class:`WeightsUnavailableError` naming
    ``euler-eval.init``; any other error passes through unchanged.
    """
    configure_torch_home()
    try:
        yield
    except WeightsUnavailableError:
        raise
    except Exception as exc:
        failure = _download_failure(exc)
        if failure is None:
            raise
        raise WeightsUnavailableError(offline_message(what, failure)) from exc


__all__ = [
    "INIT_COMMAND",
    "WeightsUnavailableError",
    "configure_torch_home",
    "offline_message",
    "pretrained",
    "weights_cache_dir",
]
