"""Optional bridge helpers for JAX / ``ripplegw`` waveform acceleration."""

from __future__ import annotations

import importlib.util
import warnings
from dataclasses import dataclass
from typing import Any


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def ripple_available() -> bool:
    """Return ``True`` when both ``jax`` and ``ripplegw`` are importable."""
    return _module_available("jax") and _module_available("ripplegw")


def jax_gpu_available() -> bool:
    """Return ``True`` when JAX can see at least one GPU device."""
    if not _module_available("jax"):
        return False

    try:
        import jax
    except Exception:  # pragma: no cover - depends on optional runtime
        return False

    try:
        return len(jax.devices("gpu")) > 0
    except Exception:
        return False


@dataclass(frozen=True)
class RippleModules:
    """Lazy-imported JAX / ``ripplegw`` symbols used by HyperWave."""

    jax: Any
    jnp: Any
    ripplegw: Any


def require_ripple_modules(*, x64: bool = True) -> RippleModules:
    """Import JAX and ``ripplegw`` for :class:`~hyperwave.detectors.waveforms.RippleWaveform`.

    Parameters
    ----------
    x64 : bool, default True
        Enable 64-bit floating-point precision in JAX (``jax_enable_x64``).
        Double precision is strongly recommended for gravitational-wave phase
        accuracy and parity with ``lalsimulation``.

    Raises
    ------
    ImportError
        When ``jax`` or ``ripplegw`` is unavailable.
    """
    try:
        import jax
        if x64:
            jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import ripplegw
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise ImportError(
            "ripple waveform acceleration requires the optional 'jax' and "
            "'ripplegw' dependencies. Install with `pip install 'hyperwave[jax]'` "
            "(and for NVIDIA GPUs, `pip install 'jax[cuda12]'`)."
        ) from exc

    return RippleModules(jax=jax, jnp=jnp, ripplegw=ripplegw)


def resolve_jax_device(
    *,
    gpu: bool = False,
    device: Any = None,
    warn_fallback: bool = True,
):
    """Resolve the JAX device for ``ripplegw`` execution.

    Parameters
    ----------
    gpu : bool, default False
        Prefer a GPU device when available.
    device : str or jax.Device, optional
        Explicit device override: either a ``jax.Device`` instance or a string
        such as ``"cpu"``, ``"gpu"``, ``"cuda"``, ``"gpu:0"``, ``"cuda:1"``.
    warn_fallback : bool, default True
        Emit a :class:`RuntimeWarning` when ``gpu=True`` but no JAX GPU is
        available and execution falls back to CPU.
    """
    modules = require_ripple_modules(x64=False)
    jax = modules.jax

    if device is not None:
        if not isinstance(device, str):
            return device
        spec = device.strip().lower()
        platform, _, idx_str = spec.partition(":")
        if platform == "cuda":
            platform = "gpu"
        idx = int(idx_str) if idx_str else 0
        devs = jax.devices(platform)
        if not devs or idx >= len(devs):
            raise ValueError(
                f"Requested JAX device {device!r} is unavailable; "
                f"found {len(devs)} {platform!r} device(s)."
            )
        return devs[idx]

    if gpu:
        if jax_gpu_available():
            return jax.devices("gpu")[0]

        if warn_fallback:
            warnings.warn(
                "GPU acceleration requested for ripplegw, but no JAX GPU is "
                "available. Falling back to JAX CPU.",
                RuntimeWarning,
                stacklevel=2,
            )

    return jax.devices("cpu")[0]


__all__ = [
    "RippleModules",
    "jax_gpu_available",
    "require_ripple_modules",
    "resolve_jax_device",
    "ripple_available",
]
