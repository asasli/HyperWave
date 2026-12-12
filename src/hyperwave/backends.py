"""Array backend helpers for optional NumPy/CuPy execution."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import kv as scipy_kv
from scipy.special import kve as scipy_kve

try:
    import cupy as cp
except Exception:  # pragma: no cover - depends on optional runtime
    cp = None

try:
    from cupyx.scipy import special as cupyx_special
except Exception:  # pragma: no cover - depends on optional runtime
    cupyx_special = None


def gpu_backend_available() -> bool:
    """Return ``True`` when CuPy is installed and can see a CUDA device."""
    if cp is None:
        return False

    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@dataclass(frozen=True)
class ArrayBackend:
    """Small adapter around NumPy or CuPy."""

    xp: Any
    name: str
    use_gpu: bool

    def asarray(self, data: Any, dtype: Any | None = None) -> Any:
        if self.use_gpu and cp is not None:
            if isinstance(data, cp.ndarray):
                return cp.asarray(data, dtype=dtype)
            if hasattr(data, "__dlpack__") and hasattr(data, "__dlpack_device__"):
                try:
                    dev_type, _ = data.__dlpack_device__()
                except Exception:
                    dev_type = None
                # DLPack device type 2 == kDLCUDA: zero-copy GPU handoff
                # (e.g. JAX GPU arrays from RippleWaveform -> CuPy).
                if dev_type == 2:
                    arr = cp.from_dlpack(data)
                    if dtype is not None and arr.dtype != cp.dtype(dtype):
                        return arr.astype(dtype, copy=False)
                    return arr
                return cp.asarray(np.asarray(data), dtype=dtype)
        return self.xp.asarray(data, dtype=dtype)

    def array(self, data: Any, dtype: Any | None = None) -> Any:
        return self.xp.array(data, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: Any = float) -> Any:
        return self.xp.zeros(shape, dtype=dtype)

    def to_numpy(self, data: Any) -> np.ndarray:
        if self.use_gpu and cp is not None and isinstance(data, cp.ndarray):
            return cp.asnumpy(data)
        return np.asarray(data)

    def kv(self, order: float, values: Any) -> Any:
        if self.use_gpu and cupyx_special is not None and hasattr(cupyx_special, "kv"):
            return cupyx_special.kv(order, values)
        return self.asarray(scipy_kv(order, self.to_numpy(values)))

    def kve(self, order: float, values: Any) -> Any:
        if self.use_gpu and cupyx_special is not None and hasattr(cupyx_special, "kve"):
            return cupyx_special.kve(order, values)
        return self.asarray(scipy_kve(order, self.to_numpy(values)))

    def log_kve(self, order: float, values: Any) -> Any:
        """Overflow-safe ``log(K_v(x) * exp(x))`` for ``x > 0``.

        Uses the exact closed form for ``order == 1.5`` (bivariate complex-bin
        MVH), ``log(kve(v, x))`` below the Hankel switch threshold, and a
        3-term Hankel asymptotic series for large ``x`` so the Gaussian limit
        ``alpha * delta -> inf`` never overflows or returns ``NaN``.
        """
        xp = self.xp
        x = self.asarray(values, dtype=float)
        lam = float(order)
        pos = x > 0.0
        x_safe = xp.where(pos, x, 1.0)
        if abs(lam - 1.5) < 1e-12:
            val = 0.5 * xp.log(np.pi / (2.0 * x_safe)) + xp.log1p(1.0 / x_safe)
            return xp.where(pos, val, np.nan)
        mu = 4.0 * lam * lam
        x_thresh = max(1e6, min(1e8, 10.0 * mu))
        small_mask = pos & (x < x_thresh)
        large_mask = pos & (x >= x_thresh)
        out = xp.full(x.shape, np.nan, dtype=float)
        if bool(xp.any(small_mask)):
            xs = xp.where(small_mask, x, 1.0)
            out = xp.where(small_mask, xp.log(self.kve(lam, xs)), out)
        if bool(xp.any(large_mask)):
            xl = xp.where(large_mask, x, x_thresh)
            z = 8.0 * xl
            s = (
                (mu - 1.0) / z
                + (mu - 1.0) * (mu - 9.0) / (2.0 * z * z)
                + (mu - 1.0) * (mu - 9.0) * (mu - 25.0) / (6.0 * z * z * z)
            )
            out = xp.where(large_mask, 0.5 * xp.log(np.pi / (2.0 * xl)) + xp.log1p(s), out)
        return out

    def log_kv(self, order: float, values: Any) -> Any:
        """Stable ``log(K_v(x))`` using the exponentially scaled Bessel function."""
        x = self.asarray(values, dtype=float)
        return self.log_kve(order, x) - x


def get_array_backend(gpu: bool = False) -> ArrayBackend:
    """
    Return the requested array backend.

    When ``gpu=True`` but CuPy/CUDA is not available, the backend falls back to
    NumPy and emits a warning instead of failing at import time.
    """
    if gpu:
        if gpu_backend_available():
            return ArrayBackend(xp=cp, name="cupy", use_gpu=True)

        warnings.warn(
            "GPU backend requested, but CuPy/CUDA is unavailable. Falling back to NumPy.",
            RuntimeWarning,
            stacklevel=2,
        )

    return ArrayBackend(xp=np, name="numpy", use_gpu=False)
