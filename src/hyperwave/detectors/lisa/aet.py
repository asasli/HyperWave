"""LISA A/E/T integration helpers built directly on ``lisaanalysistools``.

Imports ``lisatools`` eagerly at module load (no lazy wrappers) and adapts
``AnalysisContainer``, ``DataResidualArray``, and ``SensitivityMatrix``
(``AE1SensitivityMatrix`` / ``AET1SensitivityMatrix``) to both HyperWave's
frequency-domain (:class:`~hyperwave.likelihoods.GWLikelihoods`) and
time-domain (:class:`~hyperwave.likelihoods.TDGWLikelihoods`,
:class:`~hyperwave.likelihoods.TDLogLike`) likelihood pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from lisatools.analysiscontainer import AnalysisContainer
from lisatools.datacontainer import DataResidualArray
from lisatools.sensitivity import (
    AE1SensitivityMatrix,
    AET1SensitivityMatrix,
    SensitivityMatrix,
)

from ...likelihoods import GWLikelihoods, TDGWLikelihoods, TDLogLike
from ..whitening import ARWhitener, ToeplitzWhitener

AET_CHANNELS = ("A", "E", "T")
AE_CHANNELS = ("A", "E")


def lisatools_available() -> bool:
    """Return ``True`` (``lisatools`` is eagerly imported with this module)."""
    return True


def _as_host_numpy(array: Any, *, dtype: Any = None) -> np.ndarray:
    """Convert a NumPy or CuPy array-like to a host NumPy array."""
    if hasattr(array, "get"):
        array = array.get()
    return np.asarray(array, dtype=dtype)


def _get_attr(obj: Any, *names: str) -> Any:
    for name in names:
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return None


def _channels_first_2d(array: Any, nchannels: int, label: str) -> np.ndarray:
    arr = _as_host_numpy(array)

    if arr.ndim == 1:
        if nchannels != 1:
            raise ValueError(
                f"{label} is one-dimensional, but {nchannels} channels were requested."
            )
        return arr[None, :]

    if arr.ndim != 2:
        raise ValueError(f"{label} must be a 1D or 2D array, got shape {arr.shape}.")

    if arr.shape[0] == nchannels:
        return arr

    if arr.shape[1] == nchannels:
        return arr.T

    raise ValueError(
        f"Could not interpret {label} with shape {arr.shape} as {nchannels} channels."
    )


def _channels_first_3d(array: Any, nchannels: int, label: str) -> np.ndarray:
    arr = _as_host_numpy(array)
    if arr.ndim != 3:
        raise ValueError(f"{label} must be a 3D array, got shape {arr.shape}.")

    if arr.shape[:2] == (nchannels, nchannels):
        return arr

    if arr.shape[1:] == (nchannels, nchannels):
        return np.moveaxis(arr, 0, -1)

    raise ValueError(
        f"Could not interpret {label} with shape {arr.shape} as a channel covariance cube."
    )


def _extract_diagonal_noise(sensitivity: Any, nchannels: int) -> np.ndarray:
    raw = _get_attr(sensitivity, "sens_mat")
    if raw is None:
        raw = sensitivity

    arr = _as_host_numpy(raw, dtype=float)
    if arr.ndim <= 2:
        return _channels_first_2d(arr, nchannels=nchannels, label="sensitivity")

    matrix = _channels_first_3d(arr, nchannels=nchannels, label="sensitivity")
    offdiag = matrix.copy()
    inds = np.arange(nchannels)
    offdiag[inds, inds, :] = 0.0

    if not np.allclose(offdiag, 0.0):
        raise ValueError(
            "HyperWave's current LISA adapter only supports diagonal channel PSDs. "
            "Use A/E/T inputs or add full covariance support before using XYZ."
        )

    return np.diagonal(matrix, axis1=0, axis2=1).T


# --------------------------------------------------------------------------- #
# Direct lisatools container constructors
# --------------------------------------------------------------------------- #
def make_lisa_sensitivity(
    freqs: Sequence[float],
    channels: Sequence[str] = AE_CHANNELS,
    **sens_kwargs: Any,
) -> SensitivityMatrix:
    """Construct a ``lisatools`` TDI sensitivity matrix on ``freqs``.

    Maps ``("A", "E")`` to :class:`AE1SensitivityMatrix` and
    ``("A", "E", "T")`` to :class:`AET1SensitivityMatrix`.
    """
    f_arr = np.asarray(freqs, dtype=float)
    ch = tuple(str(c).upper() for c in channels)
    if ch == ("A", "E"):
        return AE1SensitivityMatrix(f_arr, **sens_kwargs)
    if ch == ("A", "E", "T"):
        return AET1SensitivityMatrix(f_arr, **sens_kwargs)
    raise ValueError(
        f"Unsupported LISA channel tuple {ch!r} for automatic lisatools sensitivity; "
        "expected ('A', 'E') or ('A', 'E', 'T'), or pass an explicit SensitivityMatrix."
    )


def make_lisa_data_container(
    data: Any,
    *,
    freqs: Sequence[float] | None = None,
    dt: float | None = None,
    t_arr: Sequence[float] | None = None,
) -> DataResidualArray:
    """Wrap a multi-channel array in a ``lisatools.DataResidualArray``."""
    if isinstance(data, DataResidualArray):
        return data
    arr = _as_host_numpy(data)
    if freqs is not None:
        return DataResidualArray(arr, f_arr=np.asarray(freqs, dtype=float))
    if dt is not None:
        return DataResidualArray(arr, dt=float(dt))
    if t_arr is not None:
        t = np.asarray(t_arr, dtype=float)
        return DataResidualArray(arr, dt=float(t[1] - t[0]))
    raise ValueError("Specify `freqs` (frequency domain) or `dt` / `t_arr` (time domain).")


def make_lisa_analysis_container(
    data: Any,
    sensitivity: Any | None = None,
    *,
    freqs: Sequence[float] | None = None,
    dt: float | None = None,
    channels: Sequence[str] = AE_CHANNELS,
    signal_gen: Any | None = None,
    **sens_kwargs: Any,
) -> AnalysisContainer:
    """Wrap data and sensitivity in a ``lisatools.AnalysisContainer``."""
    if isinstance(data, AnalysisContainer):
        return data
    data_res = make_lisa_data_container(data, freqs=freqs, dt=dt)
    if sensitivity is None:
        f_sens = _get_attr(data_res, "f_arr", "frequency_arr")
        if f_sens is None and freqs is not None:
            f_sens = np.asarray(freqs, dtype=float)
        if f_sens is None:
            raise ValueError(
                "Could not determine frequencies for sensitivity matrix; pass `sensitivity=` or `freqs=`."
            )
        sensitivity = make_lisa_sensitivity(f_sens, channels=channels, **sens_kwargs)
    elif not isinstance(sensitivity, SensitivityMatrix):
        f_sens = _get_attr(data_res, "f_arr", "frequency_arr")
        if f_sens is None and freqs is not None:
            f_sens = np.asarray(freqs, dtype=float)
        sensitivity = SensitivityMatrix(f_sens, _as_host_numpy(sensitivity, dtype=float))

    if signal_gen is not None:
        return AnalysisContainer(data_res, sensitivity, signal_gen=signal_gen)
    return AnalysisContainer(data_res, sensitivity)


# --------------------------------------------------------------------------- #
# Frequency-domain LISA bridge
# --------------------------------------------------------------------------- #
def prepare_lisa_aet_inputs(
    data: Any,
    sensitivity: Any | None = None,
    freqs: Sequence[float] | None = None,
    channels: Sequence[str] = AET_CHANNELS,
    **sens_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Convert ``lisatools`` containers (or raw arrays) into HyperWave FD inputs.

    Parameters
    ----------
    data
        A ``lisatools.analysiscontainer.AnalysisContainer``,
        ``lisatools.datacontainer.DataResidualArray``, or a raw array-like object.
    sensitivity
        A ``lisatools`` sensitivity matrix or raw PSD array. If omitted and
        ``data`` is an ``AnalysisContainer``, its ``sens_mat`` is used; if still
        omitted and ``channels`` is ``("A", "E")`` or ``("A", "E", "T")``,
        :func:`make_lisa_sensitivity` builds the corresponding ``lisatools``
        sensitivity matrix automatically.
    freqs
        Frequency array. If omitted, read from ``data`` or ``sensitivity``.
    channels
        Channel names, typically ``("A", "E")`` or ``("A", "E", "T")``.
    """
    channel_names = list(channels)
    nchannels = len(channel_names)

    if sensitivity is None:
        sensitivity = _get_attr(data, "sens_mat", "sensitivity_matrix")

    payload = _get_attr(data, "data_res_arr")
    if payload is None:
        payload = data
    if isinstance(payload, DataResidualArray):
        if freqs is None:
            freqs = _get_attr(payload, "f_arr", "frequency_arr")
        payload = _get_attr(payload, "data_res_arr")

    data_arr = _channels_first_2d(payload, nchannels=nchannels, label="data")

    if freqs is None:
        freqs = _get_attr(data, "f_arr", "frequency_arr")
    if freqs is None and sensitivity is not None:
        freqs = _get_attr(sensitivity, "frequency_arr", "f_arr")
    if freqs is None:
        raise ValueError("Could not determine the frequency array. Pass `freqs=` explicitly.")

    freq_arr = _as_host_numpy(freqs, dtype=float)
    if freq_arr.ndim != 1:
        raise ValueError(f"Expected a 1D frequency array, got shape {freq_arr.shape}.")

    if sensitivity is None:
        sensitivity = make_lisa_sensitivity(freq_arr, channels=channel_names, **sens_kwargs)

    noise_arr = _extract_diagonal_noise(sensitivity, nchannels=nchannels)

    if data_arr.shape[-1] != freq_arr.shape[0]:
        raise ValueError(
            f"Data shape {data_arr.shape} does not match frequency array length {freq_arr.shape[0]}."
        )
    if noise_arr.shape[-1] != freq_arr.shape[0]:
        raise ValueError(
            f"Sensitivity shape {noise_arr.shape} does not match frequency array length {freq_arr.shape[0]}."
        )

    return data_arr, freq_arr, noise_arr, channel_names


@dataclass
class LISAAETTemplate:
    """Adapter that makes a frequency-domain LISA signal model usable by HyperWave.

    The wrapped ``signal_model`` (single source) can return either a
    ``DataResidualArray``, a dict keyed by channel name, or a raw array of
    shape ``(nchannels, nfreq)``. Pass ``batch_signal_model`` to enable the
    vectorised ``make_injections_to_ifo_batch`` path.
    """

    parameters: Sequence[str]
    signal_model: Callable[..., Any]
    channels: Sequence[str] = AET_CHANNELS
    static_parameters: Mapping[str, Any] | None = None
    call_mode: str = "kwargs"
    batch_signal_model: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if self.batch_signal_model is None:
            self.make_injections_to_ifo_batch = None

    def _batch_parameter_arrays(self, thetas):
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        n = thetas.shape[0]
        params = {name: thetas[:, i] for i, name in enumerate(self.parameters)}
        if self.static_parameters:
            for key, value in self.static_parameters.items():
                params[key] = (
                    np.full(n, value, dtype=float)
                    if np.isscalar(value)
                    else np.asarray(value)
                )
        return params, n

    def make_injections_to_ifo_batch(self, thetas) -> np.ndarray:
        """Vectorised signal for a batch of walkers -> ``(N, nchannels, nfreq)``."""
        params, _ = self._batch_parameter_arrays(thetas)
        if self.call_mode == "dict":
            out = self.batch_signal_model(params)
        elif self.call_mode == "vector":
            out = self.batch_signal_model(np.atleast_2d(np.asarray(thetas, dtype=float)))
        else:  # kwargs
            out = self.batch_signal_model(**params)

        channel_names = list(self.channels)
        nch = len(channel_names)
        if isinstance(out, Mapping):
            return np.stack([_as_host_numpy(out[c]) for c in channel_names], axis=1)
        payload = _get_attr(out, "data_res_arr")
        arr = _as_host_numpy(out if payload is None else payload)
        if arr.ndim == 3 and arr.shape[1] == nch:
            return arr
        if arr.ndim == 3 and arr.shape[0] == nch:
            return np.moveaxis(arr, 0, 1)
        raise ValueError(
            f"batch_signal_model returned shape {arr.shape}; expected (N, {nch}, nfreq)."
        )

    def parameter_dict(self, theta: Sequence[float]) -> dict[str, Any]:
        params = {key: value for key, value in zip(self.parameters, np.asarray(theta))}
        if self.static_parameters:
            params.update(self.static_parameters)
        return params

    def _call_signal_model(self, theta: Sequence[float]) -> Any:
        params = self.parameter_dict(theta)

        if self.call_mode == "kwargs":
            return self.signal_model(**params)
        if self.call_mode == "dict":
            return self.signal_model(params)
        if self.call_mode == "vector":
            return self.signal_model(np.asarray(theta))

        raise ValueError(f"Unknown call_mode '{self.call_mode}'.")

    def make_injections_to_ifo(self, theta: Sequence[float]) -> dict[str, np.ndarray]:
        out = self._call_signal_model(theta)
        channel_names = list(self.channels)

        if isinstance(out, Mapping):
            return {channel: _as_host_numpy(out[channel]) for channel in channel_names}

        payload = _get_attr(out, "data_res_arr")
        if payload is None:
            payload = out

        signal_arr = _channels_first_2d(payload, nchannels=len(channel_names), label="signal")
        return {channel: signal_arr[i] for i, channel in enumerate(channel_names)}


def build_lisa_aet_likelihood(
    data: Any,
    template: LISAAETTemplate,
    sensitivity: Any | None = None,
    freqs: Sequence[float] | None = None,
    channels: Sequence[str] = AET_CHANNELS,
    sens_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> GWLikelihoods:
    """Build a HyperWave frequency-domain likelihood directly from ``lisatools`` A/E/T objects."""
    data_arr, freq_arr, noise_arr, channel_names = prepare_lisa_aet_inputs(
        data=data,
        sensitivity=sensitivity,
        freqs=freqs,
        channels=channels,
        **(dict(sens_kwargs) if sens_kwargs else {}),
    )
    return GWLikelihoods(
        data=data_arr,
        f=freq_arr,
        ifos_list=channel_names,
        noise=noise_arr,
        template=template,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Time-domain LISA bridge (lisatools -> ARWhitener / ToeplitzWhitener -> TDGWLikelihoods)
# --------------------------------------------------------------------------- #
@dataclass
class LISAAETTDTemplate:
    """Time-domain adapter connecting LISA TDI waveform generators to :class:`TDGWLikelihoods`.

    Works directly with native time-domain LISA generators (EMRIs /
    ``fastlisaresponse``, bursts, TD glitches, or custom TD models) and exposes
    HyperWave's batched time-domain contract:

    * ``is_time_domain = True``
    * ``make_injections_to_ifo_batch(thetas) -> (N, nchannels, n_samples)``
    * ``make_injections_to_ifo(theta) -> {channel: (n_samples,)}``
    * ``whitened_batch(thetas, whiteners, analysis_start) -> (eh, valid)``
    """

    parameters: Sequence[str]
    signal_model: Callable[..., Any]
    dt: float
    n_samples: int
    channels: Sequence[str] = AE_CHANNELS
    static_parameters: Mapping[str, Any] | None = None
    call_mode: str = "kwargs"
    batch_signal_model: Callable[..., Any] | None = None
    start_time: float = 0.0

    is_time_domain: bool = True

    def __post_init__(self) -> None:
        self.dt = float(self.dt)
        self.n_samples = int(self.n_samples)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"dt must be positive; got {self.dt}.")
        if self.n_samples < 2:
            raise ValueError(f"n_samples must be >= 2; got {self.n_samples}.")

    @property
    def sampling_rate(self) -> float:
        return 1.0 / self.dt

    @property
    def duration(self) -> float:
        return self.n_samples * self.dt

    @property
    def time_array(self) -> np.ndarray:
        return self.start_time + np.arange(self.n_samples, dtype=float) * self.dt

    def _batch_parameter_arrays(
        self, thetas, *, default_distance: float | None = None
    ) -> tuple[dict[str, np.ndarray], int]:
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        n = thetas.shape[0]
        params = {name: thetas[:, i] for i, name in enumerate(self.parameters)}
        if self.static_parameters:
            for key, value in self.static_parameters.items():
                params[key] = (
                    np.full(n, value, dtype=float)
                    if np.isscalar(value)
                    else np.asarray(value)
                )
        if "luminosity_distance" not in params and default_distance is not None:
            params["luminosity_distance"] = np.full(n, float(default_distance), dtype=float)
        return params, n

    def _extract_single(self, out: Any) -> np.ndarray:
        channel_names = list(self.channels)
        nch = len(channel_names)
        if isinstance(out, Mapping):
            arr = np.stack([_as_host_numpy(out[c], dtype=float) for c in channel_names], axis=0)
        else:
            payload = _get_attr(out, "data_res_arr")
            arr = _channels_first_2d(
                out if payload is None else payload, nchannels=nch, label="signal_td"
            ).astype(float, copy=False)
        if arr.shape[-1] != self.n_samples:
            raise ValueError(
                f"TD signal length ({arr.shape[-1]}) does not match n_samples ({self.n_samples})."
            )
        return arr

    def make_injections_to_ifo_batch(
        self, thetas, *, default_distance: float | None = None
    ) -> np.ndarray:
        """Return ``(N, nchannels, n_samples)`` real time-domain TDI waveforms."""
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        channel_names = list(self.channels)
        nch = len(channel_names)

        if self.batch_signal_model is not None:
            params, _ = self._batch_parameter_arrays(thetas, default_distance=default_distance)
            if self.call_mode == "dict":
                out = self.batch_signal_model(params)
            elif self.call_mode == "vector":
                out = self.batch_signal_model(thetas)
            else:
                out = self.batch_signal_model(**params)

            if isinstance(out, Mapping):
                arr = np.stack(
                    [_as_host_numpy(out[c], dtype=float) for c in channel_names], axis=1
                )
            else:
                payload = _get_attr(out, "data_res_arr")
                raw = _as_host_numpy(out if payload is None else payload, dtype=float)
                if raw.ndim == 3 and raw.shape[1] == nch:
                    arr = raw
                elif raw.ndim == 3 and raw.shape[0] == nch:
                    arr = np.moveaxis(raw, 0, 1)
                else:
                    raise ValueError(
                        f"batch_signal_model returned shape {raw.shape}; "
                        f"expected (N, {nch}, {self.n_samples})."
                    )
            if arr.shape[-1] != self.n_samples:
                raise ValueError(
                    f"batch_signal_model length ({arr.shape[-1]}) != n_samples ({self.n_samples})."
                )
            return arr

        # Fallback: single-walker loop when no batch_signal_model was supplied.
        n = thetas.shape[0]
        batch = np.empty((n, nch, self.n_samples), dtype=float)
        for i in range(n):
            params_i = {k: float(thetas[i, j]) for j, k in enumerate(self.parameters)}
            if self.static_parameters:
                params_i.update(self.static_parameters)
            if "luminosity_distance" not in params_i and default_distance is not None:
                params_i["luminosity_distance"] = float(default_distance)
            if self.call_mode == "dict":
                out_i = self.signal_model(params_i)
            elif self.call_mode == "vector":
                out_i = self.signal_model(thetas[i])
            else:
                out_i = self.signal_model(**params_i)
            batch[i] = self._extract_single(out_i)
        return batch

    def make_injections_to_ifo(self, theta: Sequence[float]) -> dict[str, np.ndarray]:
        batch = self.make_injections_to_ifo_batch(np.atleast_2d(theta))[0]
        return {ch: batch[j] for j, ch in enumerate(self.channels)}

    def whitened_batch(
        self,
        thetas,
        whiteners,
        analysis_start: int | None = None,
        *,
        default_distance: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(eh, valid)`` of shape ``(N, nchannels, n_samples - analysis_start)``."""
        raw = self.make_injections_to_ifo_batch(thetas, default_distance=default_distance)
        valid = np.all(np.isfinite(raw), axis=(1, 2))
        if analysis_start is None:
            analysis_start = max(int(w.order) for w in whiteners)
        else:
            analysis_start = int(analysis_start)
        n = raw.shape[0]
        nch = len(self.channels)
        n_ana = self.n_samples - analysis_start
        eh = np.zeros((n, nch, n_ana), dtype=float)
        if np.any(valid):
            for j, w in enumerate(whiteners):
                eh[valid, j, :] = w.whiten_batch(raw[valid, j, :])[:, analysis_start:]
        return eh, valid

    @classmethod
    def from_fd_template(
        cls,
        fd_template: LISAAETTemplate,
        freqs: Sequence[float],
        dt: float,
        n_samples: int,
        *,
        start_time: float = 0.0,
    ) -> LISAAETTDTemplate:
        """Adapt a frequency-domain :class:`LISAAETTemplate` to the time domain via ``irfft``.

        Useful for testing FD LISA generators (e.g. ``bbhx`` or ``gbgpu``)
        against time-domain block-hyperbolic likelihoods on glitchy LISA data.
        """
        f_in = np.asarray(freqs, dtype=float)
        f_full = np.fft.rfftfreq(int(n_samples), float(dt))
        df_full = float(f_full[1] - f_full[0])
        idx = np.rint(f_in / df_full).astype(int)
        in_range = (idx >= 0) & (idx < f_full.size)
        idx_valid = idx[in_range]
        fs = 1.0 / float(dt)

        def _fd_to_td_batch(arr_fd: np.ndarray) -> np.ndarray:
            n, nch, _ = arr_fd.shape
            full = np.zeros((n, nch, f_full.size), dtype=np.complex128)
            full[:, :, idx_valid] = arr_fd[:, :, in_range]
            return np.fft.irfft(full, n=int(n_samples), axis=-1) * fs

        def _single(**p):
            vec = np.array([p[k] for k in fd_template.parameters], dtype=float)
            fd_dict = fd_template.make_injections_to_ifo(vec)
            fd_arr = np.stack([fd_dict[c] for c in fd_template.channels], axis=0)[None, :, :]
            return _fd_to_td_batch(fd_arr)[0]

        batch_fn = None
        if fd_template.batch_signal_model is not None:

            def _batch(**p):
                thetas = np.column_stack(
                    [np.atleast_1d(np.asarray(p[k], dtype=float)) for k in fd_template.parameters]
                )
                return _fd_to_td_batch(fd_template.make_injections_to_ifo_batch(thetas))

            batch_fn = _batch

        return cls(
            parameters=list(fd_template.parameters),
            signal_model=_single,
            batch_signal_model=batch_fn,
            dt=dt,
            n_samples=n_samples,
            channels=tuple(fd_template.channels),
            static_parameters=dict(fd_template.static_parameters or {}),
            call_mode="kwargs",
            start_time=start_time,
        )


def _eval_lisatools_psd_full_grid(
    n_samples: int,
    dt: float,
    channels: Sequence[str],
    **sens_kwargs: Any,
) -> np.ndarray:
    """Evaluate a ``lisatools`` sensitivity matrix on ``rfftfreq(n_samples, dt)``.

    Evaluates strictly on positive frequencies ``f > 0`` to avoid DC
    singularities and sets DC to ``0.0``.
    """
    f_full = np.fft.rfftfreq(int(n_samples), float(dt))
    sens_pos = make_lisa_sensitivity(f_full[1:], channels=channels, **sens_kwargs)
    psd_pos = _extract_diagonal_noise(sens_pos, nchannels=len(channels))
    psd_full = np.zeros((len(channels), f_full.size), dtype=float)
    psd_full[:, 1:] = psd_pos
    return psd_full


def prepare_lisa_aet_td_inputs(
    data_td: Any,
    dt: float | None = None,
    sensitivity: Any | None = None,
    channels: Sequence[str] = AE_CHANNELS,
    *,
    order: int = 256,
    whitener_method: str = "ar",
    offsource_noise_td: Any | None = None,
    nonfinite: str = "edge_clamp",
    diagonal_jitter: float = 0.0,
    sens_kwargs: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[ARWhitener | ToeplitzWhitener], list[str], float]:
    """Prepare time-domain LISA TDI strain and per-channel whiteners from ``lisatools``.

    Accepts a ``lisatools.AnalysisContainer``, a time-domain
    ``lisatools.DataResidualArray``, or a raw ``(nchannels, n_samples)`` array.
    If ``offsource_noise_td`` is supplied, whiteners are estimated directly in
    the time domain (zero FFTs even at setup); otherwise the ``lisatools``
    sensitivity matrix (supplied or auto-built via :func:`make_lisa_sensitivity`)
    defines the Wiener-Khinchin autocovariance.
    """
    channel_names = list(channels)
    nch = len(channel_names)

    if sensitivity is None and isinstance(data_td, AnalysisContainer):
        sensitivity = _get_attr(data_td, "sens_mat", "sensitivity_matrix")

    payload = _get_attr(data_td, "data_res_arr")
    if payload is None:
        payload = data_td
    if isinstance(payload, DataResidualArray):
        if dt is None:
            dt = _get_attr(payload, "dt")
            if dt is None:
                t_arr = _get_attr(payload, "t_arr")
                if t_arr is not None:
                    t_np = _as_host_numpy(t_arr, dtype=float)
                    dt = float(t_np[1] - t_np[0])
        payload = _get_attr(payload, "data_res_arr")

    if dt is None:
        dt = _get_attr(data_td, "dt")
    if dt is None:
        t_arr = _get_attr(data_td, "t_arr")
        if t_arr is not None:
            t_np = _as_host_numpy(t_arr, dtype=float)
            dt = float(t_np[1] - t_np[0])
    if dt is None:
        raise ValueError(
            "Could not determine time step `dt`. Pass `dt=` explicitly or via DataResidualArray."
        )
    dt = float(dt)
    fs = 1.0 / dt

    data_arr = _channels_first_2d(payload, nchannels=nch, label="data_td")
    if np.iscomplexobj(data_arr):
        if np.max(np.abs(data_arr.imag)) > 1e-12 * max(1.0, float(np.max(np.abs(data_arr.real)))):
            raise ValueError(
                "prepare_lisa_aet_td_inputs expects real time-domain TDI data, "
                "not complex frequency-domain data."
            )
        data_arr = data_arr.real
    data_arr = np.asarray(data_arr, dtype=float)
    n_samples = int(data_arr.shape[1])

    method = str(whitener_method).lower()
    whiteners: list[ARWhitener | ToeplitzWhitener] = []

    if offsource_noise_td is not None:
        off_arr = _channels_first_2d(offsource_noise_td, nchannels=nch, label="offsource_noise_td")
        off_arr = np.asarray(off_arr, dtype=float)
        for c in range(nch):
            if method == "ar":
                whiteners.append(
                    ARWhitener.from_timeseries(
                        off_arr[c],
                        sampling_frequency=fs,
                        order=order,
                        diagonal_jitter=diagonal_jitter,
                    )
                )
            elif method == "toeplitz":
                whiteners.append(
                    ToeplitzWhitener.from_timeseries(
                        off_arr[c],
                        sampling_frequency=fs,
                        n_samples=n_samples,
                        diagonal_jitter=diagonal_jitter if diagonal_jitter > 0 else 1e-12,
                    )
                )
            else:
                raise ValueError(f"Unknown whitener_method {whitener_method!r}.")
    else:
        n_rfft = n_samples // 2 + 1
        if sensitivity is None:
            psd_arr = _eval_lisatools_psd_full_grid(
                n_samples, dt, channel_names, **(dict(sens_kwargs) if sens_kwargs else {})
            )
        else:
            psd_raw = _extract_diagonal_noise(sensitivity, nchannels=nch)
            if psd_raw.shape[1] == n_rfft:
                psd_arr = psd_raw
            elif psd_raw.shape[1] == n_rfft - 1:
                # lisatools sensitivity evaluated on positive frequencies f > 0
                psd_arr = np.zeros((nch, n_rfft), dtype=float)
                psd_arr[:, 1:] = psd_raw
            else:
                f_sens = _get_attr(sensitivity, "frequency_arr", "f_arr")
                if f_sens is None:
                    raise ValueError(
                        f"Sensitivity length ({psd_raw.shape[1]}) does not match rfft length "
                        f"({n_rfft}) and has no frequency grid for interpolation."
                    )
                f_full = np.fft.rfftfreq(n_samples, dt)
                f_src = _as_host_numpy(f_sens, dtype=float)
                psd_arr = np.stack(
                    [
                        np.interp(f_full, f_src, psd_raw[c], left=psd_raw[c, 0], right=psd_raw[c, -1])
                        for c in range(nch)
                    ],
                    axis=0,
                )

        for c in range(nch):
            if method == "ar":
                whiteners.append(
                    ARWhitener.from_psd(
                        psd_arr[c],
                        sampling_frequency=fs,
                        order=order,
                        zero_dc_nyquist=True,
                        nonfinite=nonfinite,
                        diagonal_jitter=diagonal_jitter,
                    )
                )
            elif method == "toeplitz":
                whiteners.append(
                    ToeplitzWhitener.from_psd(
                        psd_arr[c],
                        sampling_frequency=fs,
                        n_samples=n_samples,
                        zero_dc_nyquist=True,
                        nonfinite=nonfinite,
                        diagonal_jitter=diagonal_jitter if diagonal_jitter > 0 else 1e-12,
                    )
                )
            else:
                raise ValueError(f"Unknown whitener_method {whitener_method!r}.")

    return data_arr, whiteners, channel_names, dt


def build_lisa_aet_td_likelihood(
    data_td: Any,
    template: LISAAETTDTemplate,
    dt: float | None = None,
    sensitivity: Any | None = None,
    channels: Sequence[str] = AE_CHANNELS,
    *,
    whiteners=None,
    order: int = 256,
    whitener_method: str = "ar",
    offsource_noise_td: Any | None = None,
    nonfinite: str = "edge_clamp",
    diagonal_jitter: float = 0.0,
    sens_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> TDGWLikelihoods:
    """Build a HyperWave time-domain likelihood from ``lisatools`` A/E(/T) data."""
    if dt is None:
        dt = getattr(template, "dt", None)
    if whiteners is None:
        data_arr, whiteners, channel_names, _ = prepare_lisa_aet_td_inputs(
            data_td=data_td,
            dt=dt,
            sensitivity=sensitivity,
            channels=channels,
            order=order,
            whitener_method=whitener_method,
            offsource_noise_td=offsource_noise_td,
            nonfinite=nonfinite,
            diagonal_jitter=diagonal_jitter,
            sens_kwargs=sens_kwargs,
        )
    else:
        channel_names = list(channels)
        payload = _get_attr(data_td, "data_res_arr")
        if payload is None:
            payload = data_td
        if isinstance(payload, DataResidualArray):
            payload = _get_attr(payload, "data_res_arr")
        data_arr = _channels_first_2d(payload, nchannels=len(channel_names), label="data_td").real

    return TDGWLikelihoods(
        data=data_arr,
        whiteners=whiteners,
        ifos_list=channel_names,
        template=template,
        **kwargs,
    )


def build_lisa_aet_td_noise_likelihood(
    data_td: Any,
    dt: float | None = None,
    sensitivity: Any | None = None,
    channels: Sequence[str] = AE_CHANNELS,
    *,
    whiteners=None,
    order: int = 256,
    whitener_method: str = "ar",
    offsource_noise_td: Any | None = None,
    nonfinite: str = "edge_clamp",
    diagonal_jitter: float = 0.0,
    sens_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> TDLogLike:
    """Build a data-only LISA time-domain block-hyperbolic likelihood (:class:`TDLogLike`)."""
    if whiteners is None:
        data_arr, whiteners, channel_names, _ = prepare_lisa_aet_td_inputs(
            data_td=data_td,
            dt=dt,
            sensitivity=sensitivity,
            channels=channels,
            order=order,
            whitener_method=whitener_method,
            offsource_noise_td=offsource_noise_td,
            nonfinite=nonfinite,
            diagonal_jitter=diagonal_jitter,
            sens_kwargs=sens_kwargs,
        )
    else:
        channel_names = list(channels)
        payload = _get_attr(data_td, "data_res_arr")
        if payload is None:
            payload = data_td
        if isinstance(payload, DataResidualArray):
            payload = _get_attr(payload, "data_res_arr")
        data_arr = _channels_first_2d(payload, nchannels=len(channel_names), label="data_td").real

    return TDLogLike(
        data=data_arr,
        ifos_list=channel_names,
        whiteners=whiteners,
        **kwargs,
    )


__all__ = [
    "AET_CHANNELS",
    "AE_CHANNELS",
    "AnalysisContainer",
    "DataResidualArray",
    "SensitivityMatrix",
    "AE1SensitivityMatrix",
    "AET1SensitivityMatrix",
    "make_lisa_sensitivity",
    "make_lisa_data_container",
    "make_lisa_analysis_container",
    "LISAAETTemplate",
    "LISAAETTDTemplate",
    "build_lisa_aet_likelihood",
    "build_lisa_aet_td_likelihood",
    "build_lisa_aet_td_noise_likelihood",
    "lisatools_available",
    "prepare_lisa_aet_inputs",
    "prepare_lisa_aet_td_inputs",
]
