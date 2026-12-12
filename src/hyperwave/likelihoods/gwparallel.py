"""Likelihoods for GW inference with optional GPU acceleration."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed

from ..backends import gpu_backend_available
from .base import BaseLikelihood
from .time_marg import ZoomFFTTimeMarginalizer


class GWLikelihoods(BaseLikelihood):
    """
    Log-likelihoods for GW parameter estimation.

    The waveform generation itself is still driven by the template object, which
    is typically CPU-side. When ``gpu=True`` HyperWave moves the array-heavy
    residual and likelihood algebra to CuPy while keeping a safe NumPy fallback.
    """

    def __init__(
        self,
        data,
        f,
        ifos_list,
        noise,
        template,
        ddims=True,
        nsegs=4,
        gpu=False,
        infs=-1e300,
        cpu_cores=32,
        calibration_bank=None,
        cal_chunk=64,
        cal_n_nodes=None,
        cal_minimum_frequency=None,
        cal_maximum_frequency=None,
        shape_per_detector=False,
        time_marginalization=False,
        time_bounds=None,
        time_prior=None,
        time_reference=None,
        time_fs=32768.0,
        hyperbolic_time_method="hybrid",
        hyperbolic_time_k_peak=256,
        hyperbolic_time_k_bg=64,
        hyperbolic_time_chunk=256,
        include_norm=False,
    ):
        """
        Parameters
        ----------
        shape_per_detector : bool, default False
            If True, the hyperbolic shape parameters α and δ (or α and the
            ratio δ/α) are sampled *per detector* rather than shared across
            the detector network. The combined-residual likelihood is replaced
            by a sum of single-detector MVH likelihoods, so each interferometer
            sees its own non-Gaussian noise scale. Requires ``ddims=True`` and
            is currently supported only on the non-calibration paths
            (``hyperbolic`` and ``hyperbolic_classic``); the ``*_calmarg`` and
            ``*_calsample`` variants raise ``NotImplementedError`` when this is
            set. The added parameter count is
            ``2 * nsegs * n_ifo`` instead of ``2 * nsegs``.
        time_marginalization : bool, default False
            If True, :meth:`gaussian`, :meth:`whittle_level`,
            :meth:`hyperbolic`, and :meth:`hyperbolic_classic` automatically
            dispatch to their ``*_timemarg`` counterparts over ``time_bounds`` /
            ``time_prior``. Requires ``geocent_time`` to be excluded from
            ``template.parameters``. Not yet supported on the ``*_calmarg`` or
            ``*_calsample`` paths (which raise ``NotImplementedError``).
        time_bounds : tuple of (float, float), optional
            Coalescence-time prior interval ``(t_min, t_max)`` in GPS seconds.
            Setting ``time_bounds`` (or ``time_prior``) precomputes the ZoomFFT
            plan so ``*_timemarg`` and :meth:`sample_geocent_time` can be
            called even when ``time_marginalization=False``.
        time_prior : object, optional
            Optional prior object (e.g. a ``bilby.core.prior.Prior``) providing
            ``minimum``, ``maximum``, and ``ln_prob(t)`` for non-uniform time
            marginalization. If ``time_bounds`` is omitted, bounds are taken
            from ``(time_prior.minimum, time_prior.maximum)``.
        time_reference : float, optional
            Reference GPS ``geocent_time`` at which ``template`` evaluates
            waveforms. Defaults to ``template.static_parameters['geocent_time']``
            when present, else the template's ``trigger_time``.
        time_fs : float, default 32768.0
            Target fine time-grid sampling rate in Hz for ZoomFFT quadrature
            (cell width ``dt <= 1 / time_fs``).
        hyperbolic_time_method : {'hybrid', 'exact'}, default 'hybrid'
            Integration scheme for :meth:`hyperbolic_timemarg` and
            :meth:`hyperbolic_classic_timemarg`. ``'hybrid'`` uses the
            deterministic two-stage IRLS-ZoomFFT active-set + CDF-stratified
            control-variate estimator; ``'exact'`` evaluates the exact
            hyperbolic kernel on every fine time node in chunks.
        hyperbolic_time_k_peak : int, default 256
            Number of top Stage-1 IRLS nodes evaluated exactly in ``'hybrid'``
            hyperbolic time marginalization.
        hyperbolic_time_k_bg : int, default 64
            Number of deterministic CDF-stratified background probe nodes in
            ``'hybrid'`` hyperbolic time marginalization.
        hyperbolic_time_chunk : int, default 256
            Time-node chunk size for ``hyperbolic_time_method='exact'``.
        """
        self._init_backend(gpu=gpu)

        self._template = template
        if self._template.parameters is None:
            raise TypeError("Template must define its parameter list.")

        # Prefer the batched template path (one call for all walkers) when the
        # template exposes it; this avoids the per-walker joblib loop entirely
        # and is the fast path for the new lal/ml4gw backends.
        self._batched_template = callable(
            getattr(self._template, "make_injections_to_ifo_batch", None)
        )

        self._wfdims = len(self._template.parameters)
        self._nchannels = len(ifos_list)
        self.ifos = list(ifos_list)
        self._f = np.asarray(f)
        self.df = self._f[1] - self._f[0]
        self.data = self._backend.asarray(data)
        self.psd = self._backend.asarray(noise)

        self._d = 2 * self._nchannels
        self._lam = (self._d + 1) / 2
        self._C0 = ((1 - self._d) / 2) * np.log(2.0 * np.pi)
        self._include_norm = bool(include_norm)
        self._gauss_norm = self.gaussian_log_norm if self._include_norm else 0.0

        self._ddims = bool(ddims)
        self._nsegs = int(nsegs)
        self._inf = infs
        self._logfreq = np.log10(self._f)
        self._shape_per_detector = bool(shape_per_detector)
        if self._shape_per_detector and not self._ddims:
            raise NotImplementedError(
                "shape_per_detector=True currently requires ddims=True "
                "(per-detector × per-segment α, δ)."
            )
        if self._shape_per_detector:
            # α and δ (or ratio) each occupy nsegs * n_ifo columns, stored in
            # segment-major order: (seg0_ifo0, seg0_ifo1, ..., seg1_ifo0, ...).
            self._n_shape_blocks = self._nsegs * self._nchannels
            self._hdims = self._wfdims + self._n_shape_blocks
            self._ndims = self._wfdims + 2 * self._n_shape_blocks
            # Per-detector MVH: each ifo is one complex (= 2 real) channel.
            self._d_pd = 2
            self._lam_pd = (self._d_pd + 1) / 2
            self._C0_pd = ((1 - self._d_pd) / 2) * np.log(2.0 * np.pi)
        else:
            self._ndims = self._wfdims + 2 * self._nsegs if self._ddims else self._wfdims + self._nsegs + 1
            self._hdims = self._wfdims + self._nsegs if self._ddims else self._wfdims + 1
        self.num_jobs = 1 if self._use_gpu else int(cpu_cores)

        self.whiten = None
        self.logwhiten = None
        self.yy = None
        self.yy_noise = -0.5 * self._get_yy_noise()

        self._segi, self._Nd, self._fb = self._build_segments(self._f, self._nsegs)
        seg_of_freq = np.empty(self._f.size, dtype=np.int64)
        for seg_idx, si in enumerate(self._segi):
            seg_of_freq[si] = seg_idx
        self._seg_of_freq = self._backend.asarray(seg_of_freq)
        self._Nd_dev = self._backend.asarray(np.asarray(self._Nd, dtype=float))

        # Optional bank of calibration response curves for marginalization
        # (see :meth:`gaussian_calmarg`). Shape (n_ifo, n_curves, n_freq).
        self._cal_draws = None
        self._cal_abs2 = None
        self._n_curves = 0
        if calibration_bank is not None:
            draws = self._backend.asarray(calibration_bank)
            if draws.ndim != 3:
                raise ValueError(
                    "calibration_bank must have shape (n_ifo, n_curves, n_freq); "
                    f"got ndim={draws.ndim}."
                )
            if draws.shape[0] != self._nchannels or draws.shape[2] != self.data.shape[1]:
                raise ValueError(
                    "calibration_bank shape "
                    f"{tuple(int(s) for s in draws.shape)} is incompatible with "
                    f"{self._nchannels} detectors x {self.data.shape[1]} frequency bins."
                )
            self._cal_draws = draws
            self._cal_abs2 = (draws.conj() * draws).real
            self._n_curves = int(draws.shape[1])
        self._cal_chunk = int(cal_chunk)

        # Optional spline calibration model for SAMPLING the calibration nodes
        # (Method A; see the ``*_calsample`` methods). Adds
        # ``2 * n_nodes * n_ifo`` sampled dimensions, appended last in ``theta``.
        self._cal_spline = None
        self._caldims = 0
        if cal_n_nodes is not None:
            from ..detectors.calibration import SplineCalibration

            self._cal_spline = SplineCalibration(
                self._f, n_nodes=int(cal_n_nodes),
                minimum_frequency=cal_minimum_frequency,
                maximum_frequency=cal_maximum_frequency,
                gpu=self._use_gpu,
            )
            self._caldims = self._nchannels * 2 * int(cal_n_nodes)

        # Optional batched ZoomFFT time marginalization (CPU NumPy + GPU CuPy).
        if hyperbolic_time_method not in ("hybrid", "exact"):
            raise ValueError(
                "hyperbolic_time_method must be 'hybrid' or 'exact'; "
                f"got {hyperbolic_time_method!r}."
            )
        self._hyperbolic_time_method = str(hyperbolic_time_method)
        self._hyperbolic_time_k_peak = int(hyperbolic_time_k_peak)
        self._hyperbolic_time_k_bg = int(hyperbolic_time_k_bg)
        self._hyperbolic_time_chunk = int(hyperbolic_time_chunk)
        self._time_marginalization = bool(time_marginalization)
        self._time_marg = None
        if time_prior is not None and time_bounds is None:
            time_bounds = (float(time_prior.minimum), float(time_prior.maximum))
        if self._time_marginalization and time_bounds is None:
            raise ValueError(
                "time_marginalization=True requires `time_bounds=(t_min, t_max)` "
                "or a `time_prior` with `.minimum` and `.maximum`."
            )
        if time_bounds is not None:
            if time_reference is None:
                time_reference = self._infer_time_reference(self._template)
            log_prior_fn = None if time_prior is None else time_prior.ln_prob
            self._time_marg = ZoomFFTTimeMarginalizer(
                f=self._f,
                time_bounds=time_bounds,
                time_reference=time_reference,
                backend=self._backend,
                time_fs=time_fs,
                log_prior_fn=log_prior_fn,
            )
            if self._time_marginalization and "geocent_time" in self._template.parameters:
                raise ValueError(
                    "Remove 'geocent_time' from template.parameters when "
                    "time_marginalization=True (fix it in static_parameters or "
                    "rely on template.trigger_time as time_reference)."
                )

    @property
    def gaussian_log_norm(self) -> float:
        """Exact whitened Gaussian log-normalization ``-n_freq * n_ifo * ln(2 pi)``.

        Adding this constant places :meth:`gaussian`, :meth:`gaussian_timemarg`,
        :meth:`whittle_level`, :meth:`whittle_timemarg`, and their calibration
        variants on the exact same normalized density scale as the hyperbolic
        likelihoods (whose Gaussian limit ``alpha = delta -> inf`` approaches
        ``-n_freq * n_ifo * ln(2 pi) - 0.5 * sum(yy)``). Pass
        ``include_norm=True`` at construction to enable direct Bayes-factor
        comparison ``ln B_(Hyp/Gauss) = ln Z_Hyp - ln Z_Gauss``.
        """
        return float(-self._f.size * self._nchannels * np.log(2.0 * np.pi))

    @staticmethod
    def _infer_time_reference(template) -> float:
        """Infer the reference GPS ``geocent_time`` used by ``template``."""
        static = getattr(template, "static_parameters", None) or {}
        if "geocent_time" in static:
            return float(static["geocent_time"])
        low = getattr(template, "template", template)
        low_static = getattr(low, "static_parameters", None) or {}
        if "geocent_time" in low_static:
            return float(low_static["geocent_time"])
        trig = getattr(low, "trigger_time", getattr(template, "trigger_time", None))
        if trig is not None:
            return float(trig)
        raise ValueError(
            "Could not infer `time_reference` from template; "
            "pass `time_reference=<gps>` explicitly."
        )

    def _require_time_marg(self, name: str) -> None:
        if self._time_marg is None:
            raise RuntimeError(
                f"{name} requires `time_bounds=(t_min, t_max)` or `time_prior` "
                "passed to GWLikelihoods(...)."
            )
        if "geocent_time" in self._template.parameters:
            raise ValueError(
                f"{name} cannot be used while 'geocent_time' is in "
                "template.parameters; remove it from sampled parameters so "
                "templates are evaluated at the fixed time_reference."
            )

    def _template_signals_batch(self, p):
        """Call ``template.make_injections_to_ifo_batch``, keeping GPU arrays on device when supported."""
        if self._use_gpu and getattr(self._template, "supports_device_batch", False):
            raw = self._template.make_injections_to_ifo_batch(p, on_device=True)
        else:
            raw = self._template.make_injections_to_ifo_batch(p)
        return self._backend.asarray(raw)

    def _signals_batch(self, p):
        """Return projected waveforms of shape ``(N, n_ifo, n_freq)`` on active backend."""
        p = self._ensure_2d(p)
        if self._batched_template:
            return self._template_signals_batch(p)
        signals = []
        for walker in range(p.shape[0]):
            sig = self._template.make_injections_to_ifo(np.asarray(p[walker, :]))
            signals.append(np.stack([sig[ch] for ch in self.ifos], axis=0))
        return self._backend.asarray(np.stack(signals, axis=0))

    def _alpha_columns(self, theta):
        """Slice α from ``theta``.

        Shape returned:
          * default: ``(N, nsegs)`` if ``ddims`` else ``(N, 1)``.
          * shape_per_detector: ``(N, nsegs, n_ifo)`` (segment-major).
        """
        alpha = theta[:, self._wfdims:self._hdims]
        if self._shape_per_detector:
            return alpha.reshape(alpha.shape[0], self._nsegs, self._nchannels)
        if self._ddims:
            return alpha
        return alpha[:, :1]

    def _tail_columns(self, theta):
        """Slice the δ / ratio block (everything after ``_hdims`` up to ``_ndims``).

        Shape returned:
          * default: ``(N, nsegs)``.
          * shape_per_detector: ``(N, nsegs, n_ifo)`` (segment-major).
        """
        tail = theta[:, self._hdims:self._ndims]
        if self._shape_per_detector:
            return tail.reshape(tail.shape[0], self._nsegs, self._nchannels)
        return tail

    def _get_yy_noise(self):
        return self.inner_product(self.data, self.data, psd=self.psd)

    def inner_residual(self, theta):
        signal = self._template.make_injections_to_ifo(np.asarray(theta))
        residual = self._backend.zeros(self.data.shape, dtype=self.data.dtype)

        for ifo, channel in enumerate(self.ifos):
            residual[ifo, :] = self.data[ifo, :] - self._backend.asarray(signal[channel])

        yy = residual.conj() * residual
        yy = yy / self.psd
        syy = self.df * self.xp.sum(yy, axis=0)
        return 4.0 * self.xp.real(syy)

    def inner_residual_batch(self, p):
        """Vectorised noise-weighted residual for a batch ``p`` of shape ``(N, wfdims)``.

        Returns ``(N, n_freq)`` = ``4 Re[df * sum_ifo conj(r) r / Sn]`` with one
        batched template call (no per-walker loop).
        """
        signal = self._template_signals_batch(p)
        residual = self.data[None, :, :] - signal  # (N, n_ifo, n_freq)
        yy = (residual.conj() * residual) / self.psd[None, :, :]
        syy = self.df * self.xp.sum(yy, axis=1)  # sum over detectors -> (N, n_freq)
        return 4.0 * self.xp.real(syy)

    def _get_yy(self, p):
        p = self._ensure_2d(p)
        if self._batched_template:
            return self.inner_residual_batch(p)
        if self._use_gpu or self.num_jobs <= 1:
            residuals = [self.inner_residual(p[walker, :]) for walker in range(p.shape[0])]
        else:
            residuals = Parallel(n_jobs=self.num_jobs)(
                delayed(self.inner_residual)(p[walker, :]) for walker in range(p.shape[0])
            )
        return self._backend.asarray(residuals)

    def inner_residual_per_ifo(self, theta):
        """Single-walker noise-weighted residual, **kept per-detector**.

        Same math as :meth:`inner_residual` but does NOT sum the ``ifo`` axis;
        returns shape ``(n_ifo, n_freq)`` = ``4 Re[df * conj(r) r / Sn]``.
        Used by :meth:`hyperbolic` / :meth:`hyperbolic_classic` when
        ``shape_per_detector=True``.
        """
        signal = self._template.make_injections_to_ifo(np.asarray(theta))
        residual = self._backend.zeros(self.data.shape, dtype=self.data.dtype)
        for ifo, channel in enumerate(self.ifos):
            residual[ifo, :] = self.data[ifo, :] - self._backend.asarray(signal[channel])
        yy = (residual.conj() * residual) / self.psd
        return 4.0 * self.xp.real(self.df * yy)

    def inner_residual_batch_per_ifo(self, p):
        """Batched per-detector residual; returns shape ``(N, n_ifo, n_freq)``.

        Same as :meth:`inner_residual_batch` but with the detector axis kept.
        """
        signal = self._template_signals_batch(p)
        residual = self.data[None, :, :] - signal  # (N, n_ifo, n_freq)
        yy = (residual.conj() * residual) / self.psd[None, :, :]
        return 4.0 * self.xp.real(self.df * yy)

    def _get_yy_per_ifo(self, p):
        """Per-detector residual driver (mirrors :meth:`_get_yy`)."""
        p = self._ensure_2d(p)
        if self._batched_template:
            return self.inner_residual_batch_per_ifo(p)
        if self._use_gpu or self.num_jobs <= 1:
            residuals = [self.inner_residual_per_ifo(p[walker, :]) for walker in range(p.shape[0])]
        else:
            residuals = Parallel(n_jobs=self.num_jobs)(
                delayed(self.inner_residual_per_ifo)(p[walker, :]) for walker in range(p.shape[0])
            )
        return self._backend.asarray(residuals)

    def gaussian(self, theta):
        if self._time_marginalization:
            return self.gaussian_timemarg(theta)
        theta = self._ensure_2d(theta)
        likelihood = -0.5 * self.xp.sum(self._get_yy(p=theta), axis=-1).real + self._gauss_norm
        likelihood = np.nan_to_num(
            self._prepare_outputs(likelihood),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return likelihood.squeeze()

    def gaussian_timemarg(self, theta):
        """Gaussian log-likelihood analytically marginalized over ``geocent_time``.

        Uses a batched Bluestein ZoomFFT on the active backend (NumPy or CuPy)
        with exact midpoint quadrature across ``time_bounds`` at ``time_fs``.
        """
        self._require_time_marg("gaussian_timemarg")
        theta = self._ensure_2d(theta)
        signal = self._signals_batch(theta[:, : self._wfdims])  # (N, n_ifo, n_freq)
        four_df = 4.0 * self.df
        g = four_df * self.xp.sum(
            (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :], axis=1
        )  # (N, n_freq)
        hh = four_df * self.xp.sum(
            (signal.conj() * signal).real / self.psd[None, :, :], axis=(1, 2)
        )  # (N,)
        const = self.xp.sum(self.yy_noise) - 0.5 * hh + self._gauss_norm
        logl = const + self._time_marg.log_marginal_factor(g)
        return self._finish(logl)

    def whittle_timemarg(self, theta):
        """Per-segment Whittle log-likelihood marginalized over ``geocent_time``.

        Because the Whittle residual is linear in the frequency-bin cross term
        within each segment, weighting ``g_k`` by ``1 / level_s`` before the
        batched Bluestein ZoomFFT gives exact time marginalization at the cost
        of a single FFT pass.
        """
        self._require_time_marg("whittle_timemarg")
        theta = self._ensure_2d(theta)
        signal = self._signals_batch(theta[:, : self._wfdims])  # (N, n_ifo, n_freq)
        four_df = 4.0 * self.df
        dd = four_df * self.xp.sum(
            (self.data.conj() * self.data).real / self.psd, axis=0
        )  # (n_freq,)
        hh = four_df * self.xp.sum(
            (signal.conj() * signal).real / self.psd[None, :, :], axis=1
        )  # (N, n_freq)
        g = four_df * self.xp.sum(
            (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :], axis=1
        )  # (N, n_freq)

        g_weighted = self.xp.zeros_like(g)
        const = self.xp.zeros(theta.shape[0], dtype=float)
        for i, si in enumerate(self._segi):
            level = self._backend.asarray(10.0 ** theta[:, self._wfdims + i])[:, None]
            w_const = 0.0 if self.whiten is None else 2.0 * self.logwhiten[si]
            const = const + self.xp.sum(
                -0.5 * (dd[None, si] + hh[:, si]) / level
                - self._nchannels * self.xp.log(level)
                + w_const,
                axis=-1,
            ).real
            g_weighted[:, si] = g[:, si] / level
        logl = const + self._gauss_norm + self._time_marg.log_marginal_factor(g_weighted)
        return self._finish(logl)

    def _hyperbolic_timemarg_inputs(self, theta, classic: bool):
        """Prepare time-independent ``(a_k, b_k, alpha_f, delta2_f, const)`` for hyperbolic TM."""
        xp = self.xp
        signal = self._signals_batch(theta[:, : self._wfdims])  # (N, n_ifo, n_freq)
        four_df = 4.0 * self.df
        dd_ifo = (self.data.conj() * self.data).real / self.psd  # (n_ifo, n_freq)
        hh_ifo = (signal.conj() * signal).real / self.psd[None, :, :]
        dh_ifo = (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :]

        if self._shape_per_detector:
            alpha_seg = self._backend.asarray(self._alpha_columns(theta))  # (N, nsegs, n_ifo)
            tail_seg = self._backend.asarray(self._tail_columns(theta))    # (N, nsegs, n_ifo)
            delta_seg = tail_seg if classic else alpha_seg * tail_seg
            with np.errstate(divide="ignore", invalid="ignore"):
                log_kve = self._backend.log_kve(self._lam_pd, alpha_seg * delta_seg)
                const_seg = (
                    self._lam_pd * xp.log(alpha_seg / delta_seg)
                    + self._C0_pd
                    - xp.log(2.0 * alpha_seg)
                    - log_kve
                )
            const = xp.sum(self._Nd_dev[None, :, None] * const_seg, axis=(1, 2))
            # (N, nsegs, n_ifo) -> (N, n_ifo, n_freq)
            alpha_f = xp.swapaxes(alpha_seg, 1, 2)[:, :, self._seg_of_freq]
            delta2_f = xp.swapaxes(delta_seg * delta_seg, 1, 2)[:, :, self._seg_of_freq]
            a_k = four_df * (dd_ifo[None, :, :] + hh_ifo)
            b_k = four_df * dh_ifo
            return a_k, b_k, alpha_f, delta2_f, const

        alpha_raw = self._backend.asarray(self._alpha_columns(theta))
        alpha_seg = (
            alpha_raw
            if self._ddims
            else xp.broadcast_to(alpha_raw, (theta.shape[0], self._nsegs))
        )
        tail_seg = self._backend.asarray(theta[:, self._hdims : self._ndims])
        delta_seg = tail_seg if classic else alpha_seg * tail_seg
        with np.errstate(divide="ignore", invalid="ignore"):
            log_kve = self._backend.log_kve(self._lam, alpha_seg * delta_seg)
            const_seg = (
                self._lam * xp.log(alpha_seg / delta_seg)
                + self._C0
                - xp.log(2.0 * alpha_seg)
                - log_kve
            )
        const = xp.sum(self._Nd_dev[None, :] * const_seg, axis=1)
        alpha_f = alpha_seg[:, self._seg_of_freq]
        delta2_f = (delta_seg * delta_seg)[:, self._seg_of_freq]
        a_k = four_df * xp.sum(dd_ifo[None, :, :] + hh_ifo, axis=1)
        b_k = four_df * xp.sum(dh_ifo, axis=1)
        return a_k, b_k, alpha_f, delta2_f, const

    def _hyperbolic_timemarg(self, theta, classic: bool, method: str | None = None):
        """Shared implementation for :meth:`hyperbolic_timemarg` / ``_classic_timemarg``."""
        theta = self._ensure_2d(theta)
        a_k, b_k, alpha_f, delta2_f, const = self._hyperbolic_timemarg_inputs(theta, classic)
        logl = self._time_marg.hyperbolic_log_marginal(
            a_k,
            b_k,
            alpha_f,
            delta2_f,
            const,
            per_detector=self._shape_per_detector,
            method=self._hyperbolic_time_method if method is None else method,
            k_peak=self._hyperbolic_time_k_peak,
            k_bg=self._hyperbolic_time_k_bg,
            time_chunk=self._hyperbolic_time_chunk,
        )
        return self._finish(logl)

    def hyperbolic_timemarg(self, theta, method: str | None = None):
        """Time-marginalized hyperbolic log-likelihood (alpha/ratio parameterization).

        Supports both shared and ``shape_per_detector=True`` noise models using
        either the deterministic two-stage IRLS-ZoomFFT active-set +
        CDF-stratified control-variate estimator (``method='hybrid'``) or
        chunked exact evaluation over all fine time nodes (``method='exact'``).
        """
        self._require_time_marg("hyperbolic_timemarg")
        return self._hyperbolic_timemarg(theta, classic=False, method=method)

    def hyperbolic_classic_timemarg(self, theta, method: str | None = None):
        """Time-marginalized hyperbolic log-likelihood (alpha/delta parameterization)."""
        self._require_time_marg("hyperbolic_classic_timemarg")
        return self._hyperbolic_timemarg(theta, classic=True, method=method)

    def sample_geocent_time(
        self,
        theta,
        kind: str = "gaussian",
        n_draws: int = 1,
        jitter: bool = True,
        rng=None,
        batch_size: int = 256,
        method: str | None = None,
    ):
        """Reconstruct conditional ``geocent_time`` draws ``p(t_c | theta, d)``.

        Parameters
        ----------
        theta : array_like, shape ``(N, ndim)`` or ``(ndim,)``
            Posterior samples produced with time marginalization enabled.
        kind : {'gaussian', 'whittle', 'hyperbolic', 'hyperbolic_classic'}, default 'gaussian'
            Likelihood family used during sampling.
        n_draws : int, default 1
            Number of conditional ``geocent_time`` draws per sample.
        jitter : bool, default True
            Add uniform sub-cell jitter ``U(-dt/2, +dt/2)`` strictly inside
            ``time_bounds``.
        rng : numpy.random.Generator or int, optional
            Random generator or seed.
        batch_size : int, default 256
            Chunk size over ``theta`` rows to bound memory usage.
        method : {'hybrid', 'exact'}, optional
            Override ``hyperbolic_time_method`` when ``kind`` is hyperbolic.

        Returns
        -------
        numpy.ndarray
            GPS ``geocent_time`` draws of shape ``(N,)`` (or ``(N, n_draws)``
            when ``n_draws > 1``; squeezed for a single 1-D input ``theta``).
        """
        self._require_time_marg("sample_geocent_time")
        valid_kinds = ("gaussian", "whittle", "hyperbolic", "hyperbolic_classic")
        if kind not in valid_kinds:
            raise ValueError(f"Unsupported kind {kind!r}; expected one of {valid_kinds}.")
        theta_arr = np.asarray(theta)
        was_1d = theta_arr.ndim == 1
        theta2 = self._ensure_2d(theta_arr)
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

        four_df = 4.0 * self.df
        n_rows = theta2.shape[0]
        chunks = []
        for start in range(0, n_rows, int(batch_size)):
            stop = min(start + int(batch_size), n_rows)
            th = theta2[start:stop]
            if kind in ("hyperbolic", "hyperbolic_classic"):
                a_k, b_k, alpha_f, delta2_f, const = self._hyperbolic_timemarg_inputs(
                    th, classic=(kind == "hyperbolic_classic")
                )
                chunks.append(
                    self._time_marg.sample_hyperbolic_times(
                        a_k,
                        b_k,
                        alpha_f,
                        delta2_f,
                        const,
                        per_detector=self._shape_per_detector,
                        method=self._hyperbolic_time_method if method is None else method,
                        k_peak=self._hyperbolic_time_k_peak,
                        k_bg=self._hyperbolic_time_k_bg,
                        time_chunk=self._hyperbolic_time_chunk,
                        n_draws=n_draws,
                        jitter=jitter,
                        rng=gen,
                    )
                )
            else:
                signal = self._signals_batch(th[:, : self._wfdims])
                g = four_df * self.xp.sum(
                    (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :], axis=1
                )
                if kind == "whittle":
                    g_w = self.xp.zeros_like(g)
                    for i, si in enumerate(self._segi):
                        level = self._backend.asarray(10.0 ** th[:, self._wfdims + i])[:, None]
                        g_w[:, si] = g[:, si] / level
                    g = g_w
                chunks.append(
                    self._time_marg.sample_times(g, n_draws=n_draws, jitter=jitter, rng=gen)
                )
        out = np.concatenate(chunks, axis=0)
        return out[0] if was_1d else out

    def gaussian_calmarg(self, theta):
        """Gaussian log-likelihood marginalized over detector calibration.

        Numerically marginalizes over the bank of precomputed calibration
        response curves supplied as ``calibration_bank`` at construction
        (shape ``(n_ifo, n_curves, n_freq)``, e.g. from
        :func:`hyperwave.detectors.make_calibration_bank`). This follows the LVK
        calibration-marginalization scheme (bilby's
        ``calibration_marginalization``) and adds **no** sampled dimensions.

        For curve ``C_k`` the Gaussian residual expands as

            log L_k = -1/2 <d,d> + Re<d, C_k h> - 1/2 <C_k h, C_k h>,

        evaluated for the whole walker batch in two einsums over the curve
        bank, then marginalized as ``logsumexp_k(log L_k) - log(n_curves)``.
        With a degenerate (zero-uncertainty) bank this reduces exactly to
        :meth:`gaussian`.
        """
        if self._time_marginalization:
            raise NotImplementedError(
                "gaussian_calmarg is not yet implemented with time_marginalization=True."
            )
        if self._cal_draws is None:
            raise RuntimeError(
                "gaussian_calmarg requires a calibration_bank passed to "
                "GWLikelihoods(...). Build one with "
                "hyperwave.detectors.make_calibration_bank(...)."
            )
        theta = self._ensure_2d(theta)
        signal = self._template_signals_batch(theta[:, : self._wfdims])  # (N, n_ifo, n_freq)
        four_df = 4.0 * self.df
        dh = four_df * (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :]
        hh = four_df * (signal.conj() * signal).real / self.psd[None, :, :]
        # Inner products contracted against every calibration curve at once.
        dh_arr = self.xp.einsum("nif,ikf->nk", dh, self._cal_draws)      # (N, n_curves)
        hh_arr = self.xp.einsum("nif,ikf->nk", hh, self._cal_abs2)       # (N, n_curves)
        const = self.xp.sum(self.yy_noise) + self._gauss_norm  # scalar  -1/2 <d,d> (+ norm)
        logl_k = const + dh_arr.real - 0.5 * hh_arr
        logl = self._logsumexp(logl_k, axis=1) - np.log(self._n_curves)
        logl = np.nan_to_num(
            self._prepare_outputs(logl),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return logl.squeeze()

    # -- calibration-marginalized whittle / hyperbolic --------------------
    #
    # Unlike the Gaussian case, these likelihoods are not quadratic in the
    # residual, so the calibration cannot be contracted away into a pair of
    # scalar inner products. Instead we form the per-curve, per-frequency
    # noise-weighted residual
    #
    #     yy_k[f] = 4 df sum_ifo |d - C_k h|^2 / Sn
    #             = 4 df sum_ifo (|d|^2 - 2 Re(d* h C_k) + |h|^2 |C_k|^2) / Sn,
    #
    # feed it through the usual per-segment kernel for every curve, and
    # marginalize with logsumexp. Curves are processed in chunks (``cal_chunk``)
    # with an online logsumexp so memory stays bounded at ``(N, chunk, n_freq)``.

    def _require_bank(self, name):
        if self._time_marginalization:
            raise NotImplementedError(
                f"{name} is not yet implemented with time_marginalization=True."
            )
        if self._cal_draws is None:
            raise RuntimeError(
                f"{name} requires a calibration_bank passed to GWLikelihoods(...). "
                "Build one with hyperwave.detectors.make_calibration_bank(...)."
            )
        if self._shape_per_detector:
            raise NotImplementedError(
                f"{name} is not yet implemented for shape_per_detector=True. "
                "Use the non-calmarg likelihood (hyperbolic / hyperbolic_classic) "
                "or run with the shared shape parameters."
            )

    def _calmarg(self, theta, kernel):
        """Marginalize ``kernel`` over the calibration curve bank.

        ``kernel(theta2, yy)`` maps a ``(N, K, n_freq)`` per-curve residual to a
        ``(N, K)`` log-likelihood; this returns the ``logsumexp_K - log(n)``
        marginal as a host array.
        """
        theta2 = self._ensure_2d(theta)
        signal = self._template_signals_batch(theta2[:, : self._wfdims])  # (N, n_ifo, n_freq)
        # Cross / power integrands, computed once and contracted per curve chunk.
        cross = (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :]   # (N, n_ifo, n_freq)
        power = (signal.conj() * signal).real / self.psd[None, :, :]             # (N, n_ifo, n_freq)
        dd = self.xp.sum((self.data.conj() * self.data).real / self.psd, axis=0)  # (n_freq,)
        four_df = 4.0 * self.df

        running = None
        for start in range(0, self._n_curves, self._cal_chunk):
            stop = min(start + self._cal_chunk, self._n_curves)
            cdraws = self._cal_draws[:, start:stop, :]
            cabs2 = self._cal_abs2[:, start:stop, :]
            a1 = self.xp.einsum("nif,ikf->nkf", cross, cdraws)   # (N, K, n_freq) complex
            a2 = self.xp.einsum("nif,ikf->nkf", power, cabs2)    # (N, K, n_freq) real
            yy = four_df * (dd[None, None, :] - 2.0 * a1.real + a2)
            ll = kernel(theta2, yy)                               # (N, K)
            block = self._logsumexp(ll, axis=1)                  # (N,)
            running = block if running is None else self.xp.logaddexp(running, block)

        logl = running - np.log(self._n_curves)
        logl = np.nan_to_num(
            self._prepare_outputs(logl),
            copy=True, nan=self._inf, posinf=self._inf, neginf=self._inf,
        )
        return logl.squeeze()

    def _whittle_kernel(self, theta, yy):
        """Per-segment whittle log-likelihood for ``yy`` of shape ``(N, K, n_freq)``."""
        ll = self.xp.zeros(yy.shape[:2])
        for i, si in enumerate(self._segi):
            level = self._backend.asarray(10.0 ** theta[:, self._wfdims + i])[:, None, None]
            const = 0.0 if self.whiten is None else 2 * self.logwhiten[None, None, si]
            ll = ll + self.xp.sum(
                -0.5 * yy[:, :, si] / level - self._nchannels * self.xp.log(level) + const,
                axis=-1,
            ).real
        return ll + self._gauss_norm

    def _hyperbolic_kernel(self, theta, yy, classic=False):
        """Per-segment hyperbolic log-likelihood for ``yy`` of shape ``(N, K, n_freq)``."""
        alpha = self._backend.asarray(self._alpha_columns(theta))
        tail = self._backend.asarray(theta[:, self._hdims :])  # ratio (classic=False) or delta
        ll = self.xp.zeros(yy.shape[:2])
        for i, si in enumerate(self._segi):
            alpha_i = alpha[:, i] if self._ddims else alpha[:, 0]
            delta_i = tail[:, i] if classic else alpha_i * tail[:, i]
            alpha_delta_i = alpha_i * delta_i

            log_kve = self._backend.log_kve(self._lam, alpha_delta_i)
            yy_seg = self.xp.maximum(self.xp.real(yy[:, :, si]), 0.0)
            delta_b = delta_i[:, None, None]
            term_quad = self.xp.sum(
                yy_seg / self.xp.maximum(self.xp.sqrt(delta_b ** 2 + yy_seg) + delta_b, 1e-300),
                axis=-1,
            )
            term_lambda = self._lam * self.xp.log(alpha_i / delta_i)
            term_rest = self._C0 - self.xp.log(2.0 * alpha_i) - log_kve
            ll = ll + self._Nd[i] * (term_lambda + term_rest)[:, None] - alpha_i[:, None] * term_quad
        return ll

    def whittle_calmarg(self, theta):
        """Calibration-marginalized per-segment whittle log-likelihood.

        Same parameter layout as :meth:`whittle_level` (calibration is
        marginalized, not sampled). With a degenerate bank reduces to it.
        """
        self._require_bank("whittle_calmarg")
        return self._calmarg(theta, self._whittle_kernel)

    def hyperbolic_calmarg(self, theta):
        """Calibration-marginalized hyperbolic log-likelihood (alpha/ratio form).

        Same parameter layout as :meth:`hyperbolic`. With a degenerate bank
        reduces to it.
        """
        self._require_bank("hyperbolic_calmarg")
        return self._calmarg(theta, lambda th, yy: self._hyperbolic_kernel(th, yy, classic=False))

    def hyperbolic_classic_calmarg(self, theta):
        """Calibration-marginalized hyperbolic log-likelihood (alpha/delta form).

        Same parameter layout as :meth:`hyperbolic_classic`. With a degenerate
        bank reduces to it.
        """
        self._require_bank("hyperbolic_classic_calmarg")
        return self._calmarg(theta, lambda th, yy: self._hyperbolic_kernel(th, yy, classic=True))

    # -- calibration decision diagnostics --------------------------------
    #
    # Two cheap (no-sampling) per-event screens to decide whether running the
    # expensive *_calmarg likelihood is worth it, and if so with how many curves:
    #   * calibration_worth_it : Fisher / Cutler-Vallisneri systematic-bias ratio
    #     sigma_sys / sigma_stat per parameter. >~0.2 -> calibration matters.
    #   * calibration_ess      : effective sample size of the marginalization;
    #     small ESS -> the bank under-samples the prior, raise n_curves.

    def _per_curve_loglike(self, theta, kind):
        """Per-curve log-likelihood ``logL_k`` of shape ``(N, n_curves)`` (no chunking).

        Used by the diagnostics, which need the full per-curve array at one (or a
        few) ``theta`` rather than the marginalized scalar.
        """
        theta = self._ensure_2d(theta)
        signal = self._template_signals_batch(theta[:, : self._wfdims])  # (N, n_ifo, n_freq)
        four_df = 4.0 * self.df
        if kind == "gaussian":
            dh = four_df * (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :]
            hh = four_df * (signal.conj() * signal).real / self.psd[None, :, :]
            dh_arr = self.xp.einsum("nif,ikf->nk", dh, self._cal_draws)
            hh_arr = self.xp.einsum("nif,ikf->nk", hh, self._cal_abs2)
            return self.xp.sum(self.yy_noise) + dh_arr.real - 0.5 * hh_arr
        cross = (self.data.conj()[None, :, :] * signal) / self.psd[None, :, :]
        power = (signal.conj() * signal).real / self.psd[None, :, :]
        dd = self.xp.sum((self.data.conj() * self.data).real / self.psd, axis=0)
        a1 = self.xp.einsum("nif,ikf->nkf", cross, self._cal_draws)
        a2 = self.xp.einsum("nif,ikf->nkf", power, self._cal_abs2)
        yy = four_df * (dd[None, None, :] - 2.0 * a1.real + a2)
        if kind == "whittle":
            return self._whittle_kernel(theta, yy)
        if kind == "hyperbolic":
            return self._hyperbolic_kernel(theta, yy, classic=False)
        if kind == "hyperbolic_classic":
            return self._hyperbolic_kernel(theta, yy, classic=True)
        raise ValueError(
            f"unknown kind {kind!r}; expected gaussian/whittle/hyperbolic/hyperbolic_classic."
        )

    def calibration_ess(self, theta, kind="gaussian"):
        """Effective sample size of the calibration marginalization at ``theta``.

        ``ESS = 1 / sum_k w_k^2`` with ``w_k = softmax_k(logL_k)`` — how many of
        the ``n_curves`` bank curves effectively carry the marginalization
        weight. A small ESS (rule of thumb: below a few hundred) means the bank
        under-samples the calibration prior and the marginal likelihood is noisy
        / biased low, so ``n_curves`` should be raised. ``ESS`` equals
        ``n_curves`` for a degenerate (zero-uncertainty) bank.

        ``kind`` selects the likelihood; for the non-Gaussian kinds ``theta``
        must include the noise-shape parameters (same layout as the matching
        ``*_calmarg`` method). Returns ESS per walker if ``theta`` is batched.
        """
        self._require_bank("calibration_ess")
        logl_k = self._per_curve_loglike(theta, kind)            # (N, n_curves)
        m = self.xp.max(logl_k, axis=1, keepdims=True)
        w = self.xp.exp(logl_k - m)
        w = w / self.xp.sum(w, axis=1, keepdims=True)
        ess = 1.0 / self.xp.sum(w * w, axis=1)
        return self._prepare_outputs(ess).squeeze()

    def _cv_inner(self, a, b):
        """Real noise-weighted inner product over ``(n_ifo, n_freq)``: ``4 df Re sum conj(a) b / Sn``."""
        val = 4.0 * self.df * self.xp.real(self.xp.sum((a.conj() * b) / self.psd))
        return float(self._backend.to_numpy(val)) if self._use_gpu else float(val)

    def calibration_worth_it(
        self, theta, params_of_interest=None, rel_step=1e-5, abs_step=1e-7, threshold=0.2
    ):
        """Forecast whether calibration marginalization is worth it at ``theta``.

        Linear (Fisher / Cutler-Vallisneri) screen, no sampling. For each science
        parameter it compares the calibration-induced systematic spread to the
        statistical width::

            Gamma_ij      = (d_i h | d_j h)                      # Fisher matrix
            sigma_stat_i  = sqrt((Gamma^-1)_ii)                  # statistical width
            dtheta_k      = Gamma^-1 (d h | (C_k - 1) h)         # bias from ignoring curve C_k
            sigma_sys_i   = std_k(dtheta_k,i)                    # calibration systematic
            R_i           = sigma_sys_i / sigma_stat_i

        ``R >~ threshold`` (default 0.2) for any parameter of interest means the
        calibration error is a non-negligible fraction of the statistical error,
        so the (expensive) ``*_calmarg`` likelihood is worth running; ``R << 0.1``
        everywhere means it only widens posteriors imperceptibly and can be
        skipped. Waveform derivatives use central finite differences with step
        ``rel_step*|theta_i| + abs_step`` — evaluate at a representative best-fit
        point; parameters pinned at a boundary (e.g. ``cos_tilt = 1``) give
        unreliable Fisher entries (regularized via pseudo-inverse).

        Returns a dict with per-parameter ``R``/``sigma_stat``/``sigma_sys``, the
        ``max_ratio`` over ``params_of_interest`` (default: all), and a
        ``worth_it`` boolean.
        """
        self._require_bank("calibration_worth_it")
        theta = np.atleast_1d(np.asarray(theta, dtype=float))[: self._wfdims]
        names = list(self._template.parameters)
        nwf = self._wfdims

        def waveform(th):
            return self._backend.asarray(
                self._template.make_injections_to_ifo_batch(th[None, :])[0]
            )  # (n_ifo, n_freq)

        h0 = waveform(theta)
        derivs = []
        for i in range(nwf):
            step = rel_step * abs(theta[i]) + abs_step
            tp = theta.copy()
            tp[i] += step
            tm = theta.copy()
            tm[i] -= step
            derivs.append((waveform(tp) - waveform(tm)) / (2.0 * step))

        gamma = np.zeros((nwf, nwf))
        for i in range(nwf):
            for j in range(i, nwf):
                gamma[i, j] = gamma[j, i] = self._cv_inner(derivs[i], derivs[j])
        ginv = np.linalg.pinv(gamma)
        sigma_stat = np.sqrt(np.clip(np.diag(ginv), 0.0, None))

        # Systematic shift per curve, vectorised over the bank (chunked).
        D = self.xp.stack(derivs, axis=0)                 # (nwf, n_ifo, n_freq)
        Dw = D.conj() / self.psd[None, :, :]
        b = np.zeros((self._n_curves, nwf))
        for start in range(0, self._n_curves, self._cal_chunk):
            stop = min(start + self._cal_chunk, self._n_curves)
            dH = (self._cal_draws[:, start:stop, :] - 1.0) * h0[:, None, :]  # (n_ifo, K, n_freq)
            bb = 4.0 * self.df * self.xp.real(self.xp.einsum("jif,ikf->kj", Dw, dH))
            b[start:stop] = self._backend.to_numpy(bb) if self._use_gpu else np.asarray(bb)
        dtheta = b @ ginv                                  # (n_curves, nwf), ginv symmetric
        sigma_sys = dtheta.std(axis=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(sigma_stat > 0, sigma_sys / sigma_stat, np.inf)

        ratios = {
            names[i]: {
                "R": float(ratio[i]),
                "sigma_stat": float(sigma_stat[i]),
                "sigma_sys": float(sigma_sys[i]),
            }
            for i in range(nwf)
        }
        poi = [p for p in (params_of_interest or names) if p in ratios]
        max_ratio = max((ratios[p]["R"] for p in poi), default=0.0)
        return {
            "ratios": ratios,
            "params_of_interest": poi,
            "max_ratio": float(max_ratio),
            "worth_it": bool(max_ratio >= threshold),
            "threshold": float(threshold),
        }

    # -- calibration SAMPLING (Method A) ---------------------------------
    #
    # Instead of marginalizing over a fixed bank, the spline calibration nodes
    # are sampled as extra dimensions, appended LAST in ``theta``:
    #     theta = [ physics params | (noise-shape params) | calibration nodes ]
    # with ``calibration nodes`` ordered ``recalib_{ifo}_amplitude_{0..n-1}``
    # then ``recalib_{ifo}_phase_{0..n-1}`` per detector (use
    # :func:`hyperwave.inference.calibration_node_priors` to build matching
    # priors in the same order). Each walker gets its own response C(f), applied
    # to the template; the rest of the likelihood is the usual per-segment math.
    # With all nodes at zero (C == 1) this reduces exactly to the base method.

    def _require_spline(self, name):
        if self._time_marginalization:
            raise NotImplementedError(
                f"{name} is not yet implemented with time_marginalization=True."
            )
        if self._cal_spline is None:
            raise RuntimeError(
                f"{name} requires cal_n_nodes to be set on GWLikelihoods(...). "
                "Pass cal_n_nodes=<int> (and matching calibration_node_priors)."
            )
        if self._shape_per_detector:
            raise NotImplementedError(
                f"{name} is not yet implemented for shape_per_detector=True. "
                "Use the non-calsample likelihood (hyperbolic / hyperbolic_classic) "
                "or run with the shared shape parameters."
            )

    def _calibration_factor(self, cal):
        """Per-walker response ``C(f)`` from sampled nodes ``cal`` of shape ``(N, caldims)``.

        Returns ``(N, n_ifo, n_freq)`` complex.
        """
        n = cal.shape[0]
        nn = self._cal_spline.n_nodes
        c4 = np.asarray(cal).reshape(n, self._nchannels, 2, nn)
        return self._backend.asarray(self._cal_spline.factor(c4[:, :, 0, :], c4[:, :, 1, :]))

    def _calsample_yy(self, theta):
        """Split ``theta`` into physics/cal, apply ``C(f)``, return ``(phys, yy)``.

        ``yy = 4 df sum_ifo |d - C h|^2 / Sn`` of shape ``(N, n_freq)``; ``phys``
        is ``theta`` with the calibration columns stripped (the layout the base
        kernels expect).
        """
        phys = theta[:, : -self._caldims]
        cal = theta[:, -self._caldims :]
        signal = self._template_signals_batch(phys[:, : self._wfdims])
        signal = signal * self._calibration_factor(cal)
        residual = self.data[None, :, :] - signal
        yy = (residual.conj() * residual) / self.psd[None, :, :]
        return phys, 4.0 * self.df * self.xp.real(self.xp.sum(yy, axis=1))

    def _finish(self, logl):
        logl = np.nan_to_num(
            self._prepare_outputs(logl),
            copy=True, nan=self._inf, posinf=self._inf, neginf=self._inf,
        )
        return logl.squeeze()

    def gaussian_calsample(self, theta):
        """Gaussian log-likelihood with sampled calibration nodes (Method A)."""
        self._require_spline("gaussian_calsample")
        _, yy = self._calsample_yy(self._ensure_2d(theta))
        return self._finish(-0.5 * self.xp.sum(yy, axis=-1) + self._gauss_norm)

    def whittle_calsample(self, theta):
        """Per-segment whittle log-likelihood with sampled calibration nodes."""
        self._require_spline("whittle_calsample")
        phys, yy = self._calsample_yy(self._ensure_2d(theta))
        return self._finish(self._whittle_kernel(phys, yy[:, None, :])[:, 0])

    def hyperbolic_calsample(self, theta):
        """Hyperbolic (alpha/ratio) log-likelihood with sampled calibration nodes."""
        self._require_spline("hyperbolic_calsample")
        phys, yy = self._calsample_yy(self._ensure_2d(theta))
        return self._finish(self._hyperbolic_kernel(phys, yy[:, None, :], classic=False)[:, 0])

    def hyperbolic_classic_calsample(self, theta):
        """Hyperbolic (alpha/delta) log-likelihood with sampled calibration nodes."""
        self._require_spline("hyperbolic_classic_calsample")
        phys, yy = self._calsample_yy(self._ensure_2d(theta))
        return self._finish(self._hyperbolic_kernel(phys, yy[:, None, :], classic=True)[:, 0])

    def whittle_level(self, theta):
        if self._time_marginalization:
            return self.whittle_timemarg(theta)
        theta = self._ensure_2d(theta)
        self.yy = self._get_yy(p=theta[:, : self._wfdims])

        likelihood = self.xp.zeros((theta.shape[0], len(self._segi)))
        for i, si in enumerate(self._segi):
            level = self._backend.asarray(10.0 ** theta[:, self._wfdims + i])[:, None]
            const = 0.0 if self.whiten is None else 2 * self.logwhiten[si]
            likelihood[:, i] = self.xp.sum(
                -0.5 * self.yy[:, si] / level - self._nchannels * self.xp.log(level) + const,
                axis=-1,
            ).real

        likelihood = np.nan_to_num(
            self._prepare_outputs(self.xp.sum(likelihood, axis=-1) + self._gauss_norm),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return likelihood.squeeze()

    def _hyperbolic_per_detector(self, theta, classic):
        """Per-detector hyperbolic log-likelihood (sum of independent MVH_2 per ifo).

        Used when ``shape_per_detector=True``. Each interferometer is modeled as
        its own bivariate-MVH (one complex frequency channel), with its own
        ``α``, ``δ``; the total log-likelihood is the sum over detectors and
        segments. Reduces to the standard single-detector hyperbolic likelihood
        when ``n_ifo == 1``.
        """
        theta = self._ensure_2d(theta)
        alpha = self._backend.asarray(self._alpha_columns(theta))  # (N, nsegs, n_ifo)
        tail = self._backend.asarray(self._tail_columns(theta))    # (N, nsegs, n_ifo)
        self.yy_pd = self._get_yy_per_ifo(p=theta[:, : self._wfdims])  # (N, n_ifo, n_freq)

        likelihood = self.xp.zeros((theta.shape[0], len(self._segi)))
        for i, si in enumerate(self._segi):
            alpha_i = alpha[:, i, :]                       # (N, n_ifo)
            delta_i = tail[:, i, :] if classic else alpha_i * tail[:, i, :]
            alpha_delta_i = alpha_i * delta_i              # (N, n_ifo)

            log_kve = self._backend.log_kve(self._lam_pd, alpha_delta_i)  # (N, n_ifo)
            # yy_pd[:, :, si] is (N, n_ifo, len(si)); broadcast δ_i (N, n_ifo, 1).
            yy_seg = self.xp.maximum(self.xp.real(self.yy_pd[:, :, si]), 0.0)
            delta_b = delta_i[:, :, None]
            term_quad = self.xp.sum(
                yy_seg / self.xp.maximum(self.xp.sqrt(delta_b ** 2 + yy_seg) + delta_b, 1e-300),
                axis=-1,
            )                                              # (N, n_ifo)
            term_lambda = self._lam_pd * self.xp.log(alpha_i / delta_i)        # (N, n_ifo)
            term_rest = self._C0_pd - self.xp.log(2.0 * alpha_i) - log_kve     # (N, n_ifo)

            ll_seg = self._Nd[i] * (term_lambda + term_rest) - alpha_i * term_quad
            likelihood[:, i] = self.xp.sum(ll_seg, axis=-1)  # sum over ifo

        likelihood = self.xp.nan_to_num(
            self.xp.sum(likelihood, axis=-1),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return self._prepare_outputs(likelihood).squeeze()

    def hyperbolic(self, theta):
        if self._time_marginalization:
            return self.hyperbolic_timemarg(theta)
        if self._shape_per_detector:
            return self._hyperbolic_per_detector(theta, classic=False)
        theta = self._ensure_2d(theta)
        alpha = self._backend.asarray(self._alpha_columns(theta))
        ratio = self._backend.asarray(theta[:, self._hdims :])
        self.yy = self._get_yy(p=theta[:, : self._wfdims])

        likelihood = self.xp.zeros((theta.shape[0], len(self._segi)))
        for i, si in enumerate(self._segi):
            alpha_i = alpha[:, i] if self._ddims else alpha[:, 0]
            ratio_i = ratio[:, i]
            delta_i = alpha_i * ratio_i
            alpha_delta_i = alpha_i * delta_i

            log_kve = self._backend.log_kve(self._lam, alpha_delta_i)
            yy_seg = self.xp.maximum(self.xp.real(self.yy[:, si]), 0.0)
            delta_b = delta_i[:, None]
            term_quad = self.xp.sum(
                yy_seg / self.xp.maximum(self.xp.sqrt(delta_b ** 2 + yy_seg) + delta_b, 1e-300),
                axis=-1,
            )
            term_lambda = self._lam * self.xp.log(alpha_i / delta_i)
            term_rest = self._C0 - self.xp.log(2.0 * alpha_i) - log_kve

            likelihood[:, i] = self._Nd[i] * (term_lambda + term_rest) - alpha_i * term_quad

        likelihood = self.xp.nan_to_num(
            self.xp.sum(likelihood, axis=-1),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return self._prepare_outputs(likelihood).squeeze()

    def hyperbolic_classic(self, theta):
        if self._time_marginalization:
            return self.hyperbolic_classic_timemarg(theta)
        if self._shape_per_detector:
            return self._hyperbolic_per_detector(theta, classic=True)
        theta = self._ensure_2d(theta)
        alpha = self._backend.asarray(self._alpha_columns(theta))
        delta = self._backend.asarray(theta[:, self._hdims :])
        self.yy = self._get_yy(p=theta[:, : self._wfdims])

        likelihood = self.xp.zeros((theta.shape[0], len(self._segi)))
        for i, si in enumerate(self._segi):
            alpha_i = alpha[:, i] if self._ddims else alpha[:, 0]
            delta_i = delta[:, i]
            alpha_delta_i = alpha_i * delta_i

            log_kve = self._backend.log_kve(self._lam, alpha_delta_i)
            yy_seg = self.xp.maximum(self.xp.real(self.yy[:, si]), 0.0)
            delta_b = delta_i[:, None]
            term_quad = self.xp.sum(
                yy_seg / self.xp.maximum(self.xp.sqrt(delta_b ** 2 + yy_seg) + delta_b, 1e-300),
                axis=-1,
            )
            term_lambda = self._lam * self.xp.log(alpha_i / delta_i)
            term_rest = self._C0 - self.xp.log(2.0 * alpha_i) - log_kve

            likelihood[:, i] = self._Nd[i] * (term_lambda + term_rest) - alpha_i * term_quad

        likelihood = self.xp.nan_to_num(
            self.xp.sum(likelihood, axis=-1),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return self._prepare_outputs(likelihood).squeeze()


__all__ = ["GWLikelihoods", "gpu_backend_available"]
