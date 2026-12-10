"""Time-domain Gaussian and block-hyperbolic likelihoods with GPU support.

Nothing in the likelihood evaluation path touches an FFT:

* Detector strain and projected time-domain templates are whitened in the time
  domain by causal AR(p) prediction-error filters
  (:class:`~hyperwave.detectors.whitening.ARWhitener`) or exact Toeplitz
  Cholesky factors (:class:`~hyperwave.detectors.whitening.ToeplitzWhitener`),
  yielding unit-variance i.i.d. innovations ``e_k = (W(d - h))_k`` on the
  analysis set ``t >= p``.
* :meth:`TDGWLikelihoods.gaussian` evaluates the exact conditional time-domain
  Gaussian log-likelihood ``-1/2 sum e_k^2 - (n_ifo * n / 2) ln(2 pi)``.
* :meth:`TDGWLikelihoods.hyperbolic_classic`, :meth:`TDGWLikelihoods.hyperbolic`,
  and :meth:`TDGWLikelihoods.hyperbolic_fixed` partition the whitened series
  into contiguous blocks of ``M = block_size`` consecutive samples and apply
  the symmetric multivariate hyperbolic density of dimension ``D = M``
  (per-detector independent blocks, default) or ``D = M * n_ifo``
  (network-combined blocks), with order ``lambda = (D + 1) / 2``::

      ln p(e_j | alpha, delta) =
          lambda * ln(alpha / delta) + (1 - D)/2 * ln(2 pi) - ln(2 alpha)
          - ln kve(lambda, alpha * delta)
          - alpha * r_j^2 / (delta + sqrt(delta^2 + r_j^2))

  Written in the cancellation-free exponentially-scaled Bessel form with a
  3-term Hankel asymptotic expansion for large ``alpha * delta``, so the
  Gaussian limit ``alpha = delta -> inf`` reproduces :meth:`gaussian` to
  ``~1e-8`` without overflow or NaN.
* Optional numerical **distance marginalization** (``*_distmarg``) exploits the
  exact block quadratic decomposition ``r_j^2(a) = D_j - 2 a C_j + a^2 H_j``
  to marginalize ``luminosity_distance`` over a prior grid with zero extra
  waveform calls — for both Gaussian and block-hyperbolic likelihoods — and
  :meth:`TDGWLikelihoods.sample_luminosity_distance` reconstructs conditional
  distance draws.

All public likelihood callables obey HyperWave's batch contract
``(N, ndim) -> (N,)`` and run on NumPy (CPU) or CuPy (GPU) via
:class:`~hyperwave.likelihoods.base.BaseLikelihood`.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..backends import gpu_backend_available
from .base import BaseLikelihood

LN2PI = float(np.log(2.0 * np.pi))


def _log_kve_xp(backend, lam: float, x):
    """Backend-agnostic, overflow-safe ``ln(K_lam(x) * exp(x))`` for ``x > 0``.

    Uses ``backend.kve`` below ``x_thresh`` and the 3-term Hankel asymptotic
    series above ``x_thresh`` so large ``alpha * delta`` (approaching the
    Gaussian limit) never returns ``NaN``. Non-positive inputs map to ``NaN``.
    """
    xp = backend.xp
    x = backend.asarray(x, dtype=float)
    mu = 4.0 * float(lam) * float(lam)
    # Keep (mu - 1) / (8 x) <= ~0.0125 in the asymptotic region while staying
    # well below scipy.special.kve's overflow/NaN ceiling (~1e9).
    x_thresh = max(1e6, min(1e8, 10.0 * mu))

    pos = x > 0.0
    small_mask = pos & (x < x_thresh)
    large_mask = pos & (x >= x_thresh)

    out = xp.full(x.shape, np.nan, dtype=float)
    if bool(xp.any(small_mask)):
        xs = xp.where(small_mask, x, 1.0)
        vals_small = xp.log(backend.kve(float(lam), xs))
        out = xp.where(small_mask, vals_small, out)
    if bool(xp.any(large_mask)):
        xl = xp.where(large_mask, x, x_thresh)
        z = 8.0 * xl
        s = (
            (mu - 1.0) / z
            + (mu - 1.0) * (mu - 9.0) / (2.0 * z * z)
            + (mu - 1.0) * (mu - 9.0) * (mu - 25.0) / (6.0 * z * z * z)
        )
        vals_large = 0.5 * xp.log(np.pi / (2.0 * xl)) + xp.log1p(s)
        out = xp.where(large_mask, vals_large, out)
    return out


def log_kve(lam: float, x) -> np.ndarray | float:
    """Host (NumPy) stable ``ln(K_lam(x) * exp(x))`` with Hankel asymptotics."""
    from ..backends import get_array_backend

    arr = np.asarray(x, dtype=float)
    res = _log_kve_xp(get_array_backend(gpu=False), lam, np.atleast_1d(arr))
    return float(res[0]) if arr.ndim == 0 else np.asarray(res)


def hyperbolic_block_logpdf(
    r2, alpha, delta, block_dim: int, *, backend=None
):
    """Symmetric ``block_dim``-D multivariate hyperbolic log-density on ``r^2``.

    Cancellation-free formulation matching the exact Gaussian limit as
    ``alpha = delta -> inf``.
    """
    if backend is None:
        from ..backends import get_array_backend

        backend = get_array_backend(gpu=False)
    xp = backend.xp

    D = int(block_dim)
    lam = 0.5 * (D + 1.0)
    c0 = 0.5 * (1.0 - D) * LN2PI

    r2_a = backend.asarray(r2, dtype=float)
    a = backend.asarray(alpha, dtype=float)
    d = backend.asarray(delta, dtype=float)

    valid = (a > 0.0) & (d > 0.0)
    a_safe = xp.where(valid, a, 1.0)
    d_safe = xp.where(valid, d, 1.0)
    ad = a_safe * d_safe

    lkve = _log_kve_xp(backend, lam, ad)
    norm = lam * xp.log(a_safe / d_safe) + c0 - xp.log(2.0 * a_safe) - lkve
    penalty = a_safe * r2_a / (d_safe + xp.sqrt(d_safe * d_safe + xp.maximum(r2_a, 0.0)))
    return xp.where(valid, norm - penalty, np.nan)


def fit_td_hyperbolic_shape(
    r2, block_dim: int, x0: tuple[float, float] = (3.0, 3.0)
) -> tuple[float, float]:
    """Maximum-likelihood ``(alpha, delta)`` fit on block squared norms ``r^2``.

    Optimizes in ``(ln alpha, ln delta)`` with two Nelder-Mead starts (a
    heavy-tailed start ``x0`` and a near-Gaussian start scaled with
    ``sqrt(block_dim)``).
    """
    r2_arr = np.asarray(r2, dtype=float).ravel()
    D = int(block_dim)
    if r2_arr.size == 0:
        raise ValueError("Cannot fit hyperbolic shape on an empty r2 array.")

    def neg_ll(lp):
        # Guard against exp overflow in unconstrained Nelder-Mead excursions.
        if lp[0] > 30.0 or lp[1] > 30.0 or lp[0] < -30.0 or lp[1] < -30.0:
            return 1e300
        alpha, delta = float(np.exp(lp[0])), float(np.exp(lp[1]))
        val = -float(np.sum(hyperbolic_block_logpdf(r2_arr, alpha, delta, D)))
        return val if np.isfinite(val) else 1e300

    best = None
    g_start = 10.0 * float(np.sqrt(D))
    for start in (x0, (g_start, g_start)):
        res = minimize(
            neg_ll,
            np.log(np.asarray(start, dtype=float)),
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 6000},
        )
        if best is None or res.fun < best.fun:
            best = res
    return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


def _partition_blocks(n_blocks: int, nsegs: int) -> tuple[list[np.ndarray], list[int]]:
    """Partition ``n_blocks`` contiguous time blocks into ``nsegs`` segments."""
    n_blocks = int(n_blocks)
    nsegs = int(nsegs)
    if nsegs < 1:
        raise ValueError(f"nsegs must be >= 1; got {nsegs}.")
    if n_blocks < nsegs:
        raise ValueError(
            f"Number of time blocks ({n_blocks}) must be >= nsegs ({nsegs})."
        )
    edges = np.linspace(0, n_blocks, nsegs + 1, dtype=int)
    segi = [np.arange(int(edges[i]), int(edges[i + 1]), dtype=int) for i in range(nsegs)]
    nd = [int(s.size) for s in segi]
    return segi, nd


def _normalize_whiteners(whiteners, n_ifo: int) -> list:
    if isinstance(whiteners, (list, tuple)):
        if len(whiteners) != n_ifo:
            raise ValueError(
                f"Expected {n_ifo} whiteners (one per detector); got {len(whiteners)}."
            )
        return list(whiteners)
    return [whiteners for _ in range(n_ifo)]


def _build_distance_grid(
    distance_bounds: tuple[float, float],
    n_grid: int,
    prior_fn=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-uniform midpoint quadrature grid on ``[d_min, d_max]``.

    Returns ``(d_grid, log_weights, log_du)`` where ``log_weights`` includes
    the Jacobian ``d_L`` from ``dd_L = d_L d(ln d_L)`` and is normalized so
    ``logsumexp(log_weights) == 0``.
    """
    d_min, d_max = float(distance_bounds[0]), float(distance_bounds[1])
    if not (np.isfinite(d_min) and np.isfinite(d_max) and 0.0 < d_min < d_max):
        raise ValueError(
            f"distance_bounds must satisfy 0 < d_min < d_max; got ({d_min}, {d_max})."
        )
    n_grid = int(n_grid)
    if n_grid < 2:
        raise ValueError(f"distance_n_grid must be >= 2; got {n_grid}.")

    u_min, u_max = np.log(d_min), np.log(d_max)
    du = (u_max - u_min) / n_grid
    u_grid = u_min + (np.arange(n_grid, dtype=float) + 0.5) * du
    d_grid = np.exp(u_grid)

    if prior_fn is None:
        # Volumetric Euclidean prior p(d_L) propto d_L^2 on [d_min, d_max].
        log_p = 2.0 * u_grid
    else:
        log_p = np.asarray(prior_fn(d_grid), dtype=float)
        if log_p.shape != d_grid.shape:
            raise ValueError(
                f"distance_prior_fn must return shape {d_grid.shape}; got {log_p.shape}."
            )

    # Change of variables dd_L = d_L du -> add u_grid = ln(d_L) + ln(du).
    log_w = log_p + u_grid + np.log(du)
    m = float(np.max(log_w))
    log_w = log_w - (m + np.log(np.sum(np.exp(log_w - m))))
    return d_grid, log_w, u_grid


class TDGWLikelihoods(BaseLikelihood):
    """Batched time-domain GW likelihoods (Gaussian and block-hyperbolic).

    Parameters
    ----------
    data : array_like, shape ``(n_ifo, n_samples)`` or ``(n_samples,)``
        Raw time-domain detector strain arrays.
    whiteners : whitener or sequence of whiteners
        One :class:`~hyperwave.detectors.whitening.ARWhitener` or
        :class:`~hyperwave.detectors.whitening.ToeplitzWhitener` per detector
        (a single whitener is broadcast to all detectors).
    ifos_list : sequence of str
        Detector names matching the leading axis of ``data``.
    template : TDTemplate or TDGW (or compatible stub)
        Time-domain template exposing ``parameters`` and either
        ``whitened_batch`` or ``make_injections_to_ifo_batch``.
    block_size : int, default 1
        Number ``M`` of consecutive whitened samples grouped into each
        multivariate hyperbolic block (``lambda = (D + 1) / 2``). ``M = 1`` is
        per-sample 1-D hyperbolic; ``M ~ 10..20`` (5-10 ms at 2048 Hz) matches
        short blip/glitch durations and strongly suppresses localized glitches.
    nsegs : int, default 1
        Number of contiguous time segments sharing hyperbolic shape parameters
        (or noise levels in :meth:`gaussian_level`). Defaults to ``1``
        (stationary noise model across the segment).
    ddims : bool, default True
        When True, each segment has its own ``alpha_i`` and ``delta_i`` (or
        ``ratio_i``); when False, one ``alpha`` is shared across all ``nsegs``
        segments. Matches :class:`GWLikelihoods` conventions.
    shape_per_detector : bool, default False
        When True, sample ``(alpha, delta)`` (or ``ratio``) *per detector* and
        per segment in segment-major order
        ``(seg0_ifo0, seg0_ifo1, ..., seg1_ifo0, ...)``. Requires
        ``ddims=True`` and ``combine_detectors=False``.
    combine_detectors : bool, default False
        When False (default), each detector's ``M``-sample block is modeled as
        an independent ``M``-D multivariate hyperbolic vector (protecting a
        clean detector from an incoherent glitch in another detector). When
        True (requires ``shape_per_detector=False``), all detectors at block
        ``j`` are combined into a single ``(M * n_ifo)``-D block vector,
        directly mirroring FD :class:`GWLikelihoods`.
    fixed_shape : tuple or array_like, optional
        Optional fixed ``(alpha, delta)`` (or per-segment / per-detector shapes)
        for :meth:`hyperbolic_fixed`. If omitted when :meth:`hyperbolic_fixed`
        is called, shapes are fitted by ML on the noise-only blocks (``h = 0``)
        and cached.
    distance_bounds : tuple of (float, float), optional
        Optional ``(d_min, d_max)`` [Mpc] enabling numerical distance
        marginalization (``*_distmarg`` and :meth:`sample_luminosity_distance`).
    distance_prior_fn : callable, optional
        Callable ``f(d_grid) -> log p(d_L)`` (up to a constant) on the distance
        grid. Defaults to volumetric ``p(d_L) propto d_L^2``.
    distance_n_grid : int, default 128
        Number of log-spaced midpoint quadrature nodes for distance
        marginalization.
    dist_chunk : int, default 32
        Chunk size over distance grid nodes for memory-bounded hyperbolic
        distance marginalization.
    gpu : bool, default False
        Run residual and likelihood reductions on CuPy when available.
    infs : float, default -1e300
        Sentinel log-likelihood returned for invalid / out-of-domain proposals.
    """

    def __init__(
        self,
        data,
        whiteners,
        ifos_list,
        template,
        *,
        block_size: int = 1,
        nsegs: int = 1,
        ddims: bool = True,
        shape_per_detector: bool = False,
        combine_detectors: bool = False,
        fixed_shape=None,
        distance_bounds: tuple[float, float] | None = None,
        distance_prior_fn=None,
        distance_n_grid: int = 128,
        dist_chunk: int = 32,
        gpu: bool = False,
        infs: float = -1e300,
    ):
        self._init_backend(gpu=gpu)

        self._template = template
        if getattr(self._template, "parameters", None) is None:
            raise TypeError("Template must define its `parameters` list.")
        self._wfdims = len(self._template.parameters)

        self.ifos = [str(d) for d in ifos_list]
        self._nchannels = len(self.ifos)
        data_arr = np.asarray(data, dtype=float)
        if data_arr.ndim == 1:
            data_arr = data_arr[None, :]
        if data_arr.ndim != 2 or data_arr.shape[0] != self._nchannels:
            raise ValueError(
                f"data must have shape ({self._nchannels}, n_samples); got {data_arr.shape}."
            )
        self.n_samples = int(data_arr.shape[1])
        self.whiteners = _normalize_whiteners(whiteners, self._nchannels)
        self.p_max = max(int(w.order) for w in self.whiteners)
        if self.n_samples <= self.p_max:
            raise ValueError(
                f"Segment length ({self.n_samples}) must exceed max whitener order ({self.p_max})."
            )

        self.block_size = int(block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1; got {self.block_size}.")
        n_raw = self.n_samples - self.p_max
        self.n_blocks = n_raw // self.block_size
        if self.n_blocks < 1:
            raise ValueError(
                f"Analysis length ({n_raw}) is smaller than block_size ({self.block_size})."
            )
        # Drop any partial-block remainder at the START of the analysis window
        # (pre-signal) so Gaussian and block-hyperbolic operate on the exact
        # same sample set.
        self.block_offset = n_raw - self.n_blocks * self.block_size
        self.analysis_start = self.p_max + self.block_offset
        self.n_analysis = self.n_blocks * self.block_size

        self._nsegs = int(nsegs)
        self._ddims = bool(ddims)
        self._shape_per_detector = bool(shape_per_detector)
        self._combine_detectors = bool(combine_detectors)
        self._inf = float(infs)

        if self._shape_per_detector and not self._ddims:
            raise NotImplementedError(
                "shape_per_detector=True requires ddims=True "
                "(per-detector x per-segment alpha, delta)."
            )
        if self._shape_per_detector and self._combine_detectors:
            raise ValueError(
                "shape_per_detector=True cannot be combined with combine_detectors=True."
            )

        # Effective block dimension D and MVH constants.
        self._block_dim = (
            self.block_size * self._nchannels if self._combine_detectors else self.block_size
        )
        self._lam = 0.5 * (self._block_dim + 1.0)
        self._C0 = 0.5 * (1.0 - self._block_dim) * LN2PI

        if self._shape_per_detector:
            self._n_shape_blocks = self._nsegs * self._nchannels
            self._hdims = self._wfdims + self._n_shape_blocks
            self._ndims = self._wfdims + 2 * self._n_shape_blocks
        else:
            self._hdims = self._wfdims + (self._nsegs if self._ddims else 1)
            self._ndims = self._hdims + self._nsegs

        self._segi, self._Nd = _partition_blocks(self.n_blocks, self._nsegs)

        # Pre-whiten the detector data once (zero FFTs).
        ed_host = np.empty((self._nchannels, self.n_analysis), dtype=float)
        for j, w in enumerate(self.whiteners):
            ed_host[j] = w.whiten(data_arr[j])[self.analysis_start :]
        self._ed_host = ed_host
        self.ed = self._backend.asarray(ed_host)
        self._ed_blocks = self.ed.reshape(self._nchannels, self.n_blocks, self.block_size)
        self._r2_noise_pd = self.xp.sum(self._ed_blocks * self._ed_blocks, axis=-1)  # (n_ifo, n_b)
        self._r2_noise_net = self.xp.sum(self._r2_noise_pd, axis=0, keepdims=True)  # (1, n_b)

        self._gauss_const = -0.5 * self._nchannels * self.n_analysis * LN2PI
        self.noise_log_likelihood_gaussian = float(
            -0.5 * np.sum(ed_host * ed_host) + self._gauss_const
        )

        # Template dispatch capabilities.
        self._has_whitened_batch = callable(getattr(self._template, "whitened_batch", None))
        self._batched_template = callable(
            getattr(self._template, "make_injections_to_ifo_batch", None)
        )

        # Optional fixed-shape cache (populated lazily on first hyperbolic_fixed call).
        self._fixed_shape = None
        if fixed_shape is not None:
            self._fixed_shape = self._canonicalize_fixed_shape(fixed_shape)

        # Optional distance marginalization quadrature.
        self._dist_grid = None
        self._dist_log_w = None
        self._dist_u_grid = None
        self._dist_scales = None
        self._ref_distance = 1000.0
        self._dist_chunk = max(1, int(dist_chunk))
        if distance_bounds is not None:
            static = getattr(self._template, "static_parameters", None) or {}
            self._ref_distance = float(static.get("luminosity_distance", 1000.0))
            d_grid, log_w, u_grid = _build_distance_grid(
                distance_bounds, distance_n_grid, prior_fn=distance_prior_fn
            )
            self._dist_grid = d_grid
            self._dist_log_w_host = log_w
            self._dist_u_grid = u_grid
            self._dist_log_w = self._backend.asarray(log_w)
            self._dist_scales = self._backend.asarray(self._ref_distance / d_grid)

    @classmethod
    def from_lvk_td(
        cls,
        td_gw,
        *,
        order: int = 512,
        whitener_method: str = "ar",
        whiteners=None,
        **kwargs,
    ) -> TDGWLikelihoods:
        """Build :class:`TDGWLikelihoods` directly from a :class:`TDGW` facade."""
        data = td_gw.all_detector_data_td()
        if whiteners is None:
            whiteners = td_gw.build_whiteners(order=order, method=whitener_method)
        return cls(
            data=data,
            whiteners=whiteners,
            ifos_list=td_gw.ifos_list,
            template=td_gw,
            **kwargs,
        )

    # -- internal helpers -------------------------------------------------
    def _finish(self, logl):
        out = np.nan_to_num(
            self._prepare_outputs(logl),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return out.squeeze()

    def _whitened_templates(
        self, wf_theta: np.ndarray, *, default_distance: float | None = None
    ):
        """Return ``(eh_dev, valid_host)`` where ``eh_dev`` has shape ``(N, n_ifo, n_analysis)``."""
        p = self._ensure_2d(wf_theta)
        n = p.shape[0]
        if self._has_whitened_batch:
            if default_distance is not None:
                eh_host, valid = self._template.whitened_batch(
                    p, self.whiteners, analysis_start=self.analysis_start,
                    default_distance=default_distance,
                )
            else:
                eh_host, valid = self._template.whitened_batch(
                    p, self.whiteners, analysis_start=self.analysis_start
                )
            return self._backend.asarray(eh_host), np.asarray(valid, dtype=bool)

        if self._batched_template:
            if default_distance is not None:
                try:
                    raw = np.asarray(
                        self._template.make_injections_to_ifo_batch(
                            p, default_distance=default_distance
                        ),
                        dtype=float,
                    )
                except TypeError:
                    raw = np.asarray(self._template.make_injections_to_ifo_batch(p), dtype=float)
            else:
                raw = np.asarray(self._template.make_injections_to_ifo_batch(p), dtype=float)
        else:
            raw = np.empty((n, self._nchannels, self.n_samples), dtype=float)
            for i in range(n):
                sig = self._template.make_injections_to_ifo(p[i])
                for j, ch in enumerate(self.ifos):
                    raw[i, j] = np.asarray(sig[ch], dtype=float)

        valid = np.all(np.isfinite(raw), axis=(1, 2))
        eh_host = np.zeros((n, self._nchannels, self.n_analysis), dtype=float)
        if np.any(valid):
            for j, w in enumerate(self.whiteners):
                eh_host[valid, j, :] = w.whiten_batch(raw[valid, j, :])[
                    :, self.analysis_start :
                ]
        return self._backend.asarray(eh_host), valid

    def _residual_block_r2(self, wf_theta: np.ndarray):
        """Block squared norms ``r^2`` and validity mask.

        Returns ``(r2, valid)`` with ``r2`` of shape
        ``(N, 1, n_blocks)`` if ``combine_detectors=True`` else
        ``(N, n_ifo, n_blocks)``.
        """
        eh, valid = self._whitened_templates(wf_theta)
        res = self.ed[None, :, :] - eh  # (N, n_ifo, n_analysis)
        res_b = res.reshape(res.shape[0], self._nchannels, self.n_blocks, self.block_size)
        r2 = self.xp.sum(res_b * res_b, axis=-1)  # (N, n_ifo, n_blocks)
        if self._combine_detectors:
            r2 = self.xp.sum(r2, axis=1, keepdims=True)  # (N, 1, n_blocks)
        return r2, valid

    def _alpha_columns(self, theta: np.ndarray):
        alpha = theta[:, self._wfdims : self._hdims]
        if self._shape_per_detector:
            return alpha.reshape(alpha.shape[0], self._nsegs, self._nchannels)
        if self._ddims:
            return alpha
        return alpha[:, :1]

    def _tail_columns(self, theta: np.ndarray):
        tail = theta[:, self._hdims : self._ndims]
        if self._shape_per_detector:
            return tail.reshape(tail.shape[0], self._nsegs, self._nchannels)
        return tail

    def _hyperbolic_from_r2(self, r2, alpha, delta):
        """Evaluate segment-summed block-hyperbolic log-likelihood on ``r2``.

        ``r2`` has shape ``(N, C, n_blocks)`` where ``C = 1`` if
        ``combine_detectors`` else ``n_ifo``. ``alpha`` and ``delta`` have
        shape ``(N, nsegs, C)`` or broadcastable ``(N, nsegs, 1)`` /
        ``(N, 1, 1)``.
        """
        xp = self.xp
        n_walkers = r2.shape[0]
        n_chan = r2.shape[1]
        ll = xp.zeros(n_walkers, dtype=float)

        for i, si in enumerate(self._segi):
            a_i = alpha[:, i, :] if alpha.shape[1] > 1 else alpha[:, 0, :]  # (N, C or 1)
            d_i = delta[:, i, :] if delta.shape[1] > 1 else delta[:, 0, :]  # (N, C or 1)
            if a_i.shape[1] == 1 and n_chan > 1:
                a_i = xp.broadcast_to(a_i, (n_walkers, n_chan))
            if d_i.shape[1] == 1 and n_chan > 1:
                d_i = xp.broadcast_to(d_i, (n_walkers, n_chan))

            valid = (a_i > 0.0) & (d_i > 0.0)
            a_safe = xp.where(valid, a_i, 1.0)
            d_safe = xp.where(valid, d_i, 1.0)
            lkve = _log_kve_xp(self._backend, self._lam, a_safe * d_safe)

            norm = (
                self._lam * xp.log(a_safe / d_safe)
                + self._C0
                - xp.log(2.0 * a_safe)
                - lkve
            )  # (N, C)
            r2_seg = xp.maximum(r2[:, :, si], 0.0)  # (N, C, Nd_i)
            denom = d_safe[:, :, None] + xp.sqrt(d_safe[:, :, None] ** 2 + r2_seg)
            penalty = a_safe * xp.sum(r2_seg / denom, axis=-1)  # (N, C)

            ll_chan = xp.where(valid, self._Nd[i] * norm - penalty, np.nan)
            ll = ll + xp.sum(ll_chan, axis=-1)
        return ll

    def _unpack_shape_arrays(self, theta: np.ndarray, *, classic: bool):
        """Return ``(alpha, delta)`` on active device with shape ``(N, nsegs_or_1, C_or_1)``."""
        alpha_raw = self._backend.asarray(self._alpha_columns(theta), dtype=float)
        tail_raw = self._backend.asarray(self._tail_columns(theta), dtype=float)
        if not self._shape_per_detector:
            alpha = alpha_raw[:, :, None]  # (N, nsegs or 1, 1)
            tail = tail_raw[:, :, None]    # (N, nsegs, 1)
        else:
            alpha = alpha_raw  # (N, nsegs, n_ifo)
            tail = tail_raw    # (N, nsegs, n_ifo)
        delta = tail if classic else alpha * tail
        return alpha, delta

    def _canonicalize_fixed_shape(self, shape) -> tuple[np.ndarray, np.ndarray]:
        """Convert user-provided ``fixed_shape`` into ``(alpha, delta)`` arrays of shape ``(1, nsegs, C)``."""
        n_chan = 1 if self._combine_detectors else self._nchannels
        arr = np.asarray(shape, dtype=float)
        if arr.shape == (2,):
            a = np.full((1, self._nsegs, n_chan), arr[0], dtype=float)
            d = np.full((1, self._nsegs, n_chan), arr[1], dtype=float)
            return a, d
        if arr.shape == (n_chan, 2):
            a = np.broadcast_to(arr[None, None, :, 0], (1, self._nsegs, n_chan)).copy()
            d = np.broadcast_to(arr[None, None, :, 1], (1, self._nsegs, n_chan)).copy()
            return a, d
        if arr.shape == (self._nsegs, n_chan, 2):
            return arr[None, :, :, 0].copy(), arr[None, :, :, 1].copy()
        raise ValueError(
            f"fixed_shape must have shape (2,), ({n_chan}, 2), or ({self._nsegs}, {n_chan}, 2); "
            f"got {arr.shape}."
        )

    # -- public diagnostics & noise-only fits -----------------------------
    def fit_noise_shape(
        self, *, per_detector: bool | None = None, per_segment: bool = False
    ) -> np.ndarray:
        """Fit ML hyperbolic shape ``(alpha, delta)`` on the whitened data (``h = 0``).

        Returns an array of shape ``(nsegs, C, 2)`` (or ``(2,)`` when
        ``nsegs == 1`` and ``C == 1`` or shared across detectors), and stores
        it as the default shape for :meth:`hyperbolic_fixed`.
        """
        r2_host = self._prepare_outputs(
            self._r2_noise_net if self._combine_detectors else self._r2_noise_pd
        )  # (C, n_blocks)
        n_chan = r2_host.shape[0]
        if per_detector is None:
            per_detector = self._shape_per_detector or (not self._combine_detectors)

        alpha = np.empty((1, self._nsegs, n_chan), dtype=float)
        delta = np.empty((1, self._nsegs, n_chan), dtype=float)

        if not per_detector and not per_segment:
            a, d = fit_td_hyperbolic_shape(r2_host.ravel(), self._block_dim)
            alpha[...] = a
            delta[...] = d
        elif per_detector and not per_segment:
            for c in range(n_chan):
                a, d = fit_td_hyperbolic_shape(r2_host[c], self._block_dim)
                alpha[0, :, c] = a
                delta[0, :, c] = d
        elif not per_detector and per_segment:
            for i, si in enumerate(self._segi):
                a, d = fit_td_hyperbolic_shape(r2_host[:, si].ravel(), self._block_dim)
                alpha[0, i, :] = a
                delta[0, i, :] = d
        else:
            for i, si in enumerate(self._segi):
                for c in range(n_chan):
                    a, d = fit_td_hyperbolic_shape(r2_host[c, si], self._block_dim)
                    alpha[0, i, c] = a
                    delta[0, i, c] = d

        self._fixed_shape = (alpha, delta)
        out = np.stack([alpha[0], delta[0]], axis=-1)  # (nsegs, C, 2)
        if not per_segment and not per_detector:
            return out[0, 0]
        if not per_segment:
            return out[0]
        return out

    def noise_log_likelihood(self, kind: str = "gaussian", shape=None) -> float:
        """Log-likelihood of the zero-signal hypothesis ``h = 0``."""
        k = str(kind).lower()
        if k in ("gaussian", "gauss"):
            return self.noise_log_likelihood_gaussian
        if k in ("hyperbolic", "hyperbolic_fixed", "hyperbolic_classic"):
            if shape is not None:
                a_h, d_h = self._canonicalize_fixed_shape(shape)
            else:
                if self._fixed_shape is None:
                    self.fit_noise_shape()
                a_h, d_h = self._fixed_shape
            r2_0 = (
                self._r2_noise_net[None, :, :]
                if self._combine_detectors
                else self._r2_noise_pd[None, :, :]
            )
            ll = self._hyperbolic_from_r2(
                r2_0,
                self._backend.asarray(a_h),
                self._backend.asarray(d_h),
            )
            return float(self._prepare_outputs(ll)[0])
        raise ValueError(f"Unknown noise_log_likelihood kind {kind!r}.")

    def optimal_snr(self, theta) -> np.ndarray | float:
        """Network time-domain whitened optimal SNR ``sqrt(sum <h|h>_TD)``."""
        p = self._ensure_2d(theta)[:, : self._wfdims]
        eh, valid = self._whitened_templates(p)
        snr2 = self.xp.sum(eh * eh, axis=(1, 2))
        snr = self._prepare_outputs(self.xp.sqrt(self.xp.maximum(snr2, 0.0)))
        snr = np.where(valid, snr, np.nan)
        return snr.squeeze()

    # -- standard time-domain likelihoods ---------------------------------
    def gaussian(self, theta):
        """Time-domain conditional Gaussian log-likelihood ``(N, wfdims) -> (N,)``."""
        theta2 = self._ensure_2d(theta)
        eh, valid = self._whitened_templates(theta2[:, : self._wfdims])
        res = self.ed[None, :, :] - eh
        ll = -0.5 * self.xp.sum(res * res, axis=(1, 2)) + self._gauss_const
        ll_host = self._prepare_outputs(ll)
        ll_host = np.where(valid, ll_host, self._inf)
        return self._finish(ll_host)

    def gaussian_log_likelihood_ratio(self, theta):
        """Time-domain Gaussian log-likelihood ratio ``ln L(d|h) - ln L(d|0)``."""
        theta2 = self._ensure_2d(theta)
        eh, valid = self._whitened_templates(theta2[:, : self._wfdims])
        dh = self.xp.sum(self.ed[None, :, :] * eh, axis=(1, 2))
        hh = self.xp.sum(eh * eh, axis=(1, 2))
        ll = dh - 0.5 * hh
        ll_host = self._prepare_outputs(ll)
        ll_host = np.where(valid, ll_host, self._inf)
        return self._finish(ll_host)

    def gaussian_level(self, theta):
        """Time-domain Gaussian likelihood with free per-segment noise variance.

        Parameter layout: ``[wf_params, log10_level_0, ..., log10_level_{nsegs-1}]``
        (time-domain analogue of :meth:`GWLikelihoods.whittle_level`).
        """
        theta2 = self._ensure_2d(theta)
        r2, valid = self._residual_block_r2(theta2[:, : self._wfdims])  # (N, C, n_blocks)
        xp = self.xp
        n_chan = r2.shape[1]
        ll = xp.zeros(theta2.shape[0], dtype=float)
        for i, si in enumerate(self._segi):
            level = self._backend.asarray(10.0 ** theta2[:, self._wfdims + i], dtype=float)
            n_samp_seg = self._Nd[i] * self._block_dim * n_chan
            seg_r2 = xp.sum(r2[:, :, si], axis=(1, 2))
            ll = ll + (-0.5 * seg_r2 / level - 0.5 * n_samp_seg * (LN2PI + xp.log(level)))
        ll_host = self._prepare_outputs(ll)
        ll_host = np.where(valid, ll_host, self._inf)
        return self._finish(ll_host)

    def hyperbolic_classic(self, theta):
        """Time-domain block-hyperbolic log-likelihood in ``(alpha, delta)`` form.

        Parameter layout matches :meth:`GWLikelihoods.hyperbolic_classic`:
        ``[wf_params, alpha..., delta...]``.
        """
        theta2 = self._ensure_2d(theta)
        r2, valid = self._residual_block_r2(theta2[:, : self._wfdims])
        alpha, delta = self._unpack_shape_arrays(theta2, classic=True)
        ll = self._hyperbolic_from_r2(r2, alpha, delta)
        ll_host = self._prepare_outputs(ll)
        ll_host = np.where(valid, ll_host, self._inf)
        return self._finish(ll_host)

    def hyperbolic(self, theta):
        """Time-domain block-hyperbolic log-likelihood in ``(alpha, ratio=delta/alpha)`` form."""
        theta2 = self._ensure_2d(theta)
        r2, valid = self._residual_block_r2(theta2[:, : self._wfdims])
        alpha, delta = self._unpack_shape_arrays(theta2, classic=False)
        ll = self._hyperbolic_from_r2(r2, alpha, delta)
        ll_host = self._prepare_outputs(ll)
        ll_host = np.where(valid, ll_host, self._inf)
        return self._finish(ll_host)

    def hyperbolic_fixed(self, theta, shape=None):
        """Block-hyperbolic log-likelihood with fixed (or ML-fitted at ``h=0``) shape.

        ``theta`` contains only the waveform parameters ``(N, wfdims)``.
        """
        theta2 = self._ensure_2d(theta)
        if shape is not None:
            a_h, d_h = self._canonicalize_fixed_shape(shape)
        else:
            if self._fixed_shape is None:
                self.fit_noise_shape()
            a_h, d_h = self._fixed_shape
        r2, valid = self._residual_block_r2(theta2[:, : self._wfdims])
        n = theta2.shape[0]
        alpha = self._backend.asarray(np.broadcast_to(a_h, (n,) + a_h.shape[1:]))
        delta = self._backend.asarray(np.broadcast_to(d_h, (n,) + d_h.shape[1:]))
        ll = self._hyperbolic_from_r2(r2, alpha, delta)
        ll_host = self._prepare_outputs(ll)
        ll_host = np.where(valid, ll_host, self._inf)
        return self._finish(ll_host)

    def hyperbolic_fixed_log_likelihood_ratio(self, theta, shape=None):
        """Fixed-shape block-hyperbolic log-likelihood ratio ``ln L(d|h) - ln L(d|0)``."""
        ll = self.hyperbolic_fixed(theta, shape=shape)
        ll0 = self.noise_log_likelihood("hyperbolic_fixed", shape=shape)
        return np.where(np.asarray(ll) > self._inf * 0.5, ll - ll0, self._inf)

    # -- numerical distance marginalization (Gaussian & block-hyperbolic) -
    def _require_distmarg(self, name: str):
        if self._dist_grid is None:
            raise RuntimeError(
                f"{name} requires `distance_bounds=(d_min, d_max)` passed to "
                "TDGWLikelihoods(...)."
            )
        if "luminosity_distance" in self._template.parameters:
            raise ValueError(
                f"{name} marginalizes over luminosity_distance, so 'luminosity_distance' "
                "must NOT be in template.parameters (put a reference distance in "
                "template.static_parameters instead)."
            )

    def _block_quadratic_terms(self, wf_theta: np.ndarray):
        """Return ``(D, C, H, valid)`` for ``r^2(a) = D - 2 a C + a^2 H`` per block.

        Each of ``D, C, H`` has shape ``(N, C_eff, n_blocks)`` (``D`` broadcast
        from ``(1, C_eff, n_blocks)``), with ``C_eff = 1`` if
        ``combine_detectors`` else ``n_ifo``.
        """
        eh, valid = self._whitened_templates(wf_theta, default_distance=self._ref_distance)
        n = eh.shape[0]
        eh_b = eh.reshape(n, self._nchannels, self.n_blocks, self.block_size)
        C = self.xp.sum(self._ed_blocks[None, :, :, :] * eh_b, axis=-1)  # (N, n_ifo, n_b)
        H = self.xp.sum(eh_b * eh_b, axis=-1)                            # (N, n_ifo, n_b)
        if self._combine_detectors:
            D = self._r2_noise_net[None, :, :]                           # (1, 1, n_b)
            C = self.xp.sum(C, axis=1, keepdims=True)
            H = self.xp.sum(H, axis=1, keepdims=True)
        else:
            D = self._r2_noise_pd[None, :, :]                            # (1, n_ifo, n_b)
        return D, C, H, valid

    def _per_distance_loglike(
        self, theta2: np.ndarray, kind: str, shape=None
    ):
        """Evaluate ``ln L(theta, d_g)`` on the full distance grid: shape ``(N, G)``."""
        xp = self.xp
        k = str(kind).lower()
        D, C, H, valid = self._block_quadratic_terms(theta2[:, : self._wfdims])
        n = theta2.shape[0]
        n_grid = self._dist_grid.size

        if k in ("gaussian", "gauss"):
            c_tot = xp.sum(C, axis=(1, 2))[:, None]  # (N, 1)
            h_tot = xp.sum(H, axis=(1, 2))[:, None]  # (N, 1)
            a = self._dist_scales[None, :]           # (1, G)
            ll_g = self.noise_log_likelihood_gaussian + a * c_tot - 0.5 * (a * a) * h_tot
            return ll_g, valid

        if k == "hyperbolic_classic":
            alpha, delta = self._unpack_shape_arrays(theta2, classic=True)
        elif k == "hyperbolic":
            alpha, delta = self._unpack_shape_arrays(theta2, classic=False)
        elif k == "hyperbolic_fixed":
            if shape is not None:
                a_h, d_h = self._canonicalize_fixed_shape(shape)
            else:
                if self._fixed_shape is None:
                    self.fit_noise_shape()
                a_h, d_h = self._fixed_shape
            alpha = self._backend.asarray(np.broadcast_to(a_h, (n,) + a_h.shape[1:]))
            delta = self._backend.asarray(np.broadcast_to(d_h, (n,) + d_h.shape[1:]))
        else:
            raise ValueError(
                f"Unknown distance-marginalized kind {kind!r}; expected 'gaussian', "
                "'hyperbolic_classic', 'hyperbolic', or 'hyperbolic_fixed'."
            )

        ll_g = xp.empty((n, n_grid), dtype=float)
        n_chan = C.shape[1]
        for start in range(0, n_grid, self._dist_chunk):
            stop = min(start + self._dist_chunk, n_grid)
            K = stop - start
            a_chunk = self._dist_scales[start:stop]  # (K,)
            # Build r2 of shape (N, K, C_eff, n_blocks) -> flatten (N*K, C_eff, n_blocks).
            r2_chunk = (
                D[:, None, :, :]
                - 2.0 * a_chunk[None, :, None, None] * C[:, None, :, :]
                + (a_chunk * a_chunk)[None, :, None, None] * H[:, None, :, :]
            )
            r2_flat = r2_chunk.reshape(n * K, n_chan, self.n_blocks)
            a_rep = xp.repeat(alpha, K, axis=0)
            d_rep = xp.repeat(delta, K, axis=0)
            ll_flat = self._hyperbolic_from_r2(r2_flat, a_rep, d_rep)
            ll_g[:, start:stop] = ll_flat.reshape(n, K)
        return ll_g, valid

    def gaussian_distmarg(self, theta):
        """Distance-marginalized time-domain Gaussian log-likelihood."""
        self._require_distmarg("gaussian_distmarg")
        theta2 = self._ensure_2d(theta)
        ll_g, valid = self._per_distance_loglike(theta2, kind="gaussian")
        ll = self._logsumexp(self._dist_log_w[None, :] + ll_g, axis=1)
        ll_host = np.where(valid, self._prepare_outputs(ll), self._inf)
        return self._finish(ll_host)

    def hyperbolic_classic_distmarg(self, theta):
        """Distance-marginalized block-hyperbolic log-likelihood (``alpha, delta``)."""
        self._require_distmarg("hyperbolic_classic_distmarg")
        theta2 = self._ensure_2d(theta)
        ll_g, valid = self._per_distance_loglike(theta2, kind="hyperbolic_classic")
        ll = self._logsumexp(self._dist_log_w[None, :] + ll_g, axis=1)
        ll_host = np.where(valid, self._prepare_outputs(ll), self._inf)
        return self._finish(ll_host)

    def hyperbolic_distmarg(self, theta):
        """Distance-marginalized block-hyperbolic log-likelihood (``alpha, ratio``)."""
        self._require_distmarg("hyperbolic_distmarg")
        theta2 = self._ensure_2d(theta)
        ll_g, valid = self._per_distance_loglike(theta2, kind="hyperbolic")
        ll = self._logsumexp(self._dist_log_w[None, :] + ll_g, axis=1)
        ll_host = np.where(valid, self._prepare_outputs(ll), self._inf)
        return self._finish(ll_host)

    def hyperbolic_fixed_distmarg(self, theta, shape=None):
        """Distance-marginalized fixed-shape block-hyperbolic log-likelihood."""
        self._require_distmarg("hyperbolic_fixed_distmarg")
        theta2 = self._ensure_2d(theta)
        ll_g, valid = self._per_distance_loglike(
            theta2, kind="hyperbolic_fixed", shape=shape
        )
        ll = self._logsumexp(self._dist_log_w[None, :] + ll_g, axis=1)
        ll_host = np.where(valid, self._prepare_outputs(ll), self._inf)
        return self._finish(ll_host)

    def sample_luminosity_distance(
        self,
        theta,
        *,
        kind: str = "hyperbolic_classic",
        shape=None,
        n_draws: int = 1,
        rng=None,
    ) -> np.ndarray:
        """Draw conditional ``luminosity_distance`` samples from ``p(d_L | d, theta)``.

        Parameters
        ----------
        theta : array_like, shape ``(ndim,)`` or ``(N, ndim)``
            Posterior samples of the non-distance parameters (plus noise shape
            parameters for ``hyperbolic*`` kinds).
        kind : str, default "hyperbolic_classic"
            Likelihood kind: ``"gaussian"``, ``"hyperbolic_classic"``,
            ``"hyperbolic"``, or ``"hyperbolic_fixed"``.
        n_draws : int, default 1
            Number of conditional distance draws per input sample.
        rng : int or numpy.random.Generator, optional
            Random seed or generator.

        Returns
        -------
        draws : ndarray
            Shape ``(n_draws,)`` for 1-D input (or scalar when ``n_draws == 1``),
            ``(N,)`` for 2-D input with ``n_draws == 1``, or ``(N, n_draws)``.
        """
        self._require_distmarg("sample_luminosity_distance")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        single_in = np.asarray(theta).ndim == 1
        theta2 = self._ensure_2d(theta)
        ll_g, valid = self._per_distance_loglike(theta2, kind=kind, shape=shape)
        log_post = self._prepare_outputs(self._dist_log_w[None, :] + ll_g)  # (N, G)

        n = theta2.shape[0]
        n_grid = self._dist_grid.size
        du = (
            float(self._dist_u_grid[1] - self._dist_u_grid[0])
            if n_grid > 1
            else 0.0
        )
        draws = np.full((n, int(n_draws)), np.nan, dtype=float)
        for i in range(n):
            if not valid[i] or not np.any(np.isfinite(log_post[i])):
                continue
            lp = log_post[i]
            lp = lp - np.nanmax(lp)
            w = np.where(np.isfinite(lp), np.exp(lp), 0.0)
            s = float(np.sum(w))
            if s <= 0.0:
                continue
            w /= s
            idx = gen.choice(n_grid, size=int(n_draws), p=w)
            # Continuous sub-cell jitter in log-distance to avoid grid spikes.
            jitter = gen.uniform(-0.5 * du, 0.5 * du, size=int(n_draws))
            draws[i] = np.exp(self._dist_u_grid[idx] + jitter)

        if single_in:
            return draws[0, 0] if int(n_draws) == 1 else draws[0]
        return draws[:, 0] if int(n_draws) == 1 else draws


class TDLogLike(BaseLikelihood):
    """Data-only time-domain block-hyperbolic likelihood (for noise diagnostics).

    Mirrors :class:`~hyperwave.likelihoods.distributions_fd.LogLike` for
    characterizing time-domain non-Gaussianity (e.g. via :class:`DataInference`
    and HyperWave's noise-shape triangle).

    Parameters
    ----------
    data : array_like, shape ``(n_ifo, n_samples)`` or ``(n_samples,)``
        Detector time-domain strain. If ``whiteners`` is ``None``, ``data`` is
        assumed to be already whitened to unit variance.
    ifos_list : sequence of str
        Detector names.
    whiteners : whitener or sequence of whiteners, optional
        Optional time-domain whiteners applied before block partitioning.
    block_size : int, default 1
        Samples per block ``M``.
    nsegs : int, default 1
        Number of contiguous time segments.
    ddims : bool, default True
        Per-segment ``alpha`` when True, shared ``alpha`` when False.
    shape_per_detector : bool, default False
        Per-detector ``(alpha, delta)`` when True (requires ``ddims=True``).
    combine_detectors : bool, default False
        Combine detectors into ``(M * n_ifo)``-D blocks when True.
    gpu : bool, default False
        Use CuPy when available.
    """

    def __init__(
        self,
        data,
        ifos_list,
        whiteners=None,
        *,
        block_size: int = 1,
        nsegs: int = 1,
        ddims: bool = True,
        shape_per_detector: bool = False,
        combine_detectors: bool = False,
        gpu: bool = False,
        infs: float = -1e300,
    ):
        self._init_backend(gpu=gpu)
        self.ifos = [str(d) for d in ifos_list]
        self._nchannels = len(self.ifos)
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] != self._nchannels:
            raise ValueError(
                f"data must have shape ({self._nchannels}, n_samples); got {arr.shape}."
            )

        if whiteners is not None:
            ws = _normalize_whiteners(whiteners, self._nchannels)
            p_max = max(int(w.order) for w in ws)
            ed_raw = np.stack([w.whiten(arr[j])[p_max:] for j, w in enumerate(ws)], axis=0)
        else:
            ed_raw = arr.copy()

        self.block_size = int(block_size)
        n_raw = ed_raw.shape[1]
        self.n_blocks = n_raw // self.block_size
        if self.n_blocks < 1:
            raise ValueError(
                f"Analysis length ({n_raw}) is smaller than block_size ({self.block_size})."
            )
        offset = n_raw - self.n_blocks * self.block_size
        self.ed = self._backend.asarray(ed_raw[:, offset:])
        blocks = self.ed.reshape(self._nchannels, self.n_blocks, self.block_size)
        self._r2_pd = self.xp.sum(blocks * blocks, axis=-1)            # (n_ifo, n_blocks)
        self._r2_net = self.xp.sum(self._r2_pd, axis=0, keepdims=True)  # (1, n_blocks)

        self._nsegs = int(nsegs)
        self._ddims = bool(ddims)
        self._shape_per_detector = bool(shape_per_detector)
        self._combine_detectors = bool(combine_detectors)
        self._inf = float(infs)

        if self._shape_per_detector and not self._ddims:
            raise NotImplementedError("shape_per_detector=True requires ddims=True.")
        if self._shape_per_detector and self._combine_detectors:
            raise ValueError("shape_per_detector=True conflicts with combine_detectors=True.")

        self._block_dim = (
            self.block_size * self._nchannels if self._combine_detectors else self.block_size
        )
        self._lam = 0.5 * (self._block_dim + 1.0)
        self._C0 = 0.5 * (1.0 - self._block_dim) * LN2PI
        self._segi, self._Nd = _partition_blocks(self.n_blocks, self._nsegs)

        if self._shape_per_detector:
            self._hdims = self._nsegs * self._nchannels
            self._ndims = 2 * self._hdims
        else:
            self._hdims = self._nsegs if self._ddims else 1
            self._ndims = self._hdims + self._nsegs

    def _eval(self, theta, *, classic: bool):
        theta2 = self._ensure_2d(theta)
        n = theta2.shape[0]
        a_raw = self._backend.asarray(theta2[:, : self._hdims], dtype=float)
        t_raw = self._backend.asarray(theta2[:, self._hdims : self._ndims], dtype=float)
        if self._shape_per_detector:
            alpha = a_raw.reshape(n, self._nsegs, self._nchannels)
            tail = t_raw.reshape(n, self._nsegs, self._nchannels)
        else:
            alpha = a_raw[:, :, None]
            tail = t_raw[:, :, None]
        delta = tail if classic else alpha * tail

        r2_base = self._r2_net if self._combine_detectors else self._r2_pd
        xp = self.xp
        n_chan = r2_base.shape[0]
        ll = xp.zeros(n, dtype=float)
        for i, si in enumerate(self._segi):
            a_i = alpha[:, i, :] if alpha.shape[1] > 1 else alpha[:, 0, :]
            d_i = delta[:, i, :] if delta.shape[1] > 1 else delta[:, 0, :]
            if a_i.shape[1] == 1 and n_chan > 1:
                a_i = xp.broadcast_to(a_i, (n, n_chan))
            if d_i.shape[1] == 1 and n_chan > 1:
                d_i = xp.broadcast_to(d_i, (n, n_chan))
            valid = (a_i > 0.0) & (d_i > 0.0)
            a_safe = xp.where(valid, a_i, 1.0)
            d_safe = xp.where(valid, d_i, 1.0)
            lkve = _log_kve_xp(self._backend, self._lam, a_safe * d_safe)
            norm = (
                self._lam * xp.log(a_safe / d_safe)
                + self._C0
                - xp.log(2.0 * a_safe)
                - lkve
            )
            r2_seg = xp.maximum(r2_base[None, :, si], 0.0)
            denom = d_safe[:, :, None] + xp.sqrt(d_safe[:, :, None] ** 2 + r2_seg)
            penalty = a_safe * xp.sum(r2_seg / denom, axis=-1)
            ll = ll + xp.sum(xp.where(valid, self._Nd[i] * norm - penalty, np.nan), axis=-1)

        out = np.nan_to_num(
            self._prepare_outputs(ll),
            copy=True,
            nan=self._inf,
            posinf=self._inf,
            neginf=self._inf,
        )
        return out.squeeze()

    def hyperbolic_classic(self, theta):
        """Data-only time-domain block-hyperbolic log-likelihood in ``(alpha, delta)`` form."""
        return self._eval(theta, classic=True)

    def hyperbolic(self, theta):
        """Data-only time-domain block-hyperbolic log-likelihood in ``(alpha, ratio)`` form."""
        return self._eval(theta, classic=False)

    def fit_noise_shape(self) -> np.ndarray:
        """Maximum-likelihood ``(alpha, delta)`` on all blocks of each channel."""
        r2_host = self._prepare_outputs(
            self._r2_net if self._combine_detectors else self._r2_pd
        )
        if r2_host.shape[0] == 1:
            return np.asarray(fit_td_hyperbolic_shape(r2_host[0], self._block_dim))
        return np.asarray(
            [fit_td_hyperbolic_shape(r2_host[c], self._block_dim) for c in range(r2_host.shape[0])]
        )


__all__ = [
    "TDGWLikelihoods",
    "TDLogLike",
    "hyperbolic_block_logpdf",
    "fit_td_hyperbolic_shape",
    "log_kve",
    "gpu_backend_available",
]
