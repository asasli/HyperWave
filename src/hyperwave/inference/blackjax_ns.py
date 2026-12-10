"""GPU-accelerated Nested Sampling via ``blackjax.ns`` (NS-AW and NSS).

Implements two gradient-free, vectorized Nested Sampling engines on top of
``blackjax.ns.adaptive`` and ``blackjax.ns.nss``:

1. **Acceptance Walk (``method="acceptance_walk"`` / ``"ns_aw"``)** — a
   bilby/dynesty-style GPU-batched Metropolis walk kernel inside
   ``blackjax.ns.adaptive`` (Prathaban et al., arXiv:2509.04336; Ng et al.,
   arXiv:2612.06190v1). All ``num_delete`` replacement walkers evolve in
   lockstep, issuing one batched ``(num_delete, ndim)`` likelihood call per
   step so GPU waveform + ZoomFFT likelihoods stay saturated without requiring
   autodiff through Bessel ``kve``, calibration splines, or two-stage IRLS.
2. **Nested Slice Sampling (``method="nss"`` / ``"swig"``)** — covariance- or
   coordinate-informed slice sampling via ``blackjax.ns.nss`` for independent
   cross-checks.

Both methods operate in the unit hypercube ``u in [0, 1]^D`` via Bilby's
vectorized ``prior.rescale(u)`` transform, wrap periodic parameters seamlessly
(including circular live-point covariance for Acceptance Walk), and return
exact Skilling nested-sampling Bayesian evidence ``(log_evidence,
log_evidence_err)``, effective sample size (ESS), and resampled posterior
draws via ``blackjax.ns.utils``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

__all__ = [
    "BlackJAXNSResult",
    "UnitHypercubePriorTransform",
    "blackjax_ns_available",
    "run_blackjax_ns",
]


def blackjax_ns_available() -> bool:
    """Return True if ``jax`` and ``blackjax.ns`` can be imported."""
    try:
        import blackjax.ns  # noqa: F401
        import jax  # noqa: F401
    except Exception:
        return False
    return True


def _require_blackjax_ns(x64: bool = True):
    try:
        import jax
        if x64:
            jax.config.update("jax_enable_x64", True)
        import blackjax.ns.adaptive as ns_adaptive
        import blackjax.ns.base as ns_base
        import blackjax.ns.nss as ns_nss
        import blackjax.ns.utils as ns_utils
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "The 'blackjax-ns' sampler requires 'jax' and 'blackjax' (with blackjax.ns). "
            "Install them with `pip install 'hyperwave[ns]'` or `pip install jax blackjax`."
        ) from exc
    return jax, jnp, ns_base, ns_adaptive, ns_nss, ns_utils


class UnitHypercubePriorTransform:
    """Vectorized unit-hypercube ``[0, 1]^D -> theta`` map for Bilby priors.

    Each column ``u[:, j]`` is transformed by ``prior_j.rescale(u[:, j])`` with
    endpoint safeguarding for priors whose inverse CDF diverges at exact 0 or 1
    (e.g. Gaussian / half-infinite supports).
    """

    def __init__(
        self,
        priors: Mapping[str, Any],
        periodic: Sequence[int] | None = None,
        eps: float = 1e-12,
    ) -> None:
        self.parameter_names: list[str] = [str(k) for k in priors.keys()]
        self.priors: list[Any] = [priors[k] for k in priors.keys()]
        for name, pr in zip(self.parameter_names, self.priors):
            if type(pr).__name__ == "Constraint" or not callable(getattr(pr, "rescale", None)):
                raise TypeError(
                    f"Prior {name!r} ({type(pr).__name__}) cannot be rescaled from a unit "
                    "hypercube; Constraint/joint Bilby priors are not supported directly in "
                    "UnitHypercubePriorTransform."
                )
        self.ndim: int = len(self.priors)
        self.eps: float = float(eps)
        self.periodic: list[int] = sorted({int(i) for i in (periodic or [])})
        for idx in self.periodic:
            if idx < 0 or idx >= self.ndim:
                raise ValueError(
                    f"Periodic index {idx} out of range for ndim={self.ndim}."
                )
        self.periodic_mask: np.ndarray = np.zeros(self.ndim, dtype=bool)
        if self.periodic:
            self.periodic_mask[self.periodic] = True

        # Detect which priors have finite rescale(0) and rescale(1) endpoints.
        self._clip_bounds: list[tuple[float, float]] = []
        for pr in self.priors:
            lo_ok = self._finite_endpoint(pr, 0.0)
            hi_ok = self._finite_endpoint(pr, 1.0)
            self._clip_bounds.append(
                (0.0 if lo_ok else self.eps, 1.0 if hi_ok else 1.0 - self.eps)
            )

    @staticmethod
    def _finite_endpoint(prior: Any, u_val: float) -> bool:
        try:
            v = np.asarray(prior.rescale(np.array([u_val], dtype=float)), dtype=float)
            return bool(np.all(np.isfinite(v)))
        except Exception:
            return False

    def to_physical(self, u: np.ndarray) -> np.ndarray:
        """Transform unit-hypercube array ``u`` of shape ``(..., D)`` to physical ``theta``."""
        u_arr = np.asarray(u, dtype=np.float64)
        was_1d = u_arr.ndim == 1
        u2 = np.atleast_2d(u_arr)
        if u2.shape[-1] != self.ndim:
            raise ValueError(f"Expected last dimension {self.ndim}, got {u2.shape[-1]}.")
        out = np.empty_like(u2, dtype=np.float64)
        for j, (pr, (lo, hi)) in enumerate(zip(self.priors, self._clip_bounds)):
            col = u2[:, j]
            if self.periodic_mask[j]:
                col = np.mod(col, 1.0)
            col = np.clip(col, lo, hi)
            vals = np.asarray(pr.rescale(col), dtype=np.float64)
            out[:, j] = vals.reshape(-1)
        return out[0] if was_1d else out

    def log_prior_physical(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate total physical log-prior ``sum_j ln pi_j(theta_j)`` for ``(N, D)``."""
        th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        total = np.zeros(th.shape[0], dtype=np.float64)
        for j, pr in enumerate(self.priors):
            with np.errstate(divide="ignore", invalid="ignore"):
                lp = np.asarray(pr.ln_prob(th[:, j]), dtype=np.float64).reshape(-1)
            total += np.where(np.isfinite(lp), lp, -np.inf)
        return total


class AcceptanceWalkInfo(NamedTuple):
    """Per-iteration diagnostics from the batched Acceptance Walk inner kernel."""

    acceptance_rate: Any
    n_accepted: Any
    scale: Any


@dataclass
class BlackJAXNSResult:
    """Outputs from a ``blackjax-ns`` nested sampling run."""

    samples: np.ndarray
    logl: np.ndarray
    logp: np.ndarray
    logw: np.ndarray
    log_evidence: float
    log_evidence_err: float
    ess: float
    dead_samples: np.ndarray
    dead_logl: np.ndarray
    dead_logl_birth: np.ndarray
    dead_logw: np.ndarray
    method: str
    n_iterations: int
    n_likelihood_calls: int
    wall_time: float
    parameter_names: list[str]
    final_scale: float | None = None


def _compute_wrapped_covariance(jnp, positions, periodic_mask, jitter: float = 1e-12):
    """Live-point covariance with circular centering on periodic unit-cube dimensions."""
    n_live, ndim = positions.shape
    # Standard arithmetic mean for non-periodic dims
    mean_lin = jnp.mean(positions, axis=0)
    diff_lin = positions - mean_lin[None, :]

    # Circular mean on [0, 1) for periodic dims: angle = 2*pi*u
    ang = 2.0 * jnp.pi * positions
    mean_ang = jnp.arctan2(jnp.mean(jnp.sin(ang), axis=0), jnp.mean(jnp.cos(ang), axis=0))
    mean_circ = jnp.mod(mean_ang / (2.0 * jnp.pi), 1.0)
    diff_circ = jnp.mod(positions - mean_circ[None, :] + 0.5, 1.0) - 0.5

    diff = jnp.where(periodic_mask[None, :], diff_circ, diff_lin)
    denom = jnp.maximum(n_live - 1, 1)
    cov = (diff.T @ diff) / denom
    # Symmetrize and regularize so Cholesky never fails near convergence
    cov = 0.5 * (cov + cov.T) + jitter * jnp.eye(ndim, dtype=positions.dtype)
    return cov


def _build_acceptance_walk_algorithm(
    jax,
    jnp,
    ns_base,
    ns_adaptive,
    *,
    batched_loglikelihood_fn: Callable,
    ndim: int,
    num_delete: int,
    num_inner_steps: int,
    periodic_mask_np: np.ndarray,
    target_acceptance: float,
    initial_scale: float | None,
    adapt_rate: float = 0.5,
    scale_bounds: tuple[float, float] = (1e-4, 10.0),
    dtype: Any,
):
    """Build a GPU-batched Acceptance Walk NS algorithm on ``blackjax.ns.adaptive``."""
    periodic_mask = jnp.asarray(periodic_mask_np, dtype=bool)
    init_scale_val = (
        float(2.38 / np.sqrt(max(ndim, 1)))
        if initial_scale is None
        else float(initial_scale)
    )
    min_scale, max_scale = float(scale_bounds[0]), float(scale_bounds[1])

    def init_state_fn(positions):
        pos_wrapped = jnp.where(periodic_mask[None, :], jnp.mod(positions, 1.0), positions)
        ll = batched_loglikelihood_fn(pos_wrapped)
        logprior = jnp.zeros_like(ll)
        birth = jnp.full_like(ll, jnp.nan)
        return ns_base.StateWithLogLikelihood(
            position=pos_wrapped,
            logdensity=logprior,
            loglikelihood=ll,
            loglikelihood_birth=birth,
        )

    def update_inner_kernel_params_fn(rng_key, state, info, params):
        cov = _compute_wrapped_covariance(jnp, state.particles.position, periodic_mask)
        chol = jnp.linalg.cholesky(cov)
        if info is None or "scale" not in params:
            scale = jnp.asarray(init_scale_val, dtype=dtype)
        else:
            acc = info.update_info.acceptance_rate
            scale = jnp.clip(
                params["scale"] * jnp.exp(adapt_rate * (acc - target_acceptance)),
                min_scale,
                max_scale,
            )
        return {"chol": chol, "scale": scale}

    def inner_kernel(rng_key, state, loglikelihood_0, *, chol, scale):
        choice_key, walk_key = jax.random.split(rng_key)
        particles = state.particles

        # Sample replacement start points uniformly among strict survivors (L > L_0)
        surv_weights = (particles.loglikelihood > loglikelihood_0).astype(jnp.float64)
        surv_weights = jnp.where(
            jnp.sum(surv_weights) > 0.0, surv_weights, jnp.ones_like(surv_weights)
        )
        start_idx = jax.random.choice(
            choice_key,
            particles.loglikelihood.shape[0],
            shape=(num_delete,),
            p=surv_weights / jnp.sum(surv_weights),
            replace=True,
        )
        start_pos = particles.position[start_idx]
        start_ll = particles.loglikelihood[start_idx]

        step_keys = jax.random.split(walk_key, num_inner_steps)

        def walk_step(carry, step_key):
            cur_pos, cur_ll = carry
            z = jax.random.normal(step_key, shape=(num_delete, ndim), dtype=dtype)
            prop_raw = cur_pos + scale * (z @ chol.T)
            prop_pos = jnp.where(
                periodic_mask[None, :], jnp.mod(prop_raw, 1.0), prop_raw
            )
            in_bounds = jnp.all(
                jnp.where(
                    periodic_mask[None, :],
                    True,
                    (prop_pos >= 0.0) & (prop_pos <= 1.0),
                ),
                axis=-1,
            )
            prop_ll = batched_loglikelihood_fn(prop_pos)
            accepted = in_bounds & jnp.isfinite(prop_ll) & (prop_ll > loglikelihood_0)
            next_pos = jnp.where(accepted[:, None], prop_pos, cur_pos)
            next_ll = jnp.where(accepted, prop_ll, cur_ll)
            return (next_pos, next_ll), accepted

        (final_pos, final_ll), acc_hist = jax.lax.scan(
            walk_step, (start_pos, start_ll), step_keys
        )
        new_particles = ns_base.StateWithLogLikelihood(
            position=final_pos,
            logdensity=jnp.zeros((num_delete,), dtype=dtype),
            loglikelihood=final_ll,
            loglikelihood_birth=jnp.full((num_delete,), loglikelihood_0, dtype=dtype),
        )
        info = AcceptanceWalkInfo(
            acceptance_rate=jnp.mean(acc_hist.astype(dtype)),
            n_accepted=jnp.sum(acc_hist.astype(jnp.int32), axis=0),
            scale=scale,
        )
        return new_particles, info

    delete_fn = partial(ns_base.delete_fn, num_delete=num_delete)
    step_fn = ns_adaptive.build_kernel(
        delete_fn=delete_fn,
        inner_kernel=inner_kernel,
        update_inner_kernel_params_fn=update_inner_kernel_params_fn,
    )

    def init_fn(positions, rng_key=None):
        return ns_adaptive.init(
            positions=positions,
            init_state_fn=init_state_fn,
            update_inner_kernel_params_fn=update_inner_kernel_params_fn,
            rng_key=rng_key,
        )

    return init_fn, step_fn


def _make_batched_callback_likelihood(
    jax,
    jnp,
    loglikelihood: Callable,
    transform: UnitHypercubePriorTransform,
    *,
    batch_chunk_size: int | None,
    fixed_batch_size: bool,
    dtype: Any,
):
    """Wrap any batched Python/NumPy/CuPy/Ripple loglikelihood in JAX ``pure_callback``.

    Out-of-bounds unit-hypercube proposals are replaced with safe midpoint
    coordinates before calling ``loglikelihood`` (preserving a constant batch
    size so JAX/Ripple JIT never recompiles) and masked back to ``-inf``.
    """
    eval_counter = [0]
    periodic_mask = transform.periodic_mask
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32

    def _eval_array(u_raw) -> np.ndarray:
        u_arr = np.asarray(u_raw, dtype=np.float64)
        was_1d = u_arr.ndim == 1
        u2 = np.atleast_2d(u_arr).copy()
        if np.any(periodic_mask):
            u2[:, periodic_mask] = np.mod(u2[:, periodic_mask], 1.0)
        valid = np.all(np.isfinite(u2) & (u2 >= 0.0) & (u2 <= 1.0), axis=-1)
        n_rows = u2.shape[0]
        out = np.full(n_rows, -np.inf, dtype=np.float64)
        if not np.any(valid):
            res = out.astype(np_dtype)
            return res[0] if was_1d else res

        if fixed_batch_size:
            # Keep batch length fixed (and chunk large init arrays to batch_chunk_size)
            # so JIT-compiled backends such as RippleWaveform compile only once.
            u_safe = np.where(valid[:, None], u2, 0.5)
            theta_all = transform.to_physical(u_safe)
            chunk = batch_chunk_size if (batch_chunk_size and n_rows > batch_chunk_size) else n_rows
            ll_all = np.empty(n_rows, dtype=np.float64)
            for start in range(0, n_rows, chunk):
                stop = min(start + chunk, n_rows)
                th_chunk = theta_all[start:stop]
                n_cur = stop - start
                if batch_chunk_size and n_cur < chunk and n_rows > chunk:
                    # Pad final init chunk to exact batch_chunk_size to reuse JIT shape
                    pad = chunk - n_cur
                    th_padded = np.vstack([th_chunk, np.repeat(th_chunk[:1], pad, axis=0)])
                    ll_padded = np.asarray(loglikelihood(th_padded), dtype=np.float64).reshape(-1)
                    ll_all[start:stop] = ll_padded[:n_cur]
                else:
                    ll_all[start:stop] = np.asarray(
                        loglikelihood(th_chunk), dtype=np.float64
                    ).reshape(-1)
            ll_all = np.where(np.isfinite(ll_all), ll_all, -np.inf)
            out = np.where(valid, ll_all, -np.inf)
            eval_counter[0] += int(np.sum(valid))
        else:
            theta_valid = transform.to_physical(u2[valid])
            ll_valid = np.asarray(loglikelihood(theta_valid), dtype=np.float64).reshape(-1)
            ll_valid = np.where(np.isfinite(ll_valid), ll_valid, -np.inf)
            out[valid] = ll_valid
            eval_counter[0] += int(np.sum(valid))

        res = out.astype(np_dtype)
        return res[0] if was_1d else res

    def batched_ll(u_batch):
        return jax.pure_callback(
            _eval_array,
            jax.ShapeDtypeStruct((u_batch.shape[0],), dtype),
            u_batch,
        )

    def single_ll(u_single):
        return jax.pure_callback(
            _eval_array,
            jax.ShapeDtypeStruct((), dtype),
            u_single,
            vmap_method="legacy_vectorized",
        )

    return batched_ll, single_ll, eval_counter


def _normalize_method(method: str) -> str:
    m = str(method).lower().strip().replace("-", "_")
    if m in ("acceptance_walk", "ns_aw", "aw", "blackjax_ns", "blackjax"):
        return "acceptance_walk"
    if m in ("nss", "slice", "blackjax_nss"):
        return "nss"
    if m in ("swig", "coordinate_slice"):
        return "swig"
    raise ValueError(
        f"Unsupported blackjax-ns method {method!r}. "
        "Choose 'acceptance_walk' (or 'ns_aw'), 'nss', or 'swig'."
    )


def run_blackjax_ns(
    loglikelihood: Callable,
    priors: Mapping[str, Any],
    *,
    method: str = "acceptance_walk",
    num_live: int = 1000,
    num_delete: int | None = None,
    num_inner_steps: int | None = None,
    target_acceptance: float | None = None,
    n_accept: int | None = None,
    initial_scale: float | None = None,
    adapt_rate: float = 0.5,
    dlogz: float = 0.1,
    max_iterations: int = 20000,
    periodic: Sequence[int] | None = None,
    seed: int = 42,
    x64: bool = True,
    n_evidence_draws: int = 200,
    n_samples: int | None = None,
    fixed_batch_size: bool = True,
    jax_likelihood: bool = False,
    progress: bool = True,
    log_interval: int = 25,
) -> BlackJAXNSResult:
    """Run GPU-batched Nested Sampling using ``blackjax.ns`` (NS-AW or NSS).

    Parameters
    ----------
    loglikelihood : callable
        Batched log-likelihood ``f(theta) -> (N,)`` accepting physical
        parameters ``theta`` of shape ``(N, D)`` (or pure JAX callable taking
        unit-cube ``(D,)`` when ``jax_likelihood=True``).
    priors : Mapping[str, bilby.core.prior.Prior]
        Ordered mapping of parameter names to Bilby prior objects.
    method : {'acceptance_walk', 'ns_aw', 'nss', 'swig'}, default 'acceptance_walk'
        Nested sampling transition kernel. ``'acceptance_walk'`` is the
        batched bilby/dynesty-style Acceptance Walk kernel (recommended for
        GPU throughput); ``'nss'`` / ``'swig'`` use ``blackjax.ns.nss``.
    num_live : int, default 1000
        Number of active live points.
    num_delete : int, optional
        Number of lowest-likelihood particles replaced per iteration (GPU batch
        size ``k``). Defaults to ``min(500, num_live // 2)`` (clamped to
        ``[1, num_live - 1]``). For ``IMRPhenomXPHM`` on NVIDIA GPUs, choosing
        ``num_delete = 2^k - 1`` (e.g. ``255`` or ``511``) avoids power-of-two
        XLA slowdown (Ng et al., arXiv:2612.06190v1).
    num_inner_steps : int, optional
        Number of inner MCMC/slice steps per particle replacement. Defaults to
        ``max(3 * ndim, 60)`` for ``acceptance_walk`` and ``max(3 * ndim, 15)``
        for ``nss``/``swig``.
    target_acceptance : float, optional
        Target Metropolis acceptance rate for ``acceptance_walk`` (default
        ``n_accept / num_inner_steps`` if ``n_accept`` is given, else ``0.30``).
    n_accept : int, optional
        Target number of accepted walk steps per replacement (bilby convention);
        sets ``target_acceptance = clip(n_accept / num_inner_steps, 0.05, 0.85)``
        and bumps ``num_inner_steps >= 2 * n_accept`` if not explicitly set.
    initial_scale : float, optional
        Initial proposal step-size multiplier (default ``2.38 / sqrt(ndim)``).
    adapt_rate : float, default 0.5
        Adaptation rate for the Acceptance Walk proposal scale.
    dlogz : float, default 0.1
        Stopping threshold on remaining evidence contribution:
        ``logaddexp(logZ, logZ_live) - logZ < dlogz``.
    max_iterations : int, default 20000
        Hard cap on nested sampling iterations.
    periodic : sequence of int, optional
        Indices of periodic parameters in ``priors`` ordering.
    seed : int, default 42
        PRNG seed for JAX live-point initialization, transitions, and evidence
        Monte Carlo resampling.
    x64 : bool, default True
        Enable 64-bit precision in JAX (recommended).
    n_evidence_draws : int, default 200
        Number of stochastic volume realizations passed to
        ``blackjax.ns.utils.log_weights`` to estimate ``(logZ, logZ_err)``.
    n_samples : int, optional
        Number of unweighted posterior draws to resample from dead + final live
        points. Defaults to ``max(4000, int(round(ess)))``.
    fixed_batch_size : bool, default True
        Pad/mask callback calls to constant batch length ``num_delete`` so
        JIT-compiled likelihoods (e.g. ``RippleWaveform``) compile only once.
    jax_likelihood : bool, default False
        If True, treat ``loglikelihood`` as a pure JAX-traceable function
        taking a single physical/unit-cube vector ``(D,)`` (bypasses
        ``pure_callback``; only supported when all priors are handled by caller
        or when ``loglikelihood`` accepts unit-cube inputs directly).
    progress : bool, default True
        Print concise periodic progress updates.
    log_interval : int, default 25
        Print progress every ``log_interval`` iterations when ``progress=True``.

    Returns
    -------
    BlackJAXNSResult
    """
    jax, jnp, ns_base, ns_adaptive, ns_nss, ns_utils = _require_blackjax_ns(x64=x64)
    dtype = jnp.float64 if x64 else jnp.float32
    norm_method = _normalize_method(method)

    transform = UnitHypercubePriorTransform(priors, periodic=periodic)
    ndim = transform.ndim
    if ndim < 1:
        raise ValueError("priors must contain at least one parameter.")

    num_live = int(num_live)
    if num_live < 4:
        raise ValueError(f"num_live must be >= 4, got {num_live}.")
    if num_delete is None:
        num_delete = min(500, max(1, num_live // 2))
    num_delete = int(num_delete)
    if not (1 <= num_delete < num_live):
        raise ValueError(
            f"num_delete must satisfy 1 <= num_delete < num_live ({num_live}), got {num_delete}."
        )

    if num_inner_steps is None:
        if norm_method == "acceptance_walk":
            base_steps = max(3 * ndim, 60)
            if n_accept is not None:
                base_steps = max(base_steps, int(2 * int(n_accept)))
            num_inner_steps = base_steps
        else:
            num_inner_steps = max(3 * ndim, 15)
    num_inner_steps = int(num_inner_steps)

    if target_acceptance is None:
        if n_accept is not None:
            target_acceptance = float(np.clip(int(n_accept) / max(num_inner_steps, 1), 0.05, 0.85))
        else:
            target_acceptance = 0.30
    target_acceptance = float(target_acceptance)

    if jax_likelihood:
        eval_counter = [0]

        def single_ll(u_single):
            return jnp.asarray(loglikelihood(u_single), dtype=dtype)

        batched_ll = jax.vmap(single_ll)
    else:
        batched_ll, single_ll, eval_counter = _make_batched_callback_likelihood(
            jax,
            jnp,
            loglikelihood,
            transform,
            batch_chunk_size=num_delete,
            fixed_batch_size=fixed_batch_size,
            dtype=dtype,
        )

    rng_key = jax.random.PRNGKey(int(seed))
    rng_key, init_pos_key, init_param_key = jax.random.split(rng_key, 3)
    initial_positions = jax.random.uniform(
        init_pos_key, shape=(num_live, ndim), minval=0.0, maxval=1.0, dtype=dtype
    )

    if norm_method == "acceptance_walk":
        init_fn, step_kernel = _build_acceptance_walk_algorithm(
            jax,
            jnp,
            ns_base,
            ns_adaptive,
            batched_loglikelihood_fn=batched_ll,
            ndim=ndim,
            num_delete=num_delete,
            num_inner_steps=num_inner_steps,
            periodic_mask_np=transform.periodic_mask,
            target_acceptance=target_acceptance,
            initial_scale=initial_scale,
            adapt_rate=adapt_rate,
            dtype=dtype,
        )
        state = init_fn(initial_positions, rng_key=init_param_key)
    else:
        if transform.periodic:
            warnings.warn(
                f"Periodic indices {transform.periodic} are not wrapped toroidally under "
                f"method={norm_method!r} (slice stepping-out enforces hard [0, 1] unit-cube bounds). "
                "Use method='acceptance_walk' for toroidal wrapping across periodic seams.",
                UserWarning,
                stacklevel=2,
            )
        # Unit-cube flat prior for NSS / SWIG (bounded strictly to [0, 1]^D so
        # slice stepping-out stays bounded even on periodic coordinates).
        def logprior_unit(u):
            inb = jnp.all((u >= 0.0) & (u <= 1.0))
            return jnp.where(inb, jnp.asarray(0.0, dtype=dtype), jnp.asarray(-jnp.inf, dtype=dtype))

        api_fn = ns_nss.as_top_level_api if norm_method == "nss" else ns_nss.swig_as_top_level_api
        algo = api_fn(
            logprior_fn=logprior_unit,
            loglikelihood_fn=single_ll,
            num_inner_steps=num_inner_steps,
            num_delete=num_delete,
        )
        state = algo.init(initial_positions)
        step_kernel = algo.step

    step_fn = jax.jit(step_kernel)

    t0 = time.perf_counter()
    dead_infos = []
    n_iter = 0

    if progress:
        print(
            f"> Running blackjax-ns ({norm_method}): ndim={ndim}, nlive={num_live}, "
            f"k={num_delete}, steps={num_inner_steps}, dlogz={dlogz}"
        )

    while n_iter < int(max_iterations):
        logz = float(state.integrator.logZ)
        logz_live = float(state.integrator.logZ_live)
        if np.isfinite(logz) and np.isfinite(logz_live):
            dlogz_rem = float(np.logaddexp(logz, logz_live) - logz)
            if dlogz_rem < float(dlogz):
                break
        elif np.isfinite(logz) and not np.isfinite(logz_live):
            break

        rng_key, step_key = jax.random.split(rng_key)
        state, info = step_fn(step_key, state)
        dead_infos.append(info)
        n_iter += 1

        if progress and (n_iter == 1 or n_iter % max(int(log_interval), 1) == 0):
            lz = float(state.integrator.logZ)
            lzl = float(state.integrator.logZ_live)
            rem = float(np.logaddexp(lz, lzl) - lz) if np.isfinite(lz) else np.inf
            extra = ""
            if norm_method == "acceptance_walk":
                extra = (
                    f" | acc={float(info.update_info.acceptance_rate):.3f}"
                    f" | scale={float(info.update_info.scale):.4f}"
                )
            print(
                f"  [iter {n_iter:4d}] logZ={lz:10.3f} | dlogZ_rem={rem:8.4f}"
                f" | calls={eval_counter[0]}{extra}"
            )

    wall_time = time.perf_counter() - t0

    # Finalise dead + remaining live particles and compute Skilling evidence & ESS
    dead_all = ns_utils.finalise(state, dead_infos, update_info=False)
    rng_key, weight_key, sample_key = jax.random.split(rng_key, 3)
    logw_draws = np.asarray(
        ns_utils.log_weights(weight_key, dead_all, shape=int(n_evidence_draws)),
        dtype=np.float64,
    )  # (n_dead_total, n_evidence_draws)

    # Evidence distribution across stochastic prior-volume realizations
    m_max = np.max(logw_draws, axis=0, keepdims=True)
    logz_samples = (m_max + np.log(np.sum(np.exp(logw_draws - m_max), axis=0, keepdims=True))).reshape(-1)
    log_evidence = float(np.mean(logz_samples))
    log_evidence_err = float(np.std(logz_samples, ddof=1)) if logz_samples.size > 1 else 0.0

    # Rao-Blackwellized normalized posterior log-weights averaged over volume realizations & Kish ESS
    logp_draws = logw_draws - logz_samples[None, :]
    row_max = np.max(logp_draws, axis=-1, keepdims=True)
    dead_logw = (
        row_max[:, 0]
        + np.log(np.mean(np.exp(logp_draws - row_max), axis=-1))
    )
    dead_logw_norm = dead_logw - np.max(dead_logw)
    w_lin = np.exp(dead_logw_norm)
    w_sum = float(np.sum(w_lin))
    w_prob = w_lin / w_sum
    ess = float((w_sum * w_sum) / float(np.sum(w_lin * w_lin)))

    dead_u = np.asarray(dead_all.particles.position, dtype=np.float64)
    dead_logl = np.asarray(dead_all.particles.loglikelihood, dtype=np.float64)
    dead_logl_birth = np.asarray(dead_all.particles.loglikelihood_birth, dtype=np.float64)
    dead_theta = dead_u if jax_likelihood else transform.to_physical(dead_u)

    # Importance-resample unweighted posterior draws
    n_out = int(n_samples) if n_samples is not None else max(4000, int(round(ess)))
    np_rng = np.random.default_rng(int(jax.random.randint(sample_key, (), 0, 2**31 - 1)))
    idx = np_rng.choice(dead_theta.shape[0], size=n_out, replace=True, p=w_prob)
    samples = dead_theta[idx]
    samples_logl = dead_logl[idx]
    samples_logp = (
        np.zeros(n_out, dtype=np.float64)
        if jax_likelihood
        else transform.log_prior_physical(samples)
    )
    samples_logw = dead_logw[idx]

    final_scale = None
    if norm_method == "acceptance_walk" and "scale" in state.inner_kernel_params:
        final_scale = float(state.inner_kernel_params["scale"])

    if progress:
        print(
            f"> blackjax-ns ({norm_method}) finished in {wall_time:.2f}s "
            f"({n_iter} iters, {eval_counter[0]} evals): "
            f"logZ = {log_evidence:.4f} +/- {log_evidence_err:.4f}, ESS = {ess:.1f}"
        )

    return BlackJAXNSResult(
        samples=samples,
        logl=samples_logl,
        logp=samples_logp,
        logw=samples_logw,
        log_evidence=log_evidence,
        log_evidence_err=log_evidence_err,
        ess=ess,
        dead_samples=dead_theta,
        dead_logl=dead_logl,
        dead_logl_birth=dead_logl_birth,
        dead_logw=dead_logw,
        method=norm_method,
        n_iterations=n_iter,
        n_likelihood_calls=int(eval_counter[0]),
        wall_time=wall_time,
        parameter_names=list(transform.parameter_names),
        final_scale=final_scale,
    )
