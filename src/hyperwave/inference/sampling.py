import multiprocessing as mp
import os
import pickle
import warnings
from typing import Callable, Dict, Optional

import bilby
import numpy as np

# imports for Eryn (optional so pocomc / dynesty / blackjax-ns work without eryn installed)
from .blackjax_ns import blackjax_ns_available, run_blackjax_ns
from .priors import wrapper_for_eryn, wrapper_for_pocomc

try:
    from eryn.backends import HDFBackend
    from eryn.ensemble import EnsembleSampler
    from eryn.prior import ProbDistContainer
    from eryn.state import State
except ImportError:
    HDFBackend = EnsembleSampler = ProbDistContainer = State = None

try:
    import pocomc as pc
except ImportError:
    warnings.warn(
        "POCOMC is not installed. Please install it to use the POCOMC sampler.",
        ImportWarning,
    )
    pc = None

_BLACKJAX_NS_ALIASES = frozenset({
    "blackjax-ns",
    "blackjax_ns",
    "blackjax",
    "ns-aw",
    "ns_aw",
    "blackjax-nss",
    "blackjax_nss",
    "nss",
})


def _is_blackjax_ns(name: str) -> bool:
    return name.lower().strip() in _BLACKJAX_NS_ALIASES


def _default_blackjax_method(name: str) -> str:
    n = name.lower().strip().replace("-", "_")
    if n in ("blackjax_nss", "nss"):
        return "nss"
    return "acceptance_walk"


def _eryn_thermodynamic_evidence(backend_file: str, discard: int = 0) -> tuple[float, float]:
    """Compute thermodynamic-integration evidence ``(logZ, logZ_err)`` from an Eryn HDF5 file.

    Uses ``ln Z = integral_0^1 <ln L>_beta d(beta)`` evaluated via the
    trapezoidal rule across inverse temperatures ``betas`` stored in the
    parallel-tempered Eryn backend. Note that ``logZ_err`` assumes uncorrelated
    post-discard steps (no autocorrelation-time ``tau_int`` inflation) and
    requires a ladder spanning ``beta in [0, 1]``.
    """
    if HDFBackend is None:
        raise ImportError("Eryn is not installed; cannot load Eryn HDF5 backend.")
    if not os.path.exists(backend_file):
        raise FileNotFoundError(f"File {backend_file} does not exist.")
    backend = HDFBackend(backend_file)
    betas = np.asarray(backend.get_betas(discard=discard), dtype=float)
    logl = np.asarray(backend.get_log_like(discard=discard), dtype=float)
    if betas.ndim == 2:
        beta_vec = np.nanmean(betas, axis=0)
    else:
        beta_vec = betas.reshape(-1)
    if beta_vec.size < 2:
        raise ValueError(
            "Thermodynamic integration requires at least 2 temperatures (ntemps >= 2)."
        )
    if logl.ndim == 3:
        mean_per_step = np.nanmean(logl, axis=2)  # (nsteps, ntemps)
        mean_ll = np.nanmean(mean_per_step, axis=0)
        n_steps = max(mean_per_step.shape[0], 1)
        se_ll = (
            np.nanstd(mean_per_step, axis=0, ddof=1) / np.sqrt(n_steps)
            if n_steps > 1
            else np.zeros_like(mean_ll)
        )
    elif logl.ndim == 2:
        mean_ll = np.nanmean(logl, axis=0)
        se_ll = np.nanstd(logl, axis=0, ddof=1) / np.sqrt(max(logl.shape[0], 1))
    else:
        raise ValueError(f"Unexpected Eryn log_like shape {logl.shape} for TI evidence.")

    order = np.argsort(beta_vec)
    b = beta_vec[order]
    m = mean_ll[order]
    s = se_ll[order]
    if b[0] > 1e-3 or abs(b[-1] - 1.0) > 1e-3:
        warnings.warn(
            f"Eryn inverse-temperature ladder spans [{b[0]:.4g}, {b[-1]:.4g}] rather than "
            "[0, 1]; thermodynamic integration may miss the low-beta or high-beta tail.",
            UserWarning,
            stacklevel=2,
        )

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    logz = float(trapz_fn(m, b))
    db = np.diff(b)
    w = np.zeros_like(b)
    w[0] = 0.5 * db[0]
    w[-1] = 0.5 * db[-1]
    if b.size > 2:
        w[1:-1] = 0.5 * (db[:-1] + db[1:])
    logz_err = float(np.sqrt(np.sum((w * s) ** 2)))
    return logz, logz_err


class LVKinference:
    """
    A unified inference runner supporting Eryn, pocoMC, dynesty, factorized_is, and blackjax-ns.

    Attributes
    ----------
    loglikelihood : Callable
        Log-likelihood function.
    sampler_name : str
        Name of the sampler to use (``"eryn"``, ``"pocomc"``, ``"dynesty"``,
        ``"factorized_is"``, or ``"blackjax-ns"`` / ``"ns-aw"`` / ``"nss"``).
    priors : dict
        Dictionary of user-supplied priors.
    noise_priors : dict
        Dictionary of priors for noise-related parameters.
    common_params : dict
        Dictionary of parameters common to all samplers (e.g., save_dir, TAG, like).
    sampler_kwargs : dict
        Additional keyword arguments specific to the sampler.
    """

    def __init__(
        self,
        loglikelihood: Callable,
        sampler_name: str,
        priors: Dict[str, bilby.prior.Prior],
        noise_priors: Optional[Dict[str, bilby.prior.Prior]] = None,
        common_params: Optional[Dict] = None,
        sampler_kwargs: Optional[Dict] = None,
        periodic: Optional[list] = None,
    ):
        self.loglikelihood = loglikelihood
        self.sampler_name = sampler_name.lower()
        self.user_priors = priors
        self.noise_priors = noise_priors or {}
        self.common = common_params or {}
        self.kwargs = sampler_kwargs or {}
        self.periodic = periodic
        self._log_evidence: Optional[float] = None
        self._log_evidence_err: Optional[float] = None
        self._extra_metadata: Dict = {}
        self._fis_param_names: Optional[list] = None
        self._prepare_priors()

    def _prepare_priors(self):
        """Construct full Bilby prior dictionary with user and noise parameters."""
        self.priors = bilby.core.prior.PriorDict(self.user_priors)
        like_name = str(self.common.get("like", "hyperbolic")).lower()
        no_noise_likes = {
            "gauss",
            "gaussian",
            "td_gauss",
            "td_gaussian",
            "hyperbolic_fixed",
            "td_hyperbolic_fixed",
        }
        if self.noise_priors and like_name not in no_noise_likes:
            self.priors.update(self.noise_priors)
        self.ndims = len(self.priors)
        # Normalize `self.periodic` to be a list of integer indices.
        # Allow users to pass parameter NAMES (strings) or indices (ints).
        if self.periodic is not None and len(self.periodic) > 0:
            if all(isinstance(p, str) for p in self.periodic):
                name_list = list(self.priors.keys())
                try:
                    self.periodic = [name_list.index(p) for p in self.periodic]
                except ValueError as exc:
                    raise ValueError(
                        f"One or more periodic parameter names not found in priors: {self.periodic}"
                    ) from exc
            else:
                self.periodic = [int(p) for p in self.periodic]

    def _prepare_eryn_priors(self):
        if ProbDistContainer is None:
            raise ImportError(
                "Eryn is not installed. Please install eryn to use the 'eryn' sampler."
            )
        priors_in = {
            i: wrapper_for_eryn(self.priors[key], str(key))
            for i, key in enumerate(self.priors.keys())
        }
        priors = ProbDistContainer(priors_in)
        return priors

    def _prepare_pocomc_priors(self):
        return pc.Prior([wrapper_for_pocomc(self.priors[key], key) for key in self.priors])

    def run(self):
        """Dispatch the sampler execution based on the chosen method."""
        if self.sampler_name == "eryn":
            self.eryn_priors = self._prepare_eryn_priors()
            self._run_eryn()
        elif self.sampler_name == "pocomc":
            self._run_pocomc()
        elif self.sampler_name == "dynesty":
            self._run_dynesty()
        elif self.sampler_name == "factorized_is":
            self._run_factorized_is()
        elif _is_blackjax_ns(self.sampler_name):
            self._run_blackjax_ns()
        else:
            raise ValueError(
                "Unsupported sampler. Choose 'eryn', 'pocomc', 'dynesty', "
                "'factorized_is', or 'blackjax-ns' ('ns-aw' / 'nss')."
            )

    def _run_eryn(self):
        """Run inference using the Eryn sampler."""
        periodic = {"model_0": {}}
        name_list = list(self.priors.keys())
        for idx in self.periodic or []:
            prior = self.priors[name_list[idx]]
            if not hasattr(prior, "maximum"):
                raise ValueError(f"Periodic prior {prior.name} has no maximum")
            periodic["model_0"][idx] = prior.maximum

        nwalkers = self.kwargs.get("nwalkers", 2 * self.ndims)
        ntemps = self.kwargs.get("ntemps", 5)
        burn = self.kwargs.get("burn", 100)
        nsteps = self.kwargs.get("nsteps", 200)
        thin = self.kwargs.get("thin", 1)
        extra = {}
        if self.kwargs.get("moves") is not None:
            extra["moves"] = self.kwargs["moves"]
        if self.kwargs.get("update_fn") is not None:
            extra["update_fn"] = self.kwargs["update_fn"]
            extra["update_iterations"] = int(self.kwargs.get("update_iterations", 100))

        init_coords = self.kwargs.get("init_coords")
        if init_coords is not None:
            coords = np.asarray(init_coords).reshape((ntemps, nwalkers, self.ndims))
        else:
            tmp = self.eryn_priors.rvs(size=nwalkers * ntemps)
            coords = tmp.reshape((ntemps, nwalkers, self.ndims))

        logl = self.loglikelihood(coords.reshape(ntemps * nwalkers, self.ndims)).reshape(
            ntemps, nwalkers
        )
        state = State(coords[:, :, np.newaxis, :], log_like=logl)

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        backend_file = self.common["save_dir"] + f"/chains/{self.common['TAG']}_eryn.h5"
        if os.path.exists(backend_file):
            os.remove(backend_file)
        backend = HDFBackend(backend_file)
        sampler = EnsembleSampler(
            nwalkers,
            self.ndims,
            self.loglikelihood,
            self.eryn_priors,
            tempering_kwargs=dict(betas=np.linspace(1.0, 0.0, ntemps), stop_adaptation=burn),
            vectorize=True,
            periodic=periodic,
            backend=backend,
            **extra,
        )

        print("> Running Eryn MCMC...")
        sampler.run_mcmc(state, nsteps, burn=burn, progress=True, thin_by=thin)
        print(f"> Eryn sampling finished. Output at: {backend.filename}")

    def get_samples(self, thin=2):
        """Load posterior samples from the configured sampler backend."""
        if self.sampler_name == "eryn":
            out_file = f"{self.common['save_dir']}/chains/{self.common['TAG']}_eryn.h5"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            backend = HDFBackend(out_file)
            samples = self.get_clean_chain(backend.get_chain(thin=thin)["model_0"], self.ndims)
            return samples
        elif self.sampler_name == "pocomc":
            out_file = f"{self.common['save_dir']}/chains/POCO_{self.common['TAG']}_pocomc.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr"))
            if logz is not None:
                self._log_evidence = float(logz)
            if logzerr is not None:
                self._log_evidence_err = float(logzerr)
            return data["samples"]
        elif self.sampler_name == "dynesty":
            out_file = f"{self.common['save_dir']}/chains/DYNESTY_{self.common['TAG']}_dynesty.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr"))
            if logz is not None:
                self._log_evidence = float(logz)
            if logzerr is not None:
                self._log_evidence_err = float(logzerr)
            return data["samples"]
        elif self.sampler_name == "factorized_is":
            out_file = f"{self.common['save_dir']}/chains/FIS_{self.common['TAG']}_factorized_is.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr"))
            if logz is not None:
                self._log_evidence = float(logz)
            if logzerr is not None:
                self._log_evidence_err = float(logzerr)
            if data.get("extra_metadata") is not None:
                self._extra_metadata = dict(data["extra_metadata"])
            if data.get("parameter_names") is not None:
                self._fis_param_names = list(data["parameter_names"])
            return data["samples"]
        elif _is_blackjax_ns(self.sampler_name):
            out_file = f"{self.common['save_dir']}/chains/BJNS_{self.common['TAG']}_blackjax_ns.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            if data.get("log_evidence") is not None:
                self._log_evidence = float(data["log_evidence"])
            if data.get("log_evidence_err") is not None:
                self._log_evidence_err = float(data["log_evidence_err"])
            return data["samples"]
        else:
            raise ValueError(
                "Unsupported sampler. Choose 'eryn', 'pocomc', 'dynesty', "
                "'factorized_is', or 'blackjax-ns' ('ns-aw' / 'nss')."
            )

    def get_evidence(self, discard: int = 0) -> tuple[float, float]:
        """Return ``(log_evidence, log_evidence_err)`` for the configured sampler.

        - ``blackjax-ns``: Skilling nested-sampling evidence from Monte Carlo
          volume realizations (``blackjax.ns.utils.log_weights``).
        - ``factorized_is``: Marginal likelihood from 5-stage factorized IS.
        - ``dynesty``: Nested-sampling evidence saved during :meth:`_run_dynesty`.
        - ``pocomc``: SMC evidence saved during :meth:`_run_pocomc`.
        - ``eryn``: Thermodynamic integration across parallel-tempered chains.
        """
        if _is_blackjax_ns(self.sampler_name):
            res = getattr(self, "_last_blackjax_result", None)
            if res is not None:
                return float(res.log_evidence), float(res.log_evidence_err)
            out_file = f"{self.common['save_dir']}/chains/BJNS_{self.common['TAG']}_blackjax_ns.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            return float(data["log_evidence"]), float(data["log_evidence_err"])
        elif self.sampler_name == "factorized_is":
            if self._log_evidence is not None:
                err = self._log_evidence_err if self._log_evidence_err is not None else np.nan
                return float(self._log_evidence), float(err)
            out_file = f"{self.common['save_dir']}/chains/FIS_{self.common['TAG']}_factorized_is.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr", np.nan))
            if logz is None:
                raise RuntimeError("Saved factorized_is output does not contain evidence.")
            return float(logz), float(logzerr)
        elif self.sampler_name == "dynesty":
            if self._log_evidence is not None:
                err = self._log_evidence_err if self._log_evidence_err is not None else np.nan
                return float(self._log_evidence), float(err)
            out_file = f"{self.common['save_dir']}/chains/DYNESTY_{self.common['TAG']}_dynesty.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr", np.nan))
            if logz is None:
                raise RuntimeError("Saved dynesty output does not contain evidence.")
            return float(logz), float(logzerr)
        elif self.sampler_name == "pocomc":
            out_file = f"{self.common['save_dir']}/chains/POCO_{self.common['TAG']}_pocomc.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr", np.nan))
            if logz is None:
                raise RuntimeError(
                    "Saved pocoMC output does not contain evidence; re-run with a pocoMC "
                    "version exposing sampler.evidence()."
                )
            return float(logz), float(logzerr if logzerr is not None else np.nan)
        elif self.sampler_name == "eryn":
            backend_file = f"{self.common['save_dir']}/chains/{self.common['TAG']}_eryn.h5"
            return _eryn_thermodynamic_evidence(backend_file, discard=discard)
        else:
            raise ValueError(
                "Unsupported sampler. Choose 'eryn', 'pocomc', 'dynesty', "
                "or 'blackjax-ns' ('ns-aw' / 'nss')."
            )

    def get_clean_chain(self, coords, ndim, temp=0):
        """A silly function to get the clean parameter chains out from Eryn.
        In the future it will not be needed.
        """
        naninds = np.logical_not(np.isnan(coords[:, temp, :, :, 0].flatten()))
        print(np.sum(naninds))
        samples_in = np.zeros((coords[:, temp, :, :, 0].flatten()[naninds].shape[0], ndim))
        for d in range(ndim):
            givenparam = coords[:, temp, :, :, d].flatten()
            samples_in[:, d] = givenparam[np.logical_not(np.isnan(givenparam))]
        return samples_in

    def get_result(self, injection=None, parameter_names=None, thin=2):
        """Return the posterior as a :class:`hyperwave.Result`.

        ``parameter_names`` defaults to the prior order (science parameters
        followed by the noise-shape nuisance parameters). ``injection`` is an
        optional ``{name: truth}`` mapping used by the calibration/PP-tests.
        """
        from ..result import Result

        samples = self.get_samples(thin=thin)
        if parameter_names is None:
            if self.sampler_name == "factorized_is" and self._fis_param_names:
                parameter_names = list(self._fis_param_names)
            else:
                parameter_names = [str(k) for k in self.priors.keys()]
        names = list(parameter_names)[: samples.shape[1]]
        names += [f"param_{i}" for i in range(len(names), samples.shape[1])]
        bounds = {}
        for key in self.priors.keys():
            pr = self.priors[key]
            if hasattr(pr, "minimum") and hasattr(pr, "maximum"):
                bounds[str(key)] = (float(pr.minimum), float(pr.maximum))
        log_evidence = self._log_evidence
        log_evidence_err = self._log_evidence_err
        try:
            log_evidence, log_evidence_err = self.get_evidence()
        except Exception:
            pass
        metadata = {"tag": self.common.get("TAG"), "ndim": int(self.ndims)}
        if self._extra_metadata:
            metadata.update(self._extra_metadata)
        if _is_blackjax_ns(self.sampler_name):
            res = getattr(self, "_last_blackjax_result", None)
            if res is not None:
                metadata.update({
                    "method": res.method,
                    "ess": float(res.ess),
                    "n_iterations": int(res.n_iterations),
                    "n_likelihood_calls": int(res.n_likelihood_calls),
                    "wall_time": float(res.wall_time),
                })
        return Result(
            samples,
            names,
            injection=injection,
            log_evidence=log_evidence,
            log_evidence_err=log_evidence_err,
            sampler=self.sampler_name,
            priors=bounds or None,
            metadata=metadata,
        )

    def _run_blackjax_ns(self):
        """Run inference using ``blackjax-ns`` (batched Acceptance Walk or NSS)."""
        if not blackjax_ns_available():
            raise ImportError(
                "blackjax-ns requires 'jax' and 'blackjax' (with blackjax.ns). "
                "Install them with `pip install 'hyperwave[ns]'`."
            )
        kw = dict(self.kwargs)
        method = kw.pop("method", _default_blackjax_method(self.sampler_name))
        res = run_blackjax_ns(
            self.loglikelihood,
            self.priors,
            method=method,
            periodic=self.periodic,
            **kw,
        )
        self._last_blackjax_result = res
        self._log_evidence = float(res.log_evidence)
        self._log_evidence_err = float(res.log_evidence_err)

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        out_file = os.path.join(chains_dir, f"BJNS_{self.common['TAG']}_blackjax_ns.pkl")
        with open(out_file, "wb") as f:
            pickle.dump({
                "samples": res.samples,
                "logl": res.logl,
                "logp": res.logp,
                "logw": res.logw,
                "log_evidence": res.log_evidence,
                "log_evidence_err": res.log_evidence_err,
                "ess": res.ess,
                "dead_samples": res.dead_samples,
                "dead_logl": res.dead_logl,
                "dead_logl_birth": res.dead_logl_birth,
                "dead_logw": res.dead_logw,
                "method": res.method,
                "n_iterations": res.n_iterations,
                "n_likelihood_calls": res.n_likelihood_calls,
                "wall_time": res.wall_time,
                "parameter_names": res.parameter_names,
            }, f)
        print(
            f"> blackjax-ns sampling finished. logZ = {res.log_evidence:.4f} +/- "
            f"{res.log_evidence_err:.4f}. Output at: {out_file}"
        )

    def _run_factorized_is(self):
        """Run inference using the 5-stage Factorized Importance Sampler."""
        from dataclasses import fields

        from ..detectors.geometry import greenwich_mean_sidereal_time
        from ..likelihoods import GWLikelihoods
        from .factorized_is import (
            FactorizedEvent,
            FactorizedImportanceSampler,
            FactorizedISConfig,
            lambda_tilde,
        )

        # Resolve GWLikelihoods instance (either passed directly or bound method)
        gw_like = self.kwargs.get("gw_likelihood")
        inferred_kind = None
        if gw_like is None:
            if isinstance(self.loglikelihood, GWLikelihoods):
                gw_like = self.loglikelihood
            elif hasattr(self.loglikelihood, "__self__") and isinstance(
                self.loglikelihood.__self__, GWLikelihoods
            ):
                gw_like = self.loglikelihood.__self__
                meth_name = getattr(self.loglikelihood, "__name__", "").lower()
                if "gauss" in meth_name:
                    inferred_kind = "gaussian"
                elif "hyperbolic" in meth_name:
                    inferred_kind = "hyperbolic"

        like_name = str(self.common.get("like", inferred_kind or "hyperbolic")).lower()
        target_kind = "gaussian" if like_name in ("gauss", "gaussian") else "hyperbolic"

        # Infer trigger chirp mass and coalescence time
        u_priors = self.user_priors or {}
        mc_ref = self.kwargs.get("chirp_mass_ref")
        mc_hw = self.kwargs.get("mc_halfwidth")
        if "chirp_mass" in u_priors:
            p_mc = u_priors["chirp_mass"]
            if mc_ref is None:
                mc_ref = 0.5 * (float(p_mc.minimum) + float(p_mc.maximum))
            if mc_hw is None:
                mc_hw = 0.5 * (float(p_mc.maximum) - float(p_mc.minimum))
        if mc_ref is None:
            raise ValueError(
                "factorized_is requires 'chirp_mass_ref' in sampler_kwargs or a "
                "'chirp_mass' prior in priors."
            )
        mc_ref = float(mc_ref)

        trig_time = self.kwargs.get("trigger_time")
        t_hw = self.kwargs.get("t_halfwidth")
        if "geocent_time" in u_priors:
            p_tc = u_priors["geocent_time"]
            if trig_time is None:
                trig_time = 0.5 * (float(p_tc.minimum) + float(p_tc.maximum))
            if t_hw is None:
                t_hw = 0.5 * (float(p_tc.maximum) - float(p_tc.minimum))
        if trig_time is None and gw_like is not None:
            low = getattr(gw_like._template, "template", gw_like._template)
            static = getattr(low, "static_parameters", None) or {}
            trig_time = float(static.get("geocent_time", getattr(low, "trigger_time", 0.0)))
        trig_time = 0.0 if trig_time is None else float(trig_time)

        # Build FactorizedISConfig
        cfg_in = self.kwargs.get("config")
        if isinstance(cfg_in, FactorizedISConfig):
            cfg = cfg_in
        else:
            cfg_kw = {}
            include_tides = self.kwargs.get(
                "include_tides",
                any(k in u_priors for k in ("lambda_tilde", "lambda_1", "lambda_2")),
            )
            cfg_kw["include_tides"] = bool(include_tides)
            if mc_hw is not None:
                cfg_kw["mc_halfwidth"] = float(mc_hw)
            if t_hw is not None:
                cfg_kw["t_halfwidth"] = float(t_hw)
            if "mass_ratio" in u_priors:
                p_q = u_priors["mass_ratio"]
                cfg_kw["q_range"] = (float(p_q.minimum), float(p_q.maximum))
                cfg_kw.setdefault("mass_prior", "chirp_q_uniform")
            if "chi_1" in u_priors:
                p_c = u_priors["chi_1"]
                cfg_kw["chi_max"] = max(abs(float(p_c.minimum)), abs(float(p_c.maximum)))
            if "luminosity_distance" in u_priors:
                p_d = u_priors["luminosity_distance"]
                cfg_kw["distance_range"] = (float(p_d.minimum), float(p_d.maximum))
                if hasattr(p_d, "alpha"):
                    cfg_kw["distance_power"] = float(p_d.alpha)
                elif isinstance(p_d, bilby.core.prior.Uniform):
                    cfg_kw["distance_power"] = 0.0
            if "lambda_1" in u_priors:
                cfg_kw["lambda_max"] = float(u_priors["lambda_1"].maximum)
            if "ra" not in u_priors and "dec" not in u_priors and gw_like is not None:
                low = getattr(gw_like._template, "template", gw_like._template)
                static = getattr(low, "static_parameters", None) or {}
                if "ra" in static and "dec" in static:
                    gmst = (
                        float(greenwich_mean_sidereal_time(trig_time))
                        if trig_time != 0.0
                        else 0.0
                    )
                    cfg_kw["fixed_sky"] = (
                        (float(static["ra"]) - gmst) % (2.0 * np.pi),
                        float(np.sin(float(static["dec"]))),
                    )
            if self.noise_priors:
                a_priors = [v for k, v in self.noise_priors.items() if str(k).startswith("alpha")]
                d_priors = [v for k, v in self.noise_priors.items() if str(k).startswith("delta")]
                if a_priors:
                    cfg_kw["alpha_range"] = (
                        float(a_priors[0].minimum),
                        float(a_priors[0].maximum),
                    )
                if d_priors:
                    cfg_kw["delta_range"] = (
                        float(d_priors[0].minimum),
                        float(d_priors[0].maximum),
                    )
            if gw_like is not None:
                cfg_kw["nsegs"] = int(getattr(gw_like, "_nsegs", 4))
                cfg_kw["shape_per_detector"] = bool(
                    getattr(gw_like, "_shape_per_detector", True)
                )
                low = getattr(gw_like._template, "template", gw_like._template)
                if hasattr(low, "approximant"):
                    cfg_kw["approximant"] = str(low.approximant)
                if hasattr(low, "reference_frequency"):
                    cfg_kw["f_ref"] = float(low.reference_frequency)
                f_arr = np.asarray(gw_like._f, dtype=float)
                cfg_kw["f_min"] = float(f_arr[0])
                cfg_kw["f_max"] = float(f_arr[-1])

            valid_fields = {f.name for f in fields(FactorizedISConfig)}
            for k, val in self.kwargs.items():
                if k in valid_fields:
                    cfg_kw[k] = val
            cfg = FactorizedISConfig(**cfg_kw)

        event = self.kwargs.get("event")
        if event is None:
            if gw_like is None:
                raise ValueError(
                    "factorized_is requires either a GWLikelihoods instance or "
                    "'event' (FactorizedEvent) in sampler_kwargs."
                )
            event = FactorizedEvent.from_gw_likelihood(
                gw_like,
                chirp_mass_ref=mc_ref,
                trigger_time=trig_time,
                config=cfg,
                compress=self.kwargs.get("compress", "auto"),
                device=cfg.device,
            )

        # Extra unmodelled parameters (e.g. precession tilts/azimuths) sampled from their Bilby prior
        extra_samplers = dict(self.kwargs.get("extra_prior_samplers") or {})
        handled_keys = {
            "chirp_mass",
            "mass_ratio",
            "mass_1",
            "mass_2",
            "chi_1",
            "chi_2",
            "a_1",
            "a_2",
            "lambda_1",
            "lambda_2",
            "lambda_tilde",
            "luminosity_distance",
            "cos_theta_jn",
            "cos_inclination",
            "theta_jn",
            "inclination",
            "ra",
            "dec",
            "sin_dec",
            "phi",
            "psi",
            "geocent_time",
            "delta_tc",
            "phase",
        }
        if gw_like is not None:
            for pname in gw_like._template.parameters:
                if pname not in handled_keys and pname not in extra_samplers and pname in u_priors:
                    pr = u_priors[pname]
                    extra_samplers[pname] = lambda n, r, _pr=pr: _pr.rescale(r.uniform(size=n))

        # Exact Bilby log prior in proposal coordinates when routing through GWLikelihoods
        custom_log_prior = self.kwargs.get("custom_log_prior")
        if (
            custom_log_prior is None
            and gw_like is not None
            and cfg.weight_backend != "compressed"
            and len(u_priors) > 0
            and self.kwargs.get("use_bilby_prior", True)
        ):
            wf_names = list(gw_like._template.parameters)
            extra_keys = set(extra_samplers.keys())

            def _bilby_log_prior(theta_wf: np.ndarray) -> np.ndarray:
                theta_wf = np.atleast_2d(np.asarray(theta_wf, dtype=float))
                n = len(theta_wf)
                lp = np.zeros(n, dtype=float)
                cols = {name: theta_wf[:, i] for i, name in enumerate(wf_names)}
                for name, pr in u_priors.items():
                    if name in extra_keys or name not in cols:
                        continue
                    lp = lp + np.asarray(pr.ln_prob(cols[name]), dtype=float)
                # Jacobians from Bilby angle coordinates to proposal (cos_i, sin_dec)
                if "theta_jn" in u_priors and "theta_jn" in cols:
                    lp = lp - np.log(np.maximum(np.sin(cols["theta_jn"]), 1e-300))
                elif "inclination" in u_priors and "inclination" in cols:
                    lp = lp - np.log(np.maximum(np.sin(cols["inclination"]), 1e-300))
                if "dec" in u_priors and "dec" in cols:
                    lp = lp - np.log(np.maximum(np.cos(cols["dec"]), 1e-300))
                if (
                    cfg.include_tides
                    and "lambda_1" in u_priors
                    and "lambda_2" in u_priors
                    and "lambda_1" in cols
                    and "lambda_2" in cols
                ):
                    if "mass_1" in cols and "mass_2" in cols:
                        m1, m2 = cols["mass_1"], cols["mass_2"]
                    else:
                        q = cols["mass_ratio"]
                        m1 = cols["chirp_mass"] * (1.0 + q) ** 0.2 / q**0.6
                        m2 = q * m1
                    a1 = lambda_tilde(m1, m2, 1.0, 0.0)
                    a2 = lambda_tilde(m1, m2, 0.0, 1.0)
                    lt = a1 * cols["lambda_1"] + a2 * cols["lambda_2"]
                    w1, w2 = a1 * cfg.lambda_max, a2 * cfg.lambda_max
                    span = np.minimum(np.minimum(lt, w1 + w2 - lt), np.minimum(w1, w2))
                    jac = span / np.maximum(a1 * a2, 1e-300)
                    lp = np.where(jac > 0.0, lp + np.log(np.maximum(jac, 1e-300)), -np.inf)
                return lp

            custom_log_prior = _bilby_log_prior

        sampler = FactorizedImportanceSampler(
            event=event,
            config=cfg,
            gw_likelihood=gw_like,
            extra_prior_samplers=extra_samplers,
            custom_log_prior=custom_log_prior,
        )
        print("> Running Factorized Importance Sampler...")
        fis_res = sampler.run(seed=self.kwargs.get("seed"))
        n_samples = self.kwargs.get("n_samples", cfg.atoms)
        res_rng = np.random.default_rng(int(self.kwargs.get("seed", cfg.seed)) + 101)
        use_gw_cols = fis_res.gw_samples is not None
        samples, param_names = fis_res.resample(
            kind=target_kind,
            n_samples=n_samples,
            rng=res_rng,
            use_gw_samples=use_gw_cols,
        )
        logz = float(fis_res.log_evidence[target_kind])
        logzerr = float(fis_res.log_evidence_err[target_kind])
        self._log_evidence = logz
        self._log_evidence_err = logzerr
        self._fis_param_names = list(param_names)
        extra_meta = {
            "factorized_is": {
                "target_kind": target_kind,
                "log_evidence": {k: float(v) for k, v in fis_res.log_evidence.items()},
                "log_evidence_err": {k: float(v) for k, v in fis_res.log_evidence_err.items()},
                "log_evidence_gw": {k: float(v) for k, v in fis_res.log_evidence_gw.items()},
                "ess": {k: float(v) for k, v in fis_res.ess.items()},
                "efficiency": {k: float(v) for k, v in fis_res.efficiency.items()},
                "log_evidence_t": float(fis_res.log_evidence_t),
                "log_evidence_t_err": float(fis_res.log_evidence_t_err),
                "log_p_sel": float(fis_res.log_p_sel),
                "log_shape_prior": float(fis_res.log_shape_prior),
                "gaussian_norm_const": float(fis_res.gaussian_norm_const),
                "log_bayes_factor_hyp_gauss": (
                    None
                    if fis_res.log_bayes_factor_hyp_gauss is None
                    else float(fis_res.log_bayes_factor_hyp_gauss)
                ),
                "log_bayes_factor_err": (
                    None
                    if fis_res.log_bayes_factor_err is None
                    else float(fis_res.log_bayes_factor_err)
                ),
                "diagnostics": fis_res.diagnostics,
            }
        }
        self._extra_metadata = extra_meta
        self.factorized_result = fis_res

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        out_file = f"{self.common['save_dir']}/chains/FIS_{self.common['TAG']}_factorized_is.pkl"
        with open(out_file, "wb") as f:
            pickle.dump(
                {
                    "samples": samples,
                    "parameter_names": param_names,
                    "logz": logz,
                    "logzerr": logzerr,
                    "log_evidence": logz,
                    "log_evidence_err": logzerr,
                    "extra_metadata": extra_meta,
                    "log_weights": fis_res.log_weights,
                    "shapes": fis_res.shapes,
                },
                f,
            )
        bf_str = (
            ""
            if fis_res.log_bayes_factor_hyp_gauss is None
            else f", ln B(hyp/gauss) = {fis_res.log_bayes_factor_hyp_gauss:+.3f}"
        )
        print(
            f"> Factorized IS finished (ln Z = {logz:.3f} +/- {logzerr:.3f}, "
            f"eff = {100.0 * fis_res.efficiency[target_kind]:.1f}%{bf_str}). "
            f"Output at: {out_file}"
        )

    def _run_dynesty(self):
        """Run nested sampling using dynesty (provides posterior + log-evidence)."""
        try:
            import dynesty
            from dynesty.utils import resample_equal
        except ImportError as exc:
            raise ImportError(
                "dynesty is required for sampler_name='dynesty'. "
                "Install it with `pip install dynesty`."
            ) from exc

        prior_list = [self.priors[key] for key in self.priors.keys()]

        def prior_transform(u):
            return np.array(
                [float(pr.rescale(ui)) for pr, ui in zip(prior_list, u)],
                dtype=float,
            )

        def loglike_scalar(theta):
            val = self.loglikelihood(np.asarray(theta, dtype=float))
            return float(np.asarray(val).reshape(-1)[0])

        nlive = int(self.kwargs.get("nlive", 500))
        dlogz = float(self.kwargs.get("dlogz", 0.1))
        bound = self.kwargs.get("bound", "multi")
        sample = self.kwargs.get("sample", "rwalk")
        walks = int(self.kwargs.get("walks", 25))
        maxcall = self.kwargs.get("maxcall", None)
        maxiter = self.kwargs.get("maxiter", None)
        seed = self.kwargs.get("seed", None)
        rstate = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        init_kw = dict(
            nlive=nlive,
            bound=bound,
            sample=sample,
            walks=walks,
            periodic=self.periodic,
            rstate=rstate,
        )
        try:
            sampler = dynesty.NestedSampler(
                loglike_scalar, prior_transform, self.ndims, **init_kw
            )
        except TypeError:
            # Older dynesty expects numpy.random.RandomState
            init_kw["rstate"] = np.random.RandomState(seed)
            sampler = dynesty.NestedSampler(
                loglike_scalar, prior_transform, self.ndims, **init_kw
            )

        print("> Running dynesty nested sampling...")
        run_kw = dict(dlogz=dlogz, print_progress=self.kwargs.get("print_progress", False))
        if maxcall is not None:
            run_kw["maxcall"] = int(maxcall)
        if maxiter is not None:
            run_kw["maxiter"] = int(maxiter)
        sampler.run_nested(**run_kw)
        res = sampler.results

        logz = float(res.logz[-1])
        logzerr = float(res.logzerr[-1])
        self._log_evidence = logz
        self._log_evidence_err = logzerr

        weights = np.exp(res.logwt - logz)
        weights /= np.sum(weights)
        try:
            samples = resample_equal(res.samples, weights, rstate=rstate)
        except TypeError:
            samples = resample_equal(res.samples, weights)

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        out_file = f"{self.common['save_dir']}/chains/DYNESTY_{self.common['TAG']}_dynesty.pkl"
        with open(out_file, "wb") as f:
            pickle.dump(
                {
                    "samples": samples,
                    "logl": res.logl,
                    "logwt": res.logwt,
                    "logz": logz,
                    "logzerr": logzerr,
                    "log_evidence": logz,
                    "log_evidence_err": logzerr,
                },
                f,
            )
        print(
            f"> dynesty sampling finished (ln Z = {logz:.3f} +/- {logzerr:.3f}). "
            f"Output at: {out_file}"
        )

    def _run_pocomc(self):
        """Run inference using the POCOMC sampler."""
        prior = self._prepare_pocomc_priors()
        n_total = self.kwargs.get("n_total", 50000)
        n_effective = self.kwargs.get("n_effective", 12000)
        n_active = self.kwargs.get("n_active", 400)
        n_steps = self.kwargs.get("n_steps", max(10, int(0.7 * self.ndims)))
        precondition = self.kwargs.get("precondition", True)

        sampler = pc.Sampler(
            likelihood=self.loglikelihood,
            prior=prior,
            n_effective=n_effective,
            n_active=n_active,
            vectorize=True,
            periodic=self.periodic,
            n_steps=n_steps,
            precondition=precondition,
        )

        print("> Running POCOMC sampling...")
        sampler.run(n_total=n_total)
        samples, logl, logp = sampler.posterior(resample=True)
        logz = logz_err = None
        if hasattr(sampler, "evidence"):
            try:
                logz, logz_err = sampler.evidence()
                logz, logz_err = float(logz), float(logz_err)
                self._log_evidence = logz
                self._log_evidence_err = logz_err
            except Exception:
                logz = logz_err = None

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        out_file = f"{self.common['save_dir']}/chains/POCO_{self.common['TAG']}_pocomc.pkl"
        with open(out_file, "wb") as f:
            pickle.dump(
                {
                    "samples": samples,
                    "logl": logl,
                    "logp": logp,
                    "logz": logz,
                    "logzerr": logz_err,
                    "log_evidence": logz,
                    "log_evidence_err": logz_err,
                },
                f,
            )

        print(f"> POCOMC sampling finished. Output at: {out_file}")


class DataInference:
    """
    A simplified inference runner for data analysis using only noise priors
    supporting Eryn, pocoMC, and blackjax-ns (NS-AW / NSS).

    Attributes
    ----------
    loglikelihood : Callable
        Log-likelihood function.
    noise_priors : dict
        Dictionary of priors for noise-related parameters.
    common_params : dict
        Dictionary of parameters common to the sampler (e.g., cmin, cmax, TAG, etc.).
    sampler_kwargs : dict
        Additional keyword arguments specific to the sampler.
    """

    def __init__(
        self,
        loglikelihood: Callable,
        noise_priors: Dict[str, bilby.prior.Prior],
        common_params: Dict,
        sampler_kwargs: Optional[Dict] = None,
        sampler_name: str = "eryn",
        periodic: Optional[list] = None,
        workers: int = 32,
    ):
        self.loglikelihood = loglikelihood
        self.noise_priors = noise_priors
        self.common = common_params
        self.kwargs = sampler_kwargs or {}
        self._log_evidence: Optional[float] = None
        self._log_evidence_err: Optional[float] = None
        if sampler_name.lower() == "pocomc":
            self.kwargs.setdefault("n_total", 20000)
            self.kwargs.setdefault("n_effective", 1024)
            self.kwargs.setdefault("n_active", 512)
        self.sampler_name = sampler_name.lower()
        self.periodic = periodic
        self.workers = int(workers) if workers is not None else 32
        self.ndims = len(self.noise_priors)
        if self.sampler_name == "eryn":
            self.eryn_priors = self._prepare_eryn_priors()
        elif self.sampler_name == "pocomc":
            if pc is None:
                raise ImportError(
                    "POCOMC is not installed. Please install it to use the POCOMC sampler."
                )
            self.poco_priors = self._prepare_pocomc_priors()

    def _prepare_eryn_priors(self):
        if ProbDistContainer is None:
            raise ImportError(
                "Eryn is not installed. Please install eryn to use the 'eryn' sampler."
            )
        priors_in = {
            i: wrapper_for_eryn(self.noise_priors[key], str(key))
            for i, key in enumerate(self.noise_priors.keys())
        }
        priors = ProbDistContainer(priors_in)
        return priors

    def _prepare_pocomc_priors(self):
        return pc.Prior(
            [wrapper_for_pocomc(self.noise_priors[key], key) for key in self.noise_priors]
        )

    def run(self):
        """Dispatch the sampler execution based on the chosen method."""
        if self.sampler_name == "eryn":
            self._run_eryn()
        elif self.sampler_name == "pocomc":
            self._run_pocomc()
        elif _is_blackjax_ns(self.sampler_name):
            self._run_blackjax_ns()
        else:
            raise ValueError(
                "Unsupported sampler. Choose 'eryn', 'pocomc', or 'blackjax-ns' ('ns-aw' / 'nss')."
            )

    def _run_eryn(self):
        """Run inference using the Eryn sampler."""
        nwalkers = self.kwargs.get("nwalkers", 2 * self.ndims)
        ntemps = self.kwargs.get("ntemps", 5)
        burn = self.kwargs.get("burn", 1000)
        nsteps = self.kwargs.get("nsteps", 2000)
        thin = self.kwargs.get("thin", 1)
        print(f"nwalkers: {nwalkers}")
        print(f"ntemps: {ntemps}")
        print(f"burn: {burn}")
        print(f"nsteps: {nsteps}")

        init_coords = self.kwargs.get("init_coords")
        if init_coords is not None:
            coords = np.asarray(init_coords).reshape((ntemps, nwalkers, self.ndims))
        else:
            tmp = self.eryn_priors.rvs(size=nwalkers * ntemps)
            coords = tmp.reshape((ntemps, nwalkers, self.ndims))

        logl = self.loglikelihood(coords.reshape(ntemps * nwalkers, self.ndims)).reshape(
            ntemps, nwalkers
        )
        state = State(coords[:, :, np.newaxis, :], log_like=logl)
        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        backend_file = self.common["save_dir"] + f"/chains/{self.common['TAG']}_eryn.h5"
        if os.path.exists(backend_file):
            os.remove(backend_file)
        backend = HDFBackend(backend_file)
        sampler = EnsembleSampler(
            nwalkers,
            self.ndims,
            self.loglikelihood,
            self.eryn_priors,
            tempering_kwargs=dict(betas=np.linspace(1.0, 0.0, ntemps), stop_adaptation=burn),
            vectorize=True,
            backend=backend,
        )

        print("> Running Eryn MCMC...")
        sampler.run_mcmc(state, nsteps, burn=burn, progress=True, thin_by=thin)
        print(f"> Eryn sampling finished. Output at: {backend.filename}")

    def get_samples(self, thin=2):
        """Load the samples from the sampler backend."""
        if self.sampler_name == "eryn":
            out_file = f"{self.common['save_dir']}/chains/{self.common['TAG']}_eryn.h5"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            backend = HDFBackend(out_file)
            samples = self.get_clean_chain(backend.get_chain(thin=thin)["model_0"], self.ndims)
            return samples
        elif self.sampler_name == "pocomc":
            out_file = f"{self.common['save_dir']}/chains/POCO_{self.common['TAG']}_pocomc.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr"))
            if logz is not None:
                self._log_evidence = float(logz)
            if logzerr is not None:
                self._log_evidence_err = float(logzerr)
            return data["samples"]
        elif self.sampler_name == "dynesty":
            out_file = f"{self.common['save_dir']}/chains/DYNESTY_{self.common['TAG']}_dynesty.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr"))
            if logz is not None:
                self._log_evidence = float(logz)
            if logzerr is not None:
                self._log_evidence_err = float(logzerr)
            return data["samples"]
        elif _is_blackjax_ns(self.sampler_name):
            out_file = f"{self.common['save_dir']}/chains/BJNS_{self.common['TAG']}_blackjax_ns.pkl"
            print(f"Loading samples from {out_file}")
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            if data.get("log_evidence") is not None:
                self._log_evidence = float(data["log_evidence"])
            if data.get("log_evidence_err") is not None:
                self._log_evidence_err = float(data["log_evidence_err"])
            return data["samples"]
        else:
            raise ValueError(
                "Unsupported sampler. Choose 'eryn', 'pocomc', 'dynesty', "
                "or 'blackjax-ns' ('ns-aw' / 'nss')."
            )

    def get_evidence(self, discard: int = 0) -> tuple[float, float]:
        """Return ``(log_evidence, log_evidence_err)`` for the configured sampler."""
        if _is_blackjax_ns(self.sampler_name):
            res = getattr(self, "_last_blackjax_result", None)
            if res is not None:
                return float(res.log_evidence), float(res.log_evidence_err)
            out_file = f"{self.common['save_dir']}/chains/BJNS_{self.common['TAG']}_blackjax_ns.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            return float(data["log_evidence"]), float(data["log_evidence_err"])
        elif self.sampler_name == "dynesty":
            out_file = f"{self.common['save_dir']}/chains/DYNESTY_{self.common['TAG']}_dynesty.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr", np.nan))
            if logz is None:
                raise RuntimeError("Saved dynesty output does not contain evidence.")
            return float(logz), float(logzerr)
        elif self.sampler_name == "pocomc":
            out_file = f"{self.common['save_dir']}/chains/POCO_{self.common['TAG']}_pocomc.pkl"
            if not os.path.exists(out_file):
                raise FileNotFoundError(f"File {out_file} does not exist.")
            with open(out_file, "rb") as f:
                data = pickle.load(f)
            logz = data.get("log_evidence", data.get("logz"))
            logzerr = data.get("log_evidence_err", data.get("logzerr", np.nan))
            if logz is None:
                raise RuntimeError("Saved pocoMC output does not contain evidence.")
            return float(logz), float(logzerr if logzerr is not None else np.nan)
        elif self.sampler_name == "eryn":
            backend_file = f"{self.common['save_dir']}/chains/{self.common['TAG']}_eryn.h5"
            return _eryn_thermodynamic_evidence(backend_file, discard=discard)
        else:
            raise ValueError(
                "Unsupported sampler. Choose 'eryn', 'pocomc', 'dynesty', "
                "or 'blackjax-ns' ('ns-aw' / 'nss')."
            )

    def _run_blackjax_ns(self):
        """Run noise-only inference using ``blackjax-ns`` (NS-AW or NSS)."""
        if not blackjax_ns_available():
            raise ImportError(
                "blackjax-ns requires 'jax' and 'blackjax' (with blackjax.ns). "
                "Install them with `pip install 'hyperwave[ns]'`."
            )
        kw = dict(self.kwargs)
        method = kw.pop("method", _default_blackjax_method(self.sampler_name))
        res = run_blackjax_ns(
            self.loglikelihood,
            self.noise_priors,
            method=method,
            periodic=self.periodic,
            **kw,
        )
        self._last_blackjax_result = res
        self._log_evidence = float(res.log_evidence)
        self._log_evidence_err = float(res.log_evidence_err)

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        out_file = os.path.join(chains_dir, f"BJNS_{self.common['TAG']}_blackjax_ns.pkl")
        with open(out_file, "wb") as f:
            pickle.dump({
                "samples": res.samples,
                "logl": res.logl,
                "logp": res.logp,
                "logw": res.logw,
                "log_evidence": res.log_evidence,
                "log_evidence_err": res.log_evidence_err,
                "ess": res.ess,
                "dead_samples": res.dead_samples,
                "dead_logl": res.dead_logl,
                "dead_logl_birth": res.dead_logl_birth,
                "dead_logw": res.dead_logw,
                "method": res.method,
                "n_iterations": res.n_iterations,
                "n_likelihood_calls": res.n_likelihood_calls,
                "wall_time": res.wall_time,
                "parameter_names": res.parameter_names,
            }, f)
        print(
            f"> blackjax-ns sampling finished. logZ = {res.log_evidence:.4f} +/- "
            f"{res.log_evidence_err:.4f}. Output at: {out_file}"
        )

    def get_clean_chain(self, coords, ndim, temp=0):
        """A silly function to get the clean parameter chains out from Eryn.
        In the future it will not be needed.
        """
        naninds = np.logical_not(np.isnan(coords[:, temp, :, :, 0].flatten()))
        print(np.sum(naninds))
        samples_in = np.zeros((coords[:, temp, :, :, 0].flatten()[naninds].shape[0], ndim))
        for d in range(ndim):
            givenparam = coords[:, temp, :, :, d].flatten()
            samples_in[:, d] = givenparam[np.logical_not(np.isnan(givenparam))]
        return samples_in

    def _run_pocomc(self):
        """Run inference using the POCOMC sampler."""
        if pc is None:
            raise ImportError(
                "POCOMC is not installed. Please install it to use the POCOMC sampler."
            )

        prior = getattr(self, "poco_priors", None)
        if prior is None:
            prior = self._prepare_pocomc_priors()

        n_total = self.kwargs.get("n_total", 20000)
        n_effective = self.kwargs.get("n_effective", 1024)
        n_active = self.kwargs.get("n_active", 512)

        created_pool = None
        sampler = None
        try:
            pool = self.kwargs.get("pool", None)
            if pool is None and (self.workers or 0) > 1:
                created_pool = mp.Pool(processes=self.workers)
                pool = created_pool

            sampler = pc.Sampler(
                likelihood=self.loglikelihood,
                prior=prior,
                n_effective=n_effective,
                n_active=n_active,
                vectorize=True,
                periodic=self.periodic,
                n_steps=max(10, int(0.7 * self.ndims)),
                pool=pool,
            )
        except TypeError:
            try:
                sampler = pc.Sampler(
                    likelihood=self.loglikelihood,
                    prior=prior,
                    n_effective=n_effective,
                    n_active=n_active,
                    vectorize=True,
                    periodic=self.periodic,
                    n_steps=max(10, int(0.7 * self.ndims)),
                    workers=self.workers,
                )
            except TypeError:
                if hasattr(self.loglikelihood, "__self__") and hasattr(
                    self.loglikelihood.__self__, "num_jobs"
                ):
                    try:
                        self.loglikelihood.__self__.num_jobs = self.workers
                    except Exception:
                        pass
                sampler = pc.Sampler(
                    likelihood=self.loglikelihood,
                    prior=prior,
                    n_effective=n_effective,
                    n_active=n_active,
                    vectorize=True,
                    periodic=self.periodic,
                    n_steps=max(10, int(0.7 * self.ndims)),
                )

        print("> Running POCOMC sampling...")
        try:
            sampler.run(n_total=n_total)
            samples, logl, logp = sampler.posterior(resample=True)
        finally:
            if created_pool is not None:
                try:
                    created_pool.close()
                    created_pool.join()
                except Exception:
                    pass

        logz = logz_err = None
        if sampler is not None and hasattr(sampler, "evidence"):
            try:
                logz, logz_err = sampler.evidence()
                logz, logz_err = float(logz), float(logz_err)
                self._log_evidence = logz
                self._log_evidence_err = logz_err
            except Exception:
                logz = logz_err = None

        chains_dir = os.path.join(self.common["save_dir"], "chains")
        os.makedirs(chains_dir, exist_ok=True)
        out_file = f"{self.common['save_dir']}/chains/POCO_{self.common['TAG']}_pocomc.pkl"
        with open(out_file, "wb") as f:
            pickle.dump(
                {
                    "samples": samples,
                    "logl": logl,
                    "logp": logp,
                    "logz": logz,
                    "logzerr": logz_err,
                    "log_evidence": logz,
                    "log_evidence_err": logz_err,
                },
                f,
            )

        print(f"> POCOMC sampling finished. Output at: {out_file}")