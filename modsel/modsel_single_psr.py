"""
Product-space (Carlin & Chib) model selection for single-pulsar noise models,
sampled with jexplore. Adapted from the CRN vs CRN+CGW model-selection script.

All models share white noise (sampled or fixed) and the marginalised timing model.
Each model is defined by the list of extra noise components it contains, e.g.
    MODELS = [['rn'], ['rn', 'dm']]           # M0: RN, M1: RN + DM

Structure:
    1. likelihood of each model                (build_likelihood)
    2. full parameter vector and on/off indices (all_params, on_idx, off_idx)
    3. uniform priors and unit-cube transform  (priordict, unit_to_phys)
    4. unit-cube log-likelihoods for jexplore  (make_loglik)
    5. pseudo-priors from the pre-run .npz      (ProbitGaussPseudo)
    6. sampler set-up and run

Expected pseudo-prior file (.npz, one per pulsar), from a parameter-estimation run
of the largest model:
    names   : parameter names of the fit
    mu, cov : mean and covariance of the Gaussian in probit space, z = ndtri(u),
              u being the unit-cube value of each parameter
    eps_mix : weight of the uniform plateau

Usage:
    python modsel_single_psr.py PSR.feather PSEUDO.npz OUTDIR [--fix-wn]
"""

import argparse
import json
import os
import re

import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri
from jax.scipy.stats import multivariate_normal, norm

import discovery as ds
from discovery.pulsar import Pulsar

from jexplore.backends import DefaultBackend
from jexplore.sampler import JaxSampler, Steps
from jexplore.sampling import Box, EpochMS, SamplingMS
from jexplore.steps.modsel import DrawModel, IMDEStep, IMStretch, TSwapMS
from jexplore.tools.distributions import Uniform

jax.config.update('jax_enable_x64', True)
# To force CPU or GPU, set JAX_PLATFORMS=cpu or JAX_PLATFORMS=cuda in the environment.


# ============================================================================
# Configuration
# ============================================================================

MODELS = [['rn'], ['rn', 'dm']]        # M0, M1, ...

N_RN = 30                              # Fourier components, achromatic red noise
N_DM = 100                             # Fourier components, DM noise
TNEQUAD = True                         # EQUAD convention (False -> t2equad)
FREF_DM = 1400.0                       # reference frequency of the DM basis [MHz]

# Uniform priors on physical parameters, matched by regex on the full name.
PRIORDICT = {
    r'.*_efac':              (0.01, 10.0),
    r'.*_log10_tnequad':     (-9.0, -5.0),
    r'.*_log10_t2equad':     (-9.0, -5.0),
    r'.*_rednoise_log10_A':  (-20.0, -11.0),
    r'.*_rednoise_gamma':    (0.0, 7.0),
    r'.*_dmgp_log10_A':      (-20.0, -11.0),
    r'.*_dmgp_gamma':        (0.0, 7.0),
}

NWALKER = 200                          # walkers per temperature
TEMPS = jnp.geomspace(1, 30, 10)       # temperature ladder (T=1 is the one analysed)
NITERS = 200                           # iterations per epoch
NEPOCH = 30                            # number of epochs (one output file each)
SEED = 13


# ============================================================================
# 1. Likelihood of each model
# ============================================================================

def build_likelihood(psr, components, sample_wn=True, T=None):
    """White noise and timing model always included; extra noise from `components`."""
    noisedict = {} if sample_wn else psr.noisedict
    T = ds.getspan([psr]) if T is None else T

    model = [
        psr.residuals,
        ds.makenoise_measurement(psr, noisedict, tnequad=TNEQUAD),   # EFAC + EQUAD per backend
        ds.makegp_timing(psr, svd=True),                             # marginalised timing model
    ]
    if 'rn' in components:
        model.append(ds.makegp_fourier(psr, ds.powerlaw, N_RN, T=T, name='rednoise'))
    if 'dm' in components:
        # DM basis: 'fourierbasis_dm' in recent discovery, 'dmfourierbasis' in <= 0.5.x
        dm_basis_fn = getattr(ds, 'fourierbasis_dm', None) or ds.dmfourierbasis
        dm_basis = lambda p, c, T=None: dm_basis_fn(p, c, T=T, fref=FREF_DM)
        model.append(ds.makegp_fourier(psr, ds.powerlaw, N_DM, T=T,
                                       fourierbasis=dm_basis, name='dmgp'))

    unknown = set(components) - {'rn', 'dm'}
    if unknown:
        raise ValueError(f'unknown noise components: {unknown}')
    return ds.PulsarLikelihood(model)


# ============================================================================
# 3. Priors and unit-cube transform
# ============================================================================

def get_bounds(names, priordict):
    """Lower/upper bounds of the uniform prior of each parameter, in the order of `names`."""
    lo, hi = [], []
    for n in names:
        hits = [b for pat, b in priordict.items() if re.fullmatch(pat, n)]
        if len(hits) != 1:
            raise ValueError(f'{n}: {len(hits)} matching prior patterns, need exactly 1')
        lo.append(hits[0][0])
        hi.append(hits[0][1])
    return jnp.array(lo), jnp.array(hi)


# ============================================================================
# 5. Pseudo-prior
# ============================================================================

class ProbitGaussPseudo:
    """Pseudo-prior on the unit cube: eps * uniform + (1 - eps) * Gaussian in probit space."""

    def __init__(self, mu, cov, eps_mix=0.15):
        self.mu, self.cov = jnp.asarray(mu), jnp.asarray(cov)
        self.chol = jnp.linalg.cholesky(self.cov)
        self.dim = self.mu.size
        self.eps = float(eps_mix)

    def leval(self, u):
        """Log density on the unit cube at u, shape (..., dim). Enters the model weights."""
        z = ndtri(jnp.clip(u, 1e-12, 1 - 1e-12))                 # unit cube -> probit space
        log_gauss = (multivariate_normal.logpdf(z, self.mu, self.cov)
                     - jnp.sum(norm.logpdf(z), axis=-1))          # Jacobian back to the cube
        return jnp.logaddexp(jnp.log(self.eps), jnp.log1p(-self.eps) + log_gauss)

    def sample(self, key, shape):
        """Draw switched-off parameters. Same interface as jexplore's Uniform.sample:
        returns (key, samples) with samples of shape shape + (dim,)."""
        n = int(np.prod(shape)) if len(shape) else 1
        key, k1, k2, k3 = jax.random.split(key, 4)
        u_flat = jax.random.uniform(k1, (n, self.dim))                       # plateau
        z = self.mu + jax.random.normal(k2, (n, self.dim)) @ self.chol.T     # Gaussian
        use_gauss = jax.random.uniform(k3, (n, 1)) > self.eps
        u = jnp.where(use_gauss, ndtr(z), u_flat)
        return key, u.reshape(tuple(shape) + (self.dim,))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feather', help='pulsar feather file')
    parser.add_argument('pseudo', help='pseudo-prior .npz from the parameter-estimation pre-run')
    parser.add_argument('outdir', help='output directory')
    parser.add_argument('--fix-wn', action='store_true',
                        help='fix white noise to the values in the feather noisedict')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    psr = Pulsar.read_feather(args.feather)
    print('pulsar:', psr.name)

    # ------------------------------------------------------------------------
    # 1. Likelihoods
    # ------------------------------------------------------------------------
    likes = [build_likelihood(psr, comp, sample_wn=not args.fix_wn) for comp in MODELS]

    # ------------------------------------------------------------------------
    # 2. Full parameter vector and on/off indices
    # ------------------------------------------------------------------------
    # Union of all parameter names, in order of first appearance across models.
    all_params = []
    for L in likes:
        for name in L.logL.params:
            if name not in all_params:
                all_params.append(name)
    dim = len(all_params)

    # on_idx[k]: positions in the full vector of the parameters active in model k,
    # listed in the same order as the model's own parameter list.
    model_params = [list(L.logL.params) for L in likes]
    on_idx = [jnp.array([all_params.index(n) for n in pars]) for pars in model_params]

    # off_idx[k]: positions of the parameters switched off in model k (drawn from the
    # pseudo-prior). Increasing index order, as jexplore builds them internally.
    off_idx = [jnp.array([i for i in range(dim) if i not in set(m.tolist())], dtype=int)
               for m in on_idx]

    for k, (pars, on, off) in enumerate(zip(model_params, on_idx, off_idx)):
        assert [all_params[i] for i in on] == pars
        print(f'M{k} {MODELS[k]}: {len(on)} on | off: {[all_params[i] for i in off]}')

    # ------------------------------------------------------------------------
    # 3. Priors (one table for the full vector, shared by all models)
    # ------------------------------------------------------------------------
    lo_all, hi_all = get_bounds(all_params, PRIORDICT)

    def unit_to_phys(u, idx):
        """Map unit-cube values of the parameters at positions `idx` to physical values."""
        return lo_all[idx] + u * (hi_all[idx] - lo_all[idx])

    # ------------------------------------------------------------------------
    # 4. Unit-cube log-likelihoods
    # ------------------------------------------------------------------------
    def make_loglik(L, names, idx):
        """Build the unit-cube log-likelihood of one model (factory avoids late binding)."""
        logL = jax.jit(L.logL)

        @jax.jit
        def loglik(u):
            x = unit_to_phys(u, idx)                          # unit cube -> physical values
            v = logL(dict(zip(names, x)))                     # discovery wants {name: value}
            return jnp.where(jnp.isfinite(v), v, -1e30)       # guard against NaN/inf
        return loglik

    logliks = [make_loglik(L, pars, on) for L, pars, on in zip(likes, model_params, on_idx)]

    # True priors in the unit cube: uniform on [0,1]^n, i.e. log prior = 0.
    logpriors = [Uniform(dim=len(on), minval=0.0, maxval=1.0).leval for on in on_idx]

    # ------------------------------------------------------------------------
    # 5. Pseudo-priors: marginal of the pre-run Gaussian on each model's off parameters
    # ------------------------------------------------------------------------
    pp = np.load(args.pseudo)
    pp_pos = {str(n): i for i, n in enumerate(pp['names'])}

    pseudopriors = []
    for k, off in enumerate(off_idx):
        off_names = [all_params[i] for i in off]
        if not off_names:                                   # nothing switched off in this model
            pseudopriors.append(Uniform(dim=0, minval=0.0, maxval=1.0))
            continue
        missing = [n for n in off_names if n not in pp_pos]
        if missing:
            raise ValueError(f'M{k}: no pseudo-prior fit for {missing}')
        sel = np.array([pp_pos[n] for n in off_names])     # same order as off_idx[k]
        pseudopriors.append(ProbitGaussPseudo(pp['mu'][sel],
                                              pp['cov'][np.ix_(sel, sel)],
                                              eps_mix=float(pp['eps_mix'])))

    # ------------------------------------------------------------------------
    # 6. Sampler
    # ------------------------------------------------------------------------
    ntemps = len(TEMPS)
    nchain = NWALKER * ntemps

    sampling = SamplingMS(
        space    = Box(dim=dim, size=1.0),   # full vector lives in [0,1]^dim
        nwalker  = NWALKER,
        temps    = TEMPS,
        masks    = on_idx,                    # active parameters of each model
        loglik   = logliks,
        logprior = logpriors,
        pseudo   = pseudopriors,
    )

    steps = Steps([
        {TSwapMS(permute=True).builder: 1.0},                        # swaps between temperatures
        {DrawModel(reorder=False, draw_pseudo=True).builder: 1.0},   # pseudo draw + model choice
        {IMStretch(permute=True).builder: 0.3,                       # moves inside the current
         IMDEStep(permute=True).builder:  0.7},                      # model (30% / 70%)
    ])

    backend = DefaultBackend(burn=0, outdir=args.outdir, epochs_per_file=1)

    # Starting points: full pre-run Gaussian if it covers every parameter,
    # otherwise uniform in the cube (= draws from the true priors).
    key = jax.random.key(SEED)
    key, k_p, k_k = jax.random.split(key, 3)
    if all(n in pp_pos for n in all_params):
        sel_all = np.array([pp_pos[n] for n in all_params])
        init = ProbitGaussPseudo(pp['mu'][sel_all], pp['cov'][np.ix_(sel_all, sel_all)],
                                 eps_mix=0.0)
        _, p0 = init.sample(k_p, (nchain,))
        print('starting points: pre-run Gaussian')
    else:
        p0 = jax.random.uniform(k_p, (nchain, dim))
        print('starting points: uniform in the unit cube')
    p0 = jnp.clip(p0, 1e-6, 1 - 1e-6)                    # stay strictly inside the cube

    # Random starting model for each walker.
    k0 = jax.random.randint(k_k, (nchain, 1), 0, len(MODELS))

    # Save what the post-processing needs, before the (long) run starts.
    run_info = {
        'pulsar': psr.name,
        'models': MODELS,
        'all_params': all_params,
        'on_idx': [np.asarray(m).tolist() for m in on_idx],
        'off_idx': [np.asarray(m).tolist() for m in off_idx],
        'prior_lo': np.asarray(lo_all).tolist(),
        'prior_hi': np.asarray(hi_all).tolist(),
        'fix_wn': args.fix_wn,
        'nwalker': NWALKER,
        'temps': np.asarray(TEMPS).tolist(),
    }
    with open(os.path.join(args.outdir, 'run_info.json'), 'w') as f:
        json.dump(run_info, f, indent=2)

    sampler = JaxSampler(sampling, steps, backend)
    sampler.run(EpochMS({'p': p0, 'k': k0}), niters=NITERS, nepoch=NEPOCH, seed=SEED)


if __name__ == '__main__':
    main()
