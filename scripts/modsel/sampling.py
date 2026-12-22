"""
Product-space (Carlin & Chib) model selection for single-pulsar noise models,
sampled with jexplore. Adapted from the CRN vs CRN+CGW model-selection script.

Each model is a JSON noise-model file in the model_builder format (see noise_models/),
the same files used for parameter estimation with scripts/spna/sampling.py. Likelihoods
and priors are built by utils/model_builder.py, so names and priors match the
parameter-estimation runs by construction.

Structure:
    1. likelihood and priors of each model      (model_builder)
    2. full parameter vector and on/off indices  (all_params, on_idx, off_idx)
    3. unit-cube transform, one prior per parameter shared by all models
    4. unit-cube log-likelihoods for jexplore   (make_loglik)
    5. pseudo-priors from the pre-run .npz       (ProbitGaussPseudo)
    6. sampler set-up and run

Expected pseudo-prior file (.npz, one per pulsar), from a parameter-estimation run
of the largest model:
    names   : parameter names of the fit
    mu, cov : mean and covariance of the Gaussian in probit space, z = ndtri(u),
              u being the unit-cube value of each parameter
    eps_mix : weight of the uniform plateau

Usage:
    python scripts/modsel/sampling.py PSR.feather PSEUDO.npz OUTDIR \\
        --models noise_models/wn_rn.json noise_models/wn_rn_dm.json \\
        [--nwalker 64] [--ntemps 5] [--temp_max 10] [--niters 200] [--nepoch 20]
"""

import argparse
import json
import os
import sys

import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr, ndtri
from jax.scipy.stats import multivariate_normal, norm

# Shared helpers (model_builder) live in <repo>/utils
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'utils'))
import model_builder as mb
from batched import batched_vmap
from model_builder import ds   # discovery_new if on PYTHONPATH, stock discovery otherwise

from jexplore.backends import DefaultBackend
from jexplore.sampler import JaxSampler, Steps
from jexplore.sampling import Box, EpochMS, SamplingMS
from jexplore.steps.modsel import DrawModel, IMDEStep, IMStretch, TSwapMS
from jexplore.tools.distributions import Uniform

jax.config.update('jax_enable_x64', True)
# To force CPU or GPU, set JAX_PLATFORMS=cpu or JAX_PLATFORMS=cuda in the environment.


# ============================================================================
# 1. Likelihood and priors of each model
# ============================================================================

def build_model(psr, json_path):
    """Likelihood, sampled parameters, priors and fixed constants of one model."""
    cfg = mb.load_noise_model(json_path)
    L = mb.build_singlepulsar_likelihood(psr, cfg)
    params = list(L.logL.params)
    priors = mb.generate_priors(params, cfg.get('priors'))

    vector = [n for n in params if mb._vector_size(n)]
    if vector:
        raise NotImplementedError(f'{json_path}: vector parameters not supported here: {vector}')

    sampled = [n for n in params if priors[n]['dist'] != 'constant']
    constants = {n: jnp.float64(priors[n]['value'])
                 for n in params if priors[n]['dist'] == 'constant'}
    return dict(cfg=cfg, L=L, sampled=sampled, priors=priors, constants=constants)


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
    parser.add_argument('--models', nargs='+', required=True,
                        help='noise-model JSON files, in order M0 M1 ...')
    parser.add_argument('--nwalker', type=int, default=64,
                        help='walkers per temperature (default 64; at least 2x the number of '
                             'parameters, better 4-8x)')
    parser.add_argument('--ntemps', type=int, default=5, help='number of temperatures (default 5)')
    parser.add_argument('--temp_max', type=float, default=10.0,
                        help='highest temperature, geometric ladder from 1 (default 10)')
    parser.add_argument('--niters', type=int, default=200, help='iterations per epoch (default 200)')
    parser.add_argument('--nepoch', type=int, default=20,
                        help='number of epochs, one output file each (default 20)')
    parser.add_argument('--seed', type=int, default=13, help='sampler seed (default 13)')
    parser.add_argument('--eval_batch', default='auto',
                        help='chains per likelihood evaluation chunk (GPU memory guard): '
                             'auto (default), off, or a number')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    existing = [f for f in os.listdir(args.outdir) if f.startswith('epochs_')]
    if existing:
        raise FileExistsError(f'{args.outdir} already contains {len(existing)} epoch files '
                              f'from a previous run: use a new output directory')

    psr = ds.pulsar.Pulsar.read_feather(args.feather)
    print('pulsar:', psr.name)

    # ------------------------------------------------------------------------
    # 1. Models
    # ------------------------------------------------------------------------
    models = [build_model(psr, path) for path in args.models]

    # ------------------------------------------------------------------------
    # 2. Full parameter vector and on/off indices
    # ------------------------------------------------------------------------
    # Union of all sampled parameter names, in order of first appearance across models.
    all_params = []
    for m in models:
        for name in m['sampled']:
            if name not in all_params:
                all_params.append(name)
    dim = len(all_params)

    # A parameter shared by several models must have the same prior (or the same
    # fixed value) in all of them, otherwise pi(theta) does not cancel in the weights.
    prior_of = {}
    for path, m in zip(args.models, models):
        for name, spec in m['priors'].items():
            if name in prior_of and prior_of[name][0] != spec:
                raise ValueError(f'{name}: prior {spec} in {path} differs from '
                                 f'{prior_of[name][0]} in {prior_of[name][1]}')
            prior_of.setdefault(name, (spec, path))

    # on_idx[k]: positions in the full vector of the parameters active in model k,
    # listed in the same order as the model's own sampled-parameter list.
    on_idx = [jnp.array([all_params.index(n) for n in m['sampled']]) for m in models]

    # off_idx[k]: positions of the parameters switched off in model k (drawn from the
    # pseudo-prior). Increasing index order, as jexplore builds them internally.
    off_idx = [jnp.array([i for i in range(dim) if i not in set(on.tolist())], dtype=int)
               for on in on_idx]

    for k, (path, m, on, off) in enumerate(zip(args.models, models, on_idx, off_idx)):
        assert [all_params[i] for i in on] == m['sampled']
        print(f'M{k} {os.path.basename(path)}: {len(on)} on | '
              f'off: {[all_params[i] for i in off]} | fixed: {list(m["constants"])}')

    # ------------------------------------------------------------------------
    # 3. Uniform priors of the full vector (shared by all models)
    # ------------------------------------------------------------------------
    lo_all = jnp.array([prior_of[n][0]['min'] for n in all_params])
    hi_all = jnp.array([prior_of[n][0]['max'] for n in all_params])

    def unit_to_phys(u, idx):
        """Map unit-cube values of the parameters at positions `idx` to physical values."""
        return lo_all[idx] + u * (hi_all[idx] - lo_all[idx])

    # ------------------------------------------------------------------------
    # 4. Unit-cube log-likelihoods
    # ------------------------------------------------------------------------
    def make_loglik(L, names, idx, constants):
        """Build the unit-cube log-likelihood of one model (factory avoids late binding)."""
        logL = jax.jit(L.logL)

        @jax.jit
        def loglik(u):
            x = unit_to_phys(u, idx)                          # unit cube -> physical values
            params = dict(zip(names, x))                      # discovery wants {name: value}
            params.update(constants)                          # parameters fixed in the JSON
            v = logL(params)
            return jnp.where(jnp.isfinite(v), v, -1e30)       # guard against NaN/inf
        return loglik

    # chunked evaluation over chains (GPU memory guard): the smallest safe chunk
    # among the models, from the pulsar and each model's basis size
    nchain_total = args.nwalker * args.ntemps
    if args.eval_batch == 'auto':
        sizes = [mb.suggest_eval_batch(psr, m['cfg'], nchain_total) for m in models]
        sizes = [b for b in sizes if b]
        eval_batch = min(sizes) if sizes else None
    elif str(args.eval_batch).lower() in ('off', '0'):
        eval_batch = None
    else:
        eval_batch = int(args.eval_batch)
    print(f"eval batch: {eval_batch if eval_batch else 'off (full vmap)'} [{nchain_total} chains]")

    logliks = [batched_vmap(make_loglik(m['L'], m['sampled'], on, m['constants']), eval_batch)
               for m, on in zip(models, on_idx)]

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
    temps = jnp.geomspace(1, args.temp_max, args.ntemps)   # T=1 is the one analysed
    nchain = args.nwalker * args.ntemps
    if args.nwalker < 2 * dim:
        raise ValueError(f'--nwalker {args.nwalker} is below 2 x {dim} parameters')
    print(f'sampler: {args.nwalker} walkers x {args.ntemps} temperatures (max {args.temp_max}), '
          f'{args.nepoch} epochs x {args.niters} iterations')

    sampling = SamplingMS(
        space    = Box(dim=dim, size=1.0),   # full vector lives in [0,1]^dim
        nwalker  = args.nwalker,
        temps    = temps,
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
    key = jax.random.key(args.seed)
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
    k0 = jax.random.randint(k_k, (nchain, 1), 0, len(models))

    # Save what the post-processing needs, before the (long) run starts.
    run_info = {
        'pulsar': psr.name,
        'models': [os.path.basename(p) for p in args.models],
        'model_configs': [m['cfg'] for m in models],
        'all_params': all_params,
        'on_idx': [np.asarray(m).tolist() for m in on_idx],
        'off_idx': [np.asarray(m).tolist() for m in off_idx],
        'prior_lo': np.asarray(lo_all).tolist(),
        'prior_hi': np.asarray(hi_all).tolist(),
        'pseudo_file': os.path.abspath(args.pseudo),
        'nwalker': args.nwalker,
        'temps': np.asarray(temps).tolist(),
        'niters': args.niters,
        'nepoch': args.nepoch,
        'seed': args.seed,
    }
    with open(os.path.join(args.outdir, 'run_info.json'), 'w') as f:
        json.dump(run_info, f, indent=2)

    sampler = JaxSampler(sampling, steps, backend)
    sampler.run(EpochMS({'p': p0, 'k': k0}), niters=args.niters, nepoch=args.nepoch, seed=args.seed)


if __name__ == '__main__':
    main()
