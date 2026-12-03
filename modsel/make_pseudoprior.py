"""
Build the pseudo-prior .npz for modsel_single_psr.py from a parameter-estimation run
of spna/spna_sampling.py (normally on the largest model).

Steps:
    1. read the T=1 chains of the run (unit cube of the run's priors)
    2. map them to physical values with the run's prior_dict.json
    3. map them to the unit cube of the model-selection priors (by default the
       priors of the run's own noise model, i.e. the identity when the JSONs match)
    4. fit a Gaussian in probit space, z = ndtri(u), and save it

Usage:
    python modsel/make_pseudoprior.py SPNA_OUTDIR OUT.npz [--target-json MODEL.json]
        [--burn 0.25] [--eps-mix 0.15] [--cov-scale 1.0]
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.special import ndtri

# Shared helpers (model_builder) live in <repo>/utils
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
import model_builder as mb

from jexplore.backends import DefaultBackend


def load_cold_chains(outdir, burn):
    """T=1 samples of a jexplore run, shape (nsamples_total, ndim), in the run's unit cube."""
    files = sorted(glob.glob(os.path.join(outdir, 'epochs_*.h5')),
                   key=lambda f: int(re.search(r'epochs_(\d+)\.h5', f).group(1)))
    if not files:
        raise FileNotFoundError(f'no epochs_*.h5 files in {outdir}')
    ps = []
    for f in files:
        ep = DefaultBackend.read_epoch(f, iepoch=-1)    # one epoch per file
        ps.append(np.asarray(ep['samples']['p']))       # (nchain, ndim, nsamples)
    p = np.concatenate(ps, axis=-1)
    temps = np.asarray(ep['sampling']['temps'])

    # Chain i runs at temps[i % ntemps]: the T=1 chains are 0, ntemps, 2*ntemps, ...
    cold = np.arange(p.shape[0]) % len(temps) == 0
    nburn = int(burn * p.shape[-1])
    p = p[cold][:, :, nburn:]                           # (nwalker, ndim, nkept)
    print(f'{len(files)} epochs, {cold.sum()} T=1 chains, {p.shape[-1]} samples kept per chain')
    return p.transpose(0, 2, 1).reshape(-1, p.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('spna_outdir', help='output directory of spna_sampling.py')
    parser.add_argument('out', help='output .npz')
    parser.add_argument('--target-json', default=None,
                        help='noise-model JSON whose priors define the model-selection unit cube '
                             '(default: the noise_model.json saved in SPNA_OUTDIR)')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples discarded as burn-in (default 0.25)')
    parser.add_argument('--eps-mix', type=float, default=0.15,
                        help='weight of the uniform plateau (default 0.15)')
    parser.add_argument('--cov-scale', type=float, default=1.0,
                        help='multiply the fitted covariance by this factor (default 1, no widening)')
    args = parser.parse_args()

    # Priors of the parameter-estimation run. Keys follow the likelihood parameter order,
    # and the sampled ones (non-constant) are the columns of the chains, in that order.
    with open(os.path.join(args.spna_outdir, 'prior_dict.json')) as f:
        run_priors = json.load(f)
    names = [n for n, spec in run_priors.items() if spec['dist'] != 'constant']
    vector = [n for n in names if mb._vector_size(n)]
    if vector:
        raise NotImplementedError(f'vector parameters not supported: {vector}')

    # Priors of the model selection.
    target_json = args.target_json or os.path.join(args.spna_outdir, 'noise_model.json')
    target_priors = mb.generate_priors(names, mb.load_noise_model(target_json).get('priors'))

    # 1. T=1 samples in the run's unit cube.
    u_run = load_cold_chains(args.spna_outdir, args.burn)
    if u_run.shape[1] != len(names):
        raise ValueError(f'chains have {u_run.shape[1]} columns, prior_dict.json lists '
                         f'{len(names)} sampled parameters')

    # 2-3. Run unit cube -> physical -> model-selection unit cube.
    lo_run = np.array([run_priors[n]['min'] for n in names])
    hi_run = np.array([run_priors[n]['max'] for n in names])
    lo_ms = np.array([target_priors[n]['min'] for n in names])
    hi_ms = np.array([target_priors[n]['max'] for n in names])
    x = lo_run + u_run * (hi_run - lo_run)
    u = (x - lo_ms) / (hi_ms - lo_ms)

    outside = np.any((u <= 0) | (u >= 1), axis=1)
    if outside.any():
        print(f'WARNING: {outside.mean():.1%} of the samples fall outside the model-selection '
              f'priors and are dropped')
        u, x = u[~outside], x[~outside]

    # 4. Gaussian fit in probit space.
    z = ndtri(np.clip(u, 1e-12, 1 - 1e-12))
    mu = z.mean(axis=0)
    cov = np.cov(z, rowvar=False) * args.cov_scale
    cov += 1e-10 * np.eye(len(names))                   # numerical safety for the Cholesky

    np.savez(args.out, names=np.array(names), mu=mu, cov=cov, eps_mix=args.eps_mix,
             source=os.path.abspath(args.spna_outdir), target_json=os.path.abspath(target_json),
             nsamples=u.shape[0])

    print(f'\n{u.shape[0]} samples -> {args.out}')
    print(f'{"parameter":45s} {"median":>9s} {"16%":>9s} {"84%":>9s}   prior')
    for i, n in enumerate(names):
        q16, q50, q84 = np.percentile(x[:, i], [16, 50, 84])
        print(f'{n:45s} {q50:9.3f} {q16:9.3f} {q84:9.3f}   [{lo_ms[i]:g}, {hi_ms[i]:g}]')


if __name__ == '__main__':
    main()
