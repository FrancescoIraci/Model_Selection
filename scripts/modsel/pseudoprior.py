"""
Build the pseudo-prior .npz for scripts/modsel/sampling.py from a parameter-estimation run
of scripts/spna/sampling.py (normally on the largest model).

Steps:
    1. read the T=1 chains of the run (unit cube of the run's priors)
    2. map them to physical values with the run's prior_dict.json
    3. map them to the unit cube of the model-selection priors (by default the
       priors of the run's own noise model, i.e. the identity when the JSONs match)
    4. fit a Gaussian in probit space, z = ndtri(u), and save it
    5. optionally add parameters that the run does not have (--add), e.g. those of a
       larger model, as independent blocks: a Gaussian in physical units truncated to the
       prior (PAR=MEAN,SIGMA), or the prior itself (PAR alone: N(0,1) in probit space is
       uniform in the unit cube)

Usage:
    python scripts/modsel/pseudoprior.py SPNA_OUTDIR OUT.npz [--target-json MODEL.json]
        [--burn 0.25] [--eps-mix 0.15] [--cov-scale 1.0] [--add PAR[=MEAN,SIGMA] ...]

Example (pre-run on RN+DM, model selection RN+DM vs RN+DM+SW):
    python scripts/modsel/pseudoprior.py runs/J1909/pe_epta_wn_rn_dm pseudo_sw.npz \
        --target-json noise_models/epta_wn_rn_dm_sw.json \
        --add sw_n_earth=2,2 --add swgp_log10_A --add swgp_gamma
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import truncnorm

# Shared helpers (model_builder) live in <repo>/utils
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'utils'))
import model_builder as mb
from chains import cold_mask, load_run


def load_cold_chains(outdir, burn):
    """T=1 samples of a jexplore run, shape (nsamples_total, ndim), in the run's unit cube."""
    samples, temps, nfiles = load_run(outdir)
    p = samples['p']
    cold = cold_mask(p.shape[0], temps)
    nburn = int(burn * p.shape[-1])
    p = p[cold][:, :, nburn:]                           # (nwalker, ndim, nkept)
    print(f'{nfiles} epochs, {cold.sum()} T=1 chains, {p.shape[-1]} samples kept per chain')
    return p.transpose(0, 2, 1).reshape(-1, p.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('spna_outdir', help='output directory of scripts/spna/sampling.py')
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
    parser.add_argument('--add', action='append', default=[], metavar='PAR[=MEAN,SIGMA]',
                        help='parameter missing from the run (name with or without the pulsar '
                             'prefix): Gaussian in physical units truncated to its prior, or the '
                             'prior itself without =MEAN,SIGMA. Repeatable')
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

    # 5. Parameters not in the run, as independent blocks.
    psr = names[0].split('_')[0]
    tcfg_priors = mb.load_noise_model(target_json).get('priors')
    added = []
    for item in args.add:
        par, _, spec = item.partition('=')
        name = par if par.startswith(psr + '_') else f'{psr}_{par}'
        if name in names:
            raise ValueError(f'--add {name}: already in the run')
        pr = mb.generate_priors([name], tcfg_priors)[name]
        if spec:
            mean, sigma = (float(v) for v in spec.split(','))
            a, b = (pr['min'] - mean) / sigma, (pr['max'] - mean) / sigma
            xs = truncnorm.rvs(a, b, loc=mean, scale=sigma, size=200000, random_state=1)
            zs = ndtri(np.clip((xs - pr['min']) / (pr['max'] - pr['min']), 1e-12, 1 - 1e-12))
            m_i, v_i = zs.mean(), zs.var()
            desc = f'N({mean:g}, {sigma:g}) truncated to the prior'
        else:
            m_i, v_i = 0.0, 1.0                          # uniform in the unit cube = the prior
            desc = 'the prior'
        names.append(name)
        mu = np.append(mu, m_i)
        cov = np.pad(cov, ((0, 1), (0, 1)))
        cov[-1, -1] = v_i
        added.append((name, desc, pr))

    np.savez(args.out, names=np.array(names), mu=mu, cov=cov, eps_mix=args.eps_mix,
             source=os.path.abspath(args.spna_outdir), target_json=os.path.abspath(target_json),
             nsamples=u.shape[0])

    print(f'\n{u.shape[0]} samples -> {args.out}')
    print(f'{"parameter":45s} {"median":>9s} {"16%":>9s} {"84%":>9s}   prior')
    for i, n in enumerate(names[:x.shape[1]]):
        q16, q50, q84 = np.percentile(x[:, i], [16, 50, 84])
        print(f'{n:45s} {q50:9.3f} {q16:9.3f} {q84:9.3f}   [{lo_ms[i]:g}, {hi_ms[i]:g}]')
    for name, desc, pr in added:
        print(f'{name:45s} added: {desc}   [{pr["min"]:g}, {pr["max"]:g}]')


if __name__ == '__main__':
    main()
