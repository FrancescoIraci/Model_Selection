"""
Convergence plot of a spna_sampling.py run (T=1 chains): for every parameter, the
median and 16-84% band over walkers at each sample, burn-in included (grey).

    SPNA_OUTDIR/plots/traces.png   (log-likelihood on top)

Usage:
    python spna/spna_plots.py SPNA_OUTDIR [--burn 0.25] [--truths FILE.json] [--format png|pdf]
"""

import argparse
import json
import os
import sys

import numpy as np

# Shared helpers live in <repo>/utils
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
from trace_plots import load_jexplore_run, plot_traces


def load_truths(path):
    """Flat {parameter name: value} from a JSON file, nested dicts included."""
    if path is None:
        return {}
    with open(path) as f:
        data = json.load(f)
    flat = {}

    def walk(d):
        for key, val in d.items():
            if isinstance(val, dict):
                walk(val)
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                flat[key] = float(val)
    walk(data)
    return flat


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir', help='output directory of spna_sampling.py')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples treated as burn-in (default 0.25)')
    parser.add_argument('--truths', default=None,
                        help='JSON with injected values by full parameter name '
                             '(e.g. the _injection.json of make_fake_psr.py)')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'],
                        help='image format (default png)')
    args = parser.parse_args()

    # Sampled parameters: non-constant entries of prior_dict.json, in chain-column order.
    with open(os.path.join(args.outdir, 'prior_dict.json')) as f:
        priors = json.load(f)
    names = [n for n, s in priors.items() if s['dist'] != 'constant']
    lo = np.array([priors[n]['min'] for n in names])
    hi = np.array([priors[n]['max'] for n in names])
    psr = names[0].split('_')[0]

    samples, temps, _ = load_jexplore_run(args.outdir)
    p = samples['p']
    if p.shape[1] != len(names):
        raise ValueError(f'chains have {p.shape[1]} columns, prior_dict.json lists '
                         f'{len(names)} sampled parameters (vector parameters not supported)')
    # Chain i runs at temps[i % ntemps]: the T=1 chains are 0, ntemps, 2*ntemps, ...
    cold = np.arange(p.shape[0]) % len(temps) == 0
    x = lo + p[cold].transpose(0, 2, 1) * (hi - lo)         # (nwalker, nsamples, npar)
    burn = int(args.burn * x.shape[1])

    plotdir = os.path.join(args.outdir, 'plots')
    os.makedirs(plotdir, exist_ok=True)
    path = os.path.join(plotdir, f'traces.{args.format}')
    loglik = None
    if 'll' in samples:
        loglik = {'log L': (samples['ll'][cold][:, 0, :], '#257de0')}
    plot_traces(x, names, path, burn, truths=load_truths(args.truths), psr=psr, loglik=loglik,
                title=f'{psr} parameter estimation ({os.path.basename(os.path.normpath(args.outdir))}): '
                      f'{cold.sum()} walkers at T=1')
    print('written', path)


if __name__ == '__main__':
    main()
