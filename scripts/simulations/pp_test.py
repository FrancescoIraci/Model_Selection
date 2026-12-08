"""
P-P (calibration) test of the parameter estimation on simulated datasets.

For every run in RUNS (one sub-folder per dataset, e.g. runs/pp/seed_000) and every
parameter, the percentile of the injected value in the T=1 posterior is computed. If the
injections are drawn from the same priors used in the analysis and the analysis is correct,
these percentiles are uniform in [0, 1]: the fraction of datasets with percentile below c
equals c (P-P plot on the diagonal), and the injected value falls in the central 68% (90%)
credible interval in 68% (90%) of the datasets.

    RUNS/pp_test.png (or .pdf)   P-P plot, with the 95% band expected for this number of runs
    RUNS/pp_test.csv             percentile of every injected value in every run

Usage:
    python scripts/simulations/pp_test.py RUNS --data DATA [--burn 0.25] [--format png|pdf]
        RUNS : folder of spna runs, one sub-folder per dataset (seed_000, seed_001, ...)
        DATA : folder of simulated datasets with the same sub-folder names
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Shared helpers live in <repo>/utils
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'utils'))
from chains import cold_mask, load_run, load_truths

COLOURS = ['#257de0', '#f47230', '#2a9d8f', '#9b5de5', '#c0392b', '#d4a017', '#34495e', '#d6336c']
INK, INK2 = '#191919', '#555555'

plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#888888', 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False})


def percentiles_of_run(rundir, truths, burn):
    """Percentile of each injected value in the T=1 posterior of one spna run."""
    with open(os.path.join(rundir, 'prior_dict.json')) as f:
        priors = json.load(f)
    names = [n for n, s in priors.items() if s['dist'] != 'constant']
    lo = np.array([priors[n]['min'] for n in names])
    hi = np.array([priors[n]['max'] for n in names])
    samples, temps, _ = load_run(rundir)
    p = samples['p']
    cold = cold_mask(p.shape[0], temps)
    nburn = int(burn * p.shape[-1])
    x = lo + p[cold][:, :, nburn:].transpose(0, 2, 1).reshape(-1, len(names)) * (hi - lo)
    return {n: float(np.mean(x[:, i] < truths[n])) for i, n in enumerate(names) if n in truths}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', help='folder with one spna run per dataset')
    parser.add_argument('--data', required=True, help='folder with the simulated datasets')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples discarded as burn-in (default 0.25)')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'])
    args = parser.parse_args()

    rows, skipped = [], []
    for rundir in sorted(glob.glob(os.path.join(args.runs, '*'))):
        if not os.path.isdir(rundir):
            continue
        name = os.path.basename(rundir)
        inj = glob.glob(os.path.join(args.data, name, '*_injection.json'))
        if not inj or not glob.glob(os.path.join(rundir, 'epochs_*.h5')):
            skipped.append(name)
            continue
        try:
            q = percentiles_of_run(rundir, load_truths(inj[0]), args.burn)
        except Exception as err:                     # incomplete or corrupted run
            skipped.append(f'{name} ({err})')
            continue
        rows.append((name, q))
    if skipped:
        print(f'skipped {len(skipped)}: {", ".join(skipped)}')
    if not rows:
        raise SystemExit(f'no usable runs in {args.runs}')

    # Parameters present in every run, without the pulsar prefix for the labels.
    params = sorted(set.intersection(*(set(q) for _, q in rows)))
    labels = {n: n.split('_', 1)[1] for n in params}
    Q = np.array([[q[n] for n in params] for _, q in rows])          # (nruns, npar)
    nruns = Q.shape[0]

    # Table: coverage of the central 68% and 90% intervals, and KS test against uniform.
    print(f'\n{nruns} runs')
    print(f'{"parameter":24s} {"in 68%":>7s} {"in 90%":>7s} {"KS p-value":>11s}')
    ks = {}
    for i, n in enumerate(params):
        c68 = np.mean((Q[:, i] > 0.16) & (Q[:, i] < 0.84))
        c90 = np.mean((Q[:, i] > 0.05) & (Q[:, i] < 0.95))
        ks[n] = stats.kstest(Q[:, i], 'uniform').pvalue
        print(f'{labels[n]:24s} {c68:7.2f} {c90:7.2f} {ks[n]:11.3f}')
    e68 = np.sqrt(0.68 * 0.32 / nruns)
    e90 = np.sqrt(0.90 * 0.10 / nruns)
    print(f'{"expected":24s} {0.68:7.2f} {0.90:7.2f}   (1-sigma: {e68:.2f}, {e90:.2f})')

    # P-P plot
    c = np.linspace(0, 1, 201)
    band = stats.binom.ppf([[0.025], [0.975]], nruns, c[None, :]) / nruns
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.fill_between(c, band[0], band[1], color='#e6e6e6', lw=0, label='95% expected spread')
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls='--')
    for i, n in enumerate(params):
        ecdf = np.mean(Q[:, i][:, None] <= c[None, :], axis=0)
        ax.plot(c, ecdf, color=COLOURS[i % len(COLOURS)], lw=1.6,
                label=f'{labels[n]} (p = {ks[n]:.2f})')
    ax.set(xlabel='credible level', ylabel='fraction of injections within it',
           xlim=(0, 1), ylim=(0, 1), title=f'P-P test, {nruns} datasets')
    ax.set_aspect('equal')
    ax.legend(fontsize=7.5, loc='upper left')
    fig.tight_layout()
    path = os.path.join(args.runs, f'pp_test.{args.format}')
    fig.savefig(path, dpi=150)
    print(f'\nwritten {path}')

    csv = os.path.join(args.runs, 'pp_test.csv')
    with open(csv, 'w') as f:
        f.write('run,' + ','.join(labels[n] for n in params) + '\n')
        for (name, q) in rows:
            f.write(name + ',' + ','.join(f'{q[n]:.4f}' for n in params) + '\n')
    print(f'written {csv}')


if __name__ == '__main__':
    main()
