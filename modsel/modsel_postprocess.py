"""
Post-processing of a modsel_single_psr.py run: model probabilities and Bayes factors
from the T=1 chains, bootstrap uncertainty, mixing diagnostic, per-model posteriors.

Usage:
    python modsel_postprocess.py OUTDIR [--burn 0.25] [--nboot 1000]

Writes OUTDIR/posteriors_M<k>.npz with the physical samples of each model.
"""

import argparse
import glob
import json
import os
import re

import numpy as np

from jexplore.backends import DefaultBackend


def load_chains(outdir):
    """Concatenate all epochs. Returns k (nchain, nsamples) and p (nchain, dim, nsamples)."""
    files = sorted(glob.glob(os.path.join(outdir, 'epochs_*.h5')),
                   key=lambda f: int(re.search(r'epochs_(\d+)\.h5', f).group(1)))
    if not files:
        raise FileNotFoundError(f'no epochs_*.h5 files in {outdir}')
    ks, ps = [], []
    for f in files:
        ep = DefaultBackend.read_epoch(f, iepoch=-1)       # one epoch per file
        ks.append(np.asarray(ep['samples']['k'])[:, 0, :])
        ps.append(np.asarray(ep['samples']['p']))
    temps = np.asarray(ep['sampling']['temps'])
    return np.concatenate(ks, axis=-1), np.concatenate(ps, axis=-1), temps, len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples discarded as burn-in (default 0.25)')
    parser.add_argument('--nboot', type=int, default=1000, help='bootstrap resamplings')
    args = parser.parse_args()

    with open(os.path.join(args.outdir, 'run_info.json')) as f:
        info = json.load(f)
    models, all_params = info['models'], info['all_params']
    on_idx = [np.array(m, dtype=int) for m in info['on_idx']]
    lo, hi = np.array(info['prior_lo']), np.array(info['prior_hi'])
    nmod = len(models)

    k, p, temps, nfiles = load_chains(args.outdir)
    print(f"{info['pulsar']}: {nfiles} epochs, {k.shape[0]} chains, {k.shape[-1]} samples each")

    # Chain i runs at temps[i % ntemps]: the T=1 chains are 0, ntemps, 2*ntemps, ...
    cold = np.arange(k.shape[0]) % len(temps) == 0
    burn = int(args.burn * k.shape[-1])
    k_cold = k[cold, burn:]                     # (nwalker, nkept)
    p_cold = p[cold][:, :, burn:]               # (nwalker, dim, nkept)
    print(f'T=1 chains: {k_cold.shape[0]}, samples kept per chain: {k_cold.shape[1]}\n')

    # ------------------------------------------------------------------------
    # Model probabilities and Bayes factors w.r.t. M0 (equal prior odds)
    # ------------------------------------------------------------------------
    frac = np.array([(k_cold == m).mean() for m in range(nmod)])
    for m in range(nmod):
        print(f'P(M{m} | d) = {frac[m]:.4f}   {models[m]}')

    # Bootstrap over cold walkers: each walker is one (autocorrelated) chain.
    rng = np.random.default_rng(0)
    nw = k_cold.shape[0]
    fboot = np.array([[(k_cold[w] == m).mean() for m in range(nmod)]
                      for w in (rng.integers(0, nw, nw) for _ in range(args.nboot))])

    print()
    for m in range(1, nmod):
        if frac[0] == 0 or frac[m] == 0:
            print(f'BF(M{m} / M0): one of the two models never visited at T=1 '
                  f'(only a bound can be quoted)')
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            bf_b = fboot[:, m] / fboot[:, 0]
        lo68, hi68 = np.nanpercentile(bf_b, [16, 84])
        print(f'BF(M{m} / M0) = {frac[m] / frac[0]:.4g}   68% interval [{lo68:.4g}, {hi68:.4g}]')

    # ------------------------------------------------------------------------
    # Mixing: model switches per sample in the cold chains
    # ------------------------------------------------------------------------
    switches = np.mean(k_cold[:, 1:] != k_cold[:, :-1])
    print(f'\nmodel switches per sample (T=1): {switches:.3f}')

    # ------------------------------------------------------------------------
    # Per-model posteriors in physical units
    # ------------------------------------------------------------------------
    k_flat = k_cold.reshape(-1)
    p_flat = p_cold.transpose(0, 2, 1).reshape(-1, p_cold.shape[1])   # (nwalker*nkept, dim)
    for m in range(nmod):
        on = on_idx[m]
        u = p_flat[k_flat == m][:, on]
        x = lo[on] + u * (hi[on] - lo[on])
        out = os.path.join(args.outdir, f'posteriors_M{m}.npz')
        np.savez(out, samples=x, names=np.array([all_params[i] for i in on]))
        print(f'M{m}: {x.shape[0]} samples -> {out}')


if __name__ == '__main__':
    main()
