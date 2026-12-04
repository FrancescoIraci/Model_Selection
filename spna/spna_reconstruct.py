"""
Time-domain reconstruction of the GP noises of a spna_sampling.py run.

For a random subset of posterior samples (T=1 chains, after burn-in), the Fourier
coefficients of every GP are drawn from their conditional posterior given the noise
parameters (discovery sample_conditional) and turned into time series.

    SPNA_OUTDIR/plots/reconstruction.png
      top    : residuals, by backend
      middle : one panel per GP, median and 16-84% band of the reconstructed delay
               (chromatic GPs referred to their reference frequency), with the injected
               realisation on top when --injected is given
      bottom : residuals minus the mean reconstruction of all GPs and a timing-model fit

The timing model absorbs part of every red process (offset, spin and DM polynomials,
annual terms), so before comparing, a quadratic in time is removed from each GP time
series, reconstructed and injected alike; for achromatic GPs also an annual sinusoid.

Usage:
    python spna/spna_reconstruct.py SPNA_OUTDIR --feather PSR.feather
        [--injected PSR_injected_signals.npz] [--ndraws 200] [--burn 0.25] [--format png|pdf]
"""

import argparse
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
jax.config.update('jax_enable_x64', True)

# Shared helpers live in <repo>/utils
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
import model_builder as mb
from model_builder import ds, ds_sig
from trace_plots import load_jexplore_run

RECON = '#257de0'
INJ = '#191919'
BACKEND_COLOURS = ['#257de0', '#f47230', '#2a9d8f', '#9b5de5', '#c0392b', '#7f8c8d']
INK, INK2 = '#191919', '#555555'
YR = 365.25 * 86400.0

plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#888888', 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False})


def remove_trend(t, y, annual):
    """Remove a quadratic in time (and an annual sinusoid) from y, along its last axis."""
    tc = (t - t.mean()) / (t.max() - t.min())
    cols = [np.ones_like(tc), tc, tc ** 2]
    if annual:
        w = 2 * np.pi * t / YR
        cols += [np.sin(w), np.cos(w)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, np.moveaxis(y, -1, 0).reshape(len(t), -1), rcond=None)
    fit = (A @ coef).reshape((len(t),) + y.shape[:-1])
    return y - np.moveaxis(fit, 0, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir', help='output directory of spna_sampling.py')
    parser.add_argument('--feather', required=True, help='feather file used for the run')
    parser.add_argument('--injected', default=None,
                        help='_injected_signals.npz of make_fake_psr.py (simulations only)')
    parser.add_argument('--ndraws', type=int, default=200,
                        help='posterior samples used for the reconstruction (default 200)')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples discarded as burn-in (default 0.25)')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'])
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    # Model and parameters of the run
    with open(os.path.join(args.outdir, 'noise_model.json')) as f:
        cfg = json.load(f)
    with open(os.path.join(args.outdir, 'prior_dict.json')) as f:
        priors = json.load(f)
    names = [n for n, s in priors.items() if s['dist'] != 'constant']
    constants = {n: s['value'] for n, s in priors.items() if s['dist'] == 'constant'}
    lo = np.array([priors[n]['min'] for n in names])
    hi = np.array([priors[n]['max'] for n in names])

    psr = ds.pulsar.Pulsar.read_feather(args.feather)
    L = mb.build_singlepulsar_likelihood(psr, cfg)
    F = np.asarray(L.N.F)                                   # (ntoa, ncoef) basis of all GPs
    index = L.N.index                                       # {<psr>_<gp>_coefficients(n): slice}
    sample = jax.jit(L.sample_conditional)

    # Posterior samples
    samples, temps, _ = load_jexplore_run(args.outdir)
    p = samples['p']
    cold = np.arange(p.shape[0]) % len(temps) == 0
    burn = int(args.burn * p.shape[-1])
    x = lo + p[cold][:, :, burn:].transpose(0, 2, 1).reshape(-1, len(names)) * (hi - lo)
    rng = np.random.default_rng(args.seed)
    draws = x[rng.choice(x.shape[0], min(args.ndraws, x.shape[0]), replace=False)]

    # GP blocks: name, slice, achromatic Fourier basis, reference frequency, chromaticity
    tspan = ds_sig.getspan([psr])
    gps = []
    for block, sli in index.items():
        m = re.fullmatch(rf'{re.escape(psr.name)}_(.+)_coefficients\((\d+)\)', block)
        if not m or m.group(1) not in cfg.get('gps', {}):
            continue
        gp, ncoef = m.group(1), int(m.group(2))
        spec = cfg['gps'][gp]
        _, _, fmat = ds_sig.fourierbasis(psr, ncoef // 2, tspan)   # achromatic basis
        chromatic = spec.get('basis', 'achromatic') != 'achromatic'
        fref = float(spec.get('fref', 1400.0))
        gps.append(dict(name=gp, sli=sli, fmat=np.asarray(fmat), chromatic=chromatic, fref=fref))

    # Draw the GP coefficients for every posterior sample
    key = jax.random.key(args.seed)
    series = {g['name']: [] for g in gps}                   # delay at fref, per TOA
    total = []                                              # all GPs, per TOA (observed freq)
    for row in draws:
        params = dict(zip(names, row))
        params.update(constants)
        key, coef = sample(key, params)
        c_all = np.zeros(F.shape[1])
        for block, sli in index.items():
            c_all[sli] = np.asarray(coef[block])
        total.append(F @ c_all)
        for g in gps:
            series[g['name']].append(g['fmat'] @ c_all[g['sli']])
    total = np.asarray(total)
    series = {k: np.asarray(v) for k, v in series.items()}

    # One point per observing epoch (TOAs of the same epoch share the time)
    t_all = np.asarray(psr.toas)
    t_unique, first = np.unique(t_all, return_index=True)
    t_yr = (t_unique - t_unique[0]) / YR

    inj = np.load(args.injected) if args.injected else None

    # Residuals and post-fit residuals (minus mean GP reconstruction and a timing-model fit)
    res = np.asarray(psr.residuals)
    err = np.asarray(psr.toaerrs)
    flags = np.asarray(psr.backend_flags)
    backends = sorted(set(flags))
    M = np.asarray(psr.Mmat)
    r = res - total.mean(axis=0)
    w = 1.0 / err ** 2
    beta, *_ = np.linalg.lstsq(M * np.sqrt(w)[:, None], r * np.sqrt(w), rcond=None)
    post = r - M @ beta

    # ------------------------------------------------------------------ figure
    nrow = 2 + len(gps)
    fig, ax = plt.subplots(nrow, 1, figsize=(11, 2.4 * nrow + 0.6), sharex=True)
    tt = (t_all - t_unique[0]) / YR

    def plot_res(a, y, title):
        for i, b in enumerate(backends):
            sel = flags == b
            a.errorbar(tt[sel], y[sel] * 1e6, yerr=err[sel] * 1e6, fmt='o', ms=2.5, lw=0.6,
                       color=BACKEND_COLOURS[i % len(BACKEND_COLOURS)], label=b)
        a.axhline(0, color=INK2, lw=0.6)
        a.set(ylabel='µs', title=title)

    plot_res(ax[0], res, 'Residuals')
    ax[0].legend(ncol=len(backends), fontsize=8, loc='upper right')

    for a, g in zip(ax[1:-1], gps):
        y = remove_trend(t_unique, series[g['name']][:, first], annual=not g['chromatic'])
        q16, q50, q84 = np.percentile(y, [16, 50, 84], axis=0) * 1e6
        a.fill_between(t_yr, q16, q84, color=RECON, alpha=0.35, lw=0)
        a.plot(t_yr, q50, color=RECON, lw=1.4, label='reconstruction: median, 16-84%')
        key_inj = f'{g["name"]}_fref'
        if inj is not None and key_inj in inj.files:
            yi = remove_trend(t_unique, inj[key_inj][first], annual=not g['chromatic'])
            a.plot(t_yr, yi * 1e6, color=INJ, lw=1.2, ls='--', label='injected')
        where = f' at {g["fref"]:g} MHz' if g['chromatic'] else ''
        removed = 'quadratic' if g['chromatic'] else 'quadratic and annual terms'
        a.set(ylabel='µs', title=f'{g["name"]}: delay{where} ({removed} removed)')
        a.legend(fontsize=8, loc='upper right')

    plot_res(ax[-1], post, 'Residuals minus mean GP reconstruction and timing-model fit '
                           '(should look white)')
    ax[-1].set_xlabel('time since first TOA [yr]')

    fig.suptitle(f'{psr.name}: time-domain reconstruction from {len(draws)} posterior samples '
                 f'({os.path.basename(os.path.normpath(args.outdir))})',
                 x=0.01, ha='left', fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    plotdir = os.path.join(args.outdir, 'plots')
    os.makedirs(plotdir, exist_ok=True)
    path = os.path.join(plotdir, f'reconstruction.{args.format}')
    fig.savefig(path, dpi=150)
    print('written', path)

    # Post-fit residual scatter vs the typical TOA error (EFAC/EQUAD not included)
    print(f'post-fit residuals: rms {np.std(post) * 1e6:.3f} µs, '
          f'median TOA error {np.median(err) * 1e6:.3f} µs')


if __name__ == '__main__':
    main()
