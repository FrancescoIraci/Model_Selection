"""
Diagnostic plots of a modsel_single_psr.py run (T=1 chains only).

    OUTDIR/plots/overview.png   model index of a few walkers, running Bayes factor,
                                per-walker time in each model and model switches
    OUTDIR/plots/corner.png     corner plot of the parameters switched off in some model,
                                samples coloured by the model the walker was in
    OUTDIR/plots/vs_pe.png      (with --pe) marginal posteriors of the largest model,
                                model selection vs the parameter-estimation run

Usage:
    python modsel/modsel_plots.py OUTDIR [--burn 0.25] [--pe SPNA_OUTDIR]
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modsel_postprocess import load_chains

# One colour per model, fixed order; grey for reference curves.
MODEL_COLOURS = ['#f47230', '#257de0', '#2a9d8f', '#9b5de5', '#c0392b']
GREY, INK, INK2 = '#9c9c9c', '#191919', '#666666'

plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': GREY, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#efefef',
                     'grid.linewidth': 0.8, 'legend.frameon': False})


def short(name, psr):
    """Parameter name without the pulsar prefix."""
    return name[len(psr) + 1:] if name.startswith(psr + '_') else name


def plot_overview(k, nmod, labels, path):
    """k: (nwalker, nsamples) model index of the T=1 chains, after burn-in."""
    nw, ns = k.shape
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))

    # (a) model index of a few walkers
    a = ax[0, 0]
    nshow, nseg = min(4, nw), min(ns, 400)
    for i in range(nshow):
        a.step(np.arange(nseg), k[i, :nseg] + i * nmod, where='mid', lw=1, color=INK2)
    a.set_yticks([i * nmod + m for i in range(nshow) for m in range(nmod)])
    a.set_yticklabels([f'w{i} M{m}' for i in range(nshow) for m in range(nmod)], fontsize=7.5)
    a.set(title=f'(a) Model index of {nshow} walkers (first {nseg} samples)',
          xlabel='sample')

    # (b) running Bayes factor, pooled over walkers
    b = ax[0, 1]
    for m in range(1, nmod):
        n_m = np.cumsum((k == m).sum(axis=0))
        n_0 = np.cumsum((k == 0).sum(axis=0))
        bf = np.where(n_0 > 0, n_m / np.maximum(n_0, 1), np.nan)
        b.plot(np.arange(1, ns + 1), bf, color=MODEL_COLOURS[m], lw=1.6, label=f'BF(M{m}/M0)')
        b.axhline(bf[-1], color=MODEL_COLOURS[m], lw=0.8, ls='--')
    b.set(title='(b) Bayes factor vs number of samples used', xlabel='samples per walker',
          ylabel='Bayes factor', yscale='log')
    b.legend()
    b.text(0.99, 0.02, 'flat at the end = converged', transform=b.transAxes, ha='right',
           fontsize=8.5, color=INK2)

    # (c) fraction of time each walker spends in each model
    c = ax[1, 0]
    frac = np.stack([(k == m).mean(axis=1) for m in range(nmod)], axis=1)
    bins = np.linspace(0, 1, 41)
    for m in range(nmod):
        c.hist(frac[:, m], bins, color=MODEL_COLOURS[m], alpha=0.6, label=f'M{m} {labels[m]}')
    c.set(title='(c) Fraction of time each walker spends in each model',
          xlabel='fraction of samples', ylabel='walkers')
    c.legend(fontsize=8.5)
    c.text(0.99, 0.98, 'narrow peaks = walkers agree', transform=c.transAxes, ha='right',
           va='top', fontsize=8.5, color=INK2)

    # (d) number of model switches per walker
    d = ax[1, 1]
    sw = (k[:, 1:] != k[:, :-1]).sum(axis=1)
    d.hist(sw, 30, color=GREY)
    d.set(title=f'(d) Model switches per walker (mean {sw.mean():.0f} over {ns} samples)',
          xlabel='switches', ylabel='walkers')
    d.text(0.99, 0.98, 'few switches = poor mixing,\nBayes factor unreliable',
           transform=d.transAxes, ha='right', va='top', fontsize=8.5, color=INK2)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_corner(x, k, names, psr, nmod, labels, path, nmax=20000, seed=0):
    """x: (nsamples, npar) physical values; k: (nsamples,) model index."""
    rng = np.random.default_rng(seed)
    sub = rng.choice(x.shape[0], min(nmax, x.shape[0]), replace=False)
    xs, ks = x[sub], k[sub]
    npar = len(names)
    fig, ax = plt.subplots(npar, npar, figsize=(2.6 * npar + 1.5, 2.6 * npar + 1),
                           squeeze=False)
    lims = [np.percentile(x[:, i], [0.5, 99.5]) for i in range(npar)]
    for i in range(npar):
        for j in range(npar):
            a = ax[i, j]
            if j > i:
                a.axis('off')
                continue
            if i == j:
                bins = np.linspace(*lims[i], 50)
                for m in range(nmod):
                    sel = k == m
                    if sel.any():
                        a.hist(x[sel, i], bins, density=True, histtype='step', lw=1.6,
                               color=MODEL_COLOURS[m])
                a.set_yticks([])
            else:
                for m in range(nmod):
                    sel = ks == m
                    a.scatter(xs[sel, j], xs[sel, i], s=2, lw=0, alpha=0.3,
                              color=MODEL_COLOURS[m])
                a.set_ylim(lims[i])
            a.set_xlim(lims[j])
            if i == npar - 1:
                a.set_xlabel(short(names[j], psr))
            else:
                a.set_xticklabels([])
            if j == 0 and i > 0:
                a.set_ylabel(short(names[i], psr))
    handles = [plt.Line2D([], [], color=MODEL_COLOURS[m], lw=2, label=f'walker in M{m} {labels[m]}')
               for m in range(nmod)]
    if npar > 1:
        ax[0, npar - 1].legend(handles=handles, loc='upper right', fontsize=9)
    else:
        ax[0, 0].legend(handles=handles, fontsize=8)
    fig.suptitle('Parameters switched off in some model.\nWhere a model does not use them, '
                 'their values are draws from the pseudo-prior', x=0.02, ha='left',
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vs_pe(x_ms, x_pe, names, psr, path):
    """Marginals of the largest model: model selection vs parameter estimation."""
    npar = len(names)
    ncol = min(4, npar)
    nrow = int(np.ceil(npar / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), squeeze=False)
    for i, n in enumerate(names):
        a = ax.flat[i]
        lo, hi = np.percentile(np.concatenate([x_ms[:, i], x_pe[:, i]]), [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        a.hist(x_pe[:, i], bins, density=True, histtype='stepfilled', color=GREY, alpha=0.5,
               label='parameter estimation')
        a.hist(x_ms[:, i], bins, density=True, histtype='step', lw=1.6, color='#257de0',
               label='model selection')
        a.set(title=short(n, psr), yticks=[])
    for a in ax.flat[npar:]:
        a.axis('off')
    ax.flat[0].legend(fontsize=8)
    fig.suptitle('Largest model: posteriors from the model selection vs the '
                 'parameter-estimation run (should agree)', x=0.02, ha='left', fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples discarded as burn-in (default 0.25)')
    parser.add_argument('--pe', default=None,
                        help='spna_sampling.py output directory of the largest model, '
                             'to compare its posteriors with the model selection')
    args = parser.parse_args()

    with open(os.path.join(args.outdir, 'run_info.json')) as f:
        info = json.load(f)
    psr, labels = info['pulsar'], [os.path.splitext(m)[0] for m in info['models']]
    all_params = info['all_params']
    on_idx = [np.array(m, dtype=int) for m in info['on_idx']]
    off_idx = [np.array(m, dtype=int) for m in info['off_idx']]
    lo, hi = np.array(info['prior_lo']), np.array(info['prior_hi'])
    nmod = len(on_idx)
    plotdir = os.path.join(args.outdir, 'plots')
    os.makedirs(plotdir, exist_ok=True)

    k, p, temps, _ = load_chains(args.outdir)
    cold = np.arange(k.shape[0]) % len(temps) == 0
    burn = int(args.burn * k.shape[-1])
    k_cold = k[cold, burn:]                                 # (nwalker, ns)
    p_cold = p[cold][:, :, burn:]                           # (nwalker, dim, ns)
    x_all = lo + p_cold.transpose(0, 2, 1).reshape(-1, p_cold.shape[1]) * (hi - lo)
    k_all = k_cold.reshape(-1)

    plot_overview(k_cold, nmod, labels, os.path.join(plotdir, 'overview.png'))
    print('written', os.path.join(plotdir, 'overview.png'))

    # Parameters switched off in at least one model.
    off_any = sorted(set(np.concatenate([o for o in off_idx if o.size] or [np.array([], int)]).tolist()))
    if off_any:
        sel = np.array(off_any[:6])
        plot_corner(x_all[:, sel], k_all, [all_params[i] for i in sel], psr, nmod, labels,
                    os.path.join(plotdir, 'corner.png'))
        print('written', os.path.join(plotdir, 'corner.png'))

    if args.pe:
        from make_pseudoprior import load_cold_chains
        with open(os.path.join(args.pe, 'prior_dict.json')) as f:
            pe_priors = json.load(f)
        pe_names = [n for n, s in pe_priors.items() if s['dist'] != 'constant']
        u_pe = load_cold_chains(args.pe, args.burn)
        x_pe = (np.array([pe_priors[n]['min'] for n in pe_names])
                + u_pe * (np.array([pe_priors[n]['max'] for n in pe_names])
                          - np.array([pe_priors[n]['min'] for n in pe_names])))
        # Largest model of the model selection = the one with most active parameters.
        big = int(np.argmax([o.size for o in on_idx]))
        common = [n for n in pe_names if n in all_params and all_params.index(n) in on_idx[big]]
        x_ms = x_all[k_all == big][:, [all_params.index(n) for n in common]]
        x_pe = x_pe[:, [pe_names.index(n) for n in common]]
        plot_vs_pe(x_ms, x_pe, common, psr, os.path.join(plotdir, 'vs_pe.png'))
        print('written', os.path.join(plotdir, 'vs_pe.png'))


if __name__ == '__main__':
    main()
