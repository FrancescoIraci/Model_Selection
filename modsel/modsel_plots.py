"""
Diagnostic plots of a modsel_single_psr.py run (T=1 chains only).

    OUTDIR/plots/overview.png      (a) model index of a few walkers
                                   (b) running Bayes factor
                                   (c) per-walker fraction of samples in each model
                                   (d) number of model switches per walker
    OUTDIR/plots/corner.png        parameters switched off in some model, samples coloured
                                   by the model the walker was in
    OUTDIR/plots/modsel_vs_pe.png  (with --pe) marginal posteriors of the largest model:
                                   model selection vs the parameter-estimation run
    OUTDIR/plots/traces.png        convergence: Bayes factor of each epoch, log-likelihood
                                   of the walkers in each model, and for every parameter the
                                   median and 16-84% band over the walkers that have it
                                   switched on, burn-in included (grey)

With --truths (e.g. the _injection.json of a simulated pulsar), the injected values
are marked on the parameter plots.

Usage:
    python modsel/modsel_plots.py OUTDIR [--burn 0.25] [--pe SPNA_OUTDIR] [--truths FILE.json]
        [--format png|pdf]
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
# Shared helpers live in <repo>/utils
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
from trace_plots import load_jexplore_run, plot_traces

# One colour per model, fixed order (M0, M1, ...).
MODEL_COLOURS = ['#f47230', '#257de0', '#2a9d8f', '#9b5de5', '#c0392b']
NEUTRAL = '#34495e'        # single-series histograms
PE_COLOUR = '#9c9c9c'      # parameter-estimation reference
TRUTH = '#191919'          # injected values
INK, INK2 = '#191919', '#555555'

plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': '#888888', 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': False, 'legend.frameon': False})


def short(name, psr):
    """Parameter name without the pulsar prefix."""
    return name[len(psr) + 1:] if name.startswith(psr + '_') else name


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


def plot_overview(k, nmod, labels, path):
    """k: (nwalker, nsamples) model index of the T=1 chains, after burn-in."""
    nw, ns = k.shape
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))

    # (a) model index of a few walkers: one horizontal segment per sample,
    # coloured by the model the walker is in, thin connectors at the switches.
    a = ax[0, 0]
    nshow, nseg = min(4, nw), min(ns, 300)
    for i in range(nshow):
        y = k[i, :nseg] + i * (nmod + 1)
        t = np.arange(nseg)
        for m in range(nmod):
            sel = k[i, :nseg] == m
            a.hlines(y[sel], t[sel] - 0.5, t[sel] + 0.5, color=MODEL_COLOURS[m], lw=2.2)
        sw = np.nonzero(np.diff(k[i, :nseg]))[0]
        a.vlines(sw + 0.5, y[sw], y[sw + 1], color=INK2, lw=0.6)
    a.set_yticks([i * (nmod + 1) + m for i in range(nshow) for m in range(nmod)])
    a.set_yticklabels([f'walker {i}  M{m}' for i in range(nshow) for m in range(nmod)],
                      fontsize=7.5)
    a.set(title=f'(a) Model of {nshow} walkers, first {nseg} samples', xlabel='sample')

    # (b) running Bayes factor, pooled over walkers
    b = ax[0, 1]
    n_0 = np.cumsum((k == 0).sum(axis=0))
    for m in range(1, nmod):
        n_m = np.cumsum((k == m).sum(axis=0))
        bf = np.where(n_0 > 0, n_m / np.maximum(n_0, 1), np.nan)
        b.plot(np.arange(1, ns + 1), bf, color=MODEL_COLOURS[m], lw=1.8, label=f'BF(M{m}/M0)')
        b.axhline(bf[-1], color=MODEL_COLOURS[m], lw=0.9, ls='--')
    b.set(title='(b) Bayes factor using samples 1..n of every walker',
          xlabel='n (samples per walker)', ylabel='Bayes factor', yscale='log')
    b.legend()

    # (c) per-walker fraction of samples in each model; dashed: all walkers pooled
    c = ax[1, 0]
    bins = np.linspace(0, 1, 41)
    for m in range(nmod):
        frac = (k == m).mean(axis=1)
        c.hist(frac, bins, histtype='step', lw=2, color=MODEL_COLOURS[m],
               label=f'M{m} {labels[m]}')
        c.axvline((k == m).mean(), color=MODEL_COLOURS[m], lw=1, ls='--')
    c.set(title='(c) Fraction of its samples each walker spends in each model',
          xlabel='fraction of samples (dashed: all walkers together = P(M | d))',
          ylabel='number of walkers', xlim=(0, 1))
    c.legend(fontsize=8.5)

    # (d) number of model switches of each walker
    d = ax[1, 1]
    sw = (k[:, 1:] != k[:, :-1]).sum(axis=1)
    d.hist(sw, 30, color=NEUTRAL, edgecolor='white', linewidth=0.5)
    d.set(title=f'(d) Model switches of each walker over {ns} samples (mean {sw.mean():.0f})',
          xlabel='number of switches', ylabel='number of walkers')

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_corner(x, k, names, psr, nmod, labels, truths, path, nmax=20000, seed=0):
    """x: (nsamples, npar) physical values; k: (nsamples,) model index."""
    rng = np.random.default_rng(seed)
    sub = rng.choice(x.shape[0], min(nmax, x.shape[0]), replace=False)
    xs, ks = x[sub], k[sub]
    npar = len(names)
    fig, ax = plt.subplots(npar, npar, figsize=(2.8 * npar + 1.5, 2.8 * npar + 1),
                           squeeze=False)
    lims = [np.percentile(x[:, i], [0.5, 99.5]) for i in range(npar)]
    tv = [truths.get(n) for n in names]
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
                        a.hist(x[sel, i], bins, density=True, histtype='step', lw=1.8,
                               color=MODEL_COLOURS[m])
                if tv[i] is not None:
                    a.axvline(tv[i], color=TRUTH, lw=1.2, ls='--')
                a.set_yticks([])
            else:
                for m in range(nmod):
                    sel = ks == m
                    a.scatter(xs[sel, j], xs[sel, i], s=3, lw=0, alpha=0.6,
                              color=MODEL_COLOURS[m], rasterized=True)
                if tv[j] is not None:
                    a.axvline(tv[j], color=TRUTH, lw=1.2, ls='--')
                if tv[i] is not None:
                    a.axhline(tv[i], color=TRUTH, lw=1.2, ls='--')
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
    if any(t is not None for t in tv):
        handles.append(plt.Line2D([], [], color=TRUTH, lw=1.2, ls='--', label='injected value'))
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


def plot_vs_pe(x_ms, x_pe, names, psr, big_label, truths, path):
    """Marginals of the largest model: model selection vs parameter estimation."""
    npar = len(names)
    ncol = min(4, npar)
    nrow = int(np.ceil(npar / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.7 * nrow), squeeze=False)
    for i, n in enumerate(names):
        a = ax.flat[i]
        lo, hi = np.percentile(np.concatenate([x_ms[:, i], x_pe[:, i]]), [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        a.hist(x_pe[:, i], bins, density=True, histtype='stepfilled', color=PE_COLOUR,
               alpha=0.7, label='parameter estimation (spna)')
        a.hist(x_ms[:, i], bins, density=True, histtype='step', lw=1.8, color=MODEL_COLOURS[1],
               label=f'model selection, samples in {big_label}')
        if n in truths:
            a.axvline(truths[n], color=TRUTH, lw=1.2, ls='--', label='injected value')
        a.set(title=short(n, psr), yticks=[])
    for a in ax.flat[npar:]:
        a.axis('off')
    fig.suptitle(f'{big_label}: posteriors from the model-selection run (samples with the walker '
                 f'in {big_label}) vs the parameter-estimation run of the same model.\n'
                 'They sample the same posterior, so they should agree.',
                 x=0.02, ha='left', fontsize=10, color=INK)
    handles, leg_labels = ax.flat[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc='upper left', bbox_to_anchor=(0.02, 0.9),
               ncol=len(handles), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bf_per_epoch(k, nmod, nfiles, nboot=200, seed=0):
    """Bayes factors Mm/M0 computed separately in each epoch, with a bootstrap over walkers.

    k: (nwalker, nsamples) model index of the T=1 chains, burn-in included.
    Returns {label: (centres, values, lo16, hi84)}.
    """
    rng = np.random.default_rng(seed)
    nw, ns = k.shape
    edges = np.linspace(0, ns, nfiles + 1).astype(int)
    out = {}
    for m in range(1, nmod):
        c, v, lo, hi = [], [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            blk = k[:, a:b]
            with np.errstate(divide='ignore', invalid='ignore'):
                val = (blk == m).mean() / (blk == 0).mean()
                boot = []
                for _ in range(nboot):
                    w = rng.integers(0, nw, nw)
                    boot.append((blk[w] == m).mean() / (blk[w] == 0).mean())
            boot = np.asarray(boot)
            boot = boot[np.isfinite(boot)]
            c.append(0.5 * (a + b))
            v.append(val if np.isfinite(val) else np.nan)
            lo.append(np.percentile(boot, 16) if boot.size else np.nan)
            hi.append(np.percentile(boot, 84) if boot.size else np.nan)
        out[f'BF(M{m}/M0)'] = tuple(np.asarray(z) for z in (c, v, lo, hi))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir')
    parser.add_argument('--burn', type=float, default=0.25,
                        help='fraction of samples discarded as burn-in (default 0.25)')
    parser.add_argument('--pe', default=None,
                        help='spna_sampling.py output directory of the largest model, '
                             'to compare its posteriors with the model selection')
    parser.add_argument('--truths', default=None,
                        help='JSON with injected values by full parameter name '
                             '(e.g. the _injection.json of make_fake_psr.py)')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'],
                        help='image format (default png)')
    args = parser.parse_args()
    ext = args.format

    with open(os.path.join(args.outdir, 'run_info.json')) as f:
        info = json.load(f)
    psr, labels = info['pulsar'], [os.path.splitext(m)[0] for m in info['models']]
    all_params = info['all_params']
    on_idx = [np.array(m, dtype=int) for m in info['on_idx']]
    off_idx = [np.array(m, dtype=int) for m in info['off_idx']]
    lo, hi = np.array(info['prior_lo']), np.array(info['prior_hi'])
    nmod = len(on_idx)
    truths = load_truths(args.truths)
    plotdir = os.path.join(args.outdir, 'plots')
    os.makedirs(plotdir, exist_ok=True)

    samples, temps, nfiles = load_jexplore_run(args.outdir)
    k, p = samples['k'], samples['p']
    # Chain i runs at temps[i % ntemps]: the T=1 chains are 0, ntemps, 2*ntemps, ...
    cold = np.arange(k.shape[0]) % len(temps) == 0
    burn = int(args.burn * k.shape[-1])
    k_full, p_full = k[cold], p[cold]                       # burn-in included
    k_cold = k_full[:, burn:]                               # (nwalker, ns)
    p_cold = p_full[:, :, burn:]                            # (nwalker, dim, ns)
    x_all = lo + p_cold.transpose(0, 2, 1).reshape(-1, p_cold.shape[1]) * (hi - lo)
    k_all = k_cold.reshape(-1)

    plot_overview(k_cold, nmod, labels, os.path.join(plotdir, f'overview.{ext}'))
    print('written', os.path.join(plotdir, f'overview.{ext}'))

    # Parameters switched off in at least one model.
    off_any = sorted({int(i) for o in off_idx for i in o})
    if off_any:
        sel = np.array(off_any[:6])
        plot_corner(x_all[:, sel], k_all, [all_params[i] for i in sel], psr, nmod, labels,
                    truths, os.path.join(plotdir, f'corner.{ext}'))
        print('written', os.path.join(plotdir, f'corner.{ext}'))

    # Convergence: BF per epoch and ensemble traces of the active parameters.
    x_full = lo + p_full.transpose(0, 2, 1) * (hi - lo)     # (nwalker, nsamples, dim)
    on_mask = np.zeros((nmod, len(all_params)), dtype=bool)
    for m, on in enumerate(on_idx):
        on_mask[m, on] = True
    loglik = None
    if 'll' in samples:
        ll_full = samples['ll'][cold][:, 0, :]               # log L of the current model
        loglik = {f'walkers in M{m} {labels[m]}': (np.where(k_full == m, ll_full, np.nan),
                                                   MODEL_COLOURS[m]) for m in range(nmod)}
    plot_traces(x_full, all_params, os.path.join(plotdir, f'traces.{ext}'), burn,
                active=on_mask[k_full], truths=truths, psr=psr, loglik=loglik,
                title=f'{psr} model selection\nTop: Bayes factor of each epoch, log-likelihood '
                      f'of the walkers in each model. Below: parameters of the walkers that have '
                      f'them switched on',
                block_bf=bf_per_epoch(k_full, nmod, nfiles))
    print('written', os.path.join(plotdir, f'traces.{ext}'))

    if args.pe:
        from make_pseudoprior import load_cold_chains
        with open(os.path.join(args.pe, 'prior_dict.json')) as f:
            pe_priors = json.load(f)
        pe_names = [n for n, s in pe_priors.items() if s['dist'] != 'constant']
        u_pe = load_cold_chains(args.pe, args.burn)
        pe_lo = np.array([pe_priors[n]['min'] for n in pe_names])
        pe_hi = np.array([pe_priors[n]['max'] for n in pe_names])
        x_pe = pe_lo + u_pe * (pe_hi - pe_lo)
        # Largest model of the model selection = the one with most active parameters.
        big = int(np.argmax([o.size for o in on_idx]))
        common = [n for n in pe_names if n in all_params and all_params.index(n) in on_idx[big]]
        x_ms = x_all[k_all == big][:, [all_params.index(n) for n in common]]
        x_pe = x_pe[:, [pe_names.index(n) for n in common]]
        plot_vs_pe(x_ms, x_pe, common, psr, f'M{big} {labels[big]}', truths,
                   os.path.join(plotdir, f'modsel_vs_pe.{ext}'))
        print('written', os.path.join(plotdir, f'modsel_vs_pe.{ext}'))


if __name__ == '__main__':
    main()
