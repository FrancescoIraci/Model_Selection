"""
Convergence plots shared by spna/ and modsel/: reading jexplore output and ensemble
trace plots (median and 16-84% band over walkers at each sample).
"""

import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TRACE = '#257de0'          # trace colour after burn-in
BURN = '#b5b5b5'           # trace colour during burn-in
TRUTH = '#191919'          # injected values
INK = '#191919'
MODEL_COLOURS = ['#f47230', '#257de0', '#2a9d8f', '#9b5de5', '#c0392b']


def load_jexplore_run(outdir):
    """Concatenate all epochs of a jexplore run.

    Returns (samples, temps, nfiles): samples is a dict with 'p' of shape
    (nchain, dim, nsamples) and, for model selection, 'k' of shape (nchain, nsamples).
    """
    from jexplore.backends import DefaultBackend

    files = sorted(glob.glob(os.path.join(outdir, 'epochs_*.h5')),
                   key=lambda f: int(re.search(r'epochs_(\d+)\.h5', f).group(1)))
    if not files:
        raise FileNotFoundError(f'no epochs_*.h5 files in {outdir}')
    parts = {}
    for f in files:
        ep = DefaultBackend.read_epoch(f, iepoch=-1)        # one epoch per file
        for key, val in ep['samples'].items():
            parts.setdefault(key, []).append(np.asarray(val))
    samples = {key: np.concatenate(val, axis=-1) for key, val in parts.items()}
    if 'k' in samples:
        samples['k'] = samples['k'][:, 0, :]
    return samples, np.asarray(ep['sampling']['temps']), len(files)


def short(name, psr):
    """Parameter name without the pulsar prefix."""
    return name[len(psr) + 1:] if psr and name.startswith(psr + '_') else name


def _band(ax, t, q16, q50, q84, burn, colour):
    """Median line and 16-84% band, grey before `burn`."""
    pre, post = t <= burn, t >= burn
    for sel, c in ((pre, BURN), (post, colour)):
        ax.fill_between(t[sel], q16[sel], q84[sel], color=c, alpha=0.35, lw=0)
        ax.plot(t[sel], q50[sel], color=c, lw=1.2)


def plot_traces(x, names, path, burn, active=None, truths=None, psr='', title='',
                block_bf=None, loglik=None):
    """Ensemble trace plot.

    x        : (nwalker, nsamples, npar) physical values of the T=1 walkers, burn-in included
    burn     : number of samples treated as burn-in (drawn in grey)
    active   : optional bool array like x; only active entries enter the median/band
               (model selection: walkers that have the parameter switched on)
    block_bf : optional dict {label: (centres, values, lo, hi)} drawn on a top panel
    loglik   : optional dict {label: (ll, colour)}, ll of shape (nwalker, nsamples) with NaN
               where a walker does not count for that label; drawn on its own panel
    """
    truths = truths or {}
    nw, ns, npar = x.shape
    if active is not None:
        x = np.where(active, x, np.nan)
    with np.errstate(all='ignore'):
        q16, q50, q84 = np.nanpercentile(x, [16, 50, 84], axis=0)    # (nsamples, npar)
    t = np.arange(ns)
    pre, post = t <= burn, t >= burn

    ntop = (1 if block_bf else 0) + (1 if loglik else 0)
    nrow = npar + ntop
    fig, axes = plt.subplots(nrow, 1, figsize=(11, 1.55 * nrow + 0.8), sharex=True,
                             squeeze=False)
    axes = axes[:, 0]

    if block_bf:
        a = axes[0]
        for m, (label, (c, v, lo, hi)) in enumerate(block_bf.items(), start=1):
            colour = MODEL_COLOURS[m % len(MODEL_COLOURS)]
            ok = np.isfinite(v)
            a.errorbar(c[ok], v[ok], yerr=[v[ok] - lo[ok], hi[ok] - v[ok]], fmt='o', ms=4,
                       color=colour, lw=1, label=label)
        a.axvspan(0, burn, color='#ededed', lw=0)
        a.set(yscale='log')
        a.set_ylabel('BF per epoch', rotation=0, ha='right', va='center', fontsize=8.5)
        a.legend(fontsize=8, loc='upper right')

    if loglik:
        a = axes[1 if block_bf else 0]
        for label, (ll, colour) in loglik.items():
            with np.errstate(all='ignore'):
                l16, l50, l84 = np.nanpercentile(ll, [16, 50, 84], axis=0)
            _band(a, t, l16, l50, l84, burn, colour)
            a.plot([], [], color=colour, lw=1.2, label=label)
        # zoom on the post-burn-in range: the first samples can be far below
        with np.errstate(all='ignore'):
            lo_, hi_ = np.nanpercentile(np.concatenate(
                [ll[:, burn:].ravel() for ll, _ in loglik.values()]), [0.5, 99.5])
        if np.isfinite(lo_) and np.isfinite(hi_) and hi_ > lo_:
            pad = 0.15 * (hi_ - lo_)
            a.set_ylim(lo_ - pad, hi_ + pad)
        a.set_ylabel('log L', rotation=0, ha='right', va='center', fontsize=8.5)
        if len(loglik) > 1:
            a.legend(fontsize=8, loc='lower right')

    for i in range(npar):
        a = axes[i + ntop]
        _band(a, t, q16[:, i], q50[:, i], q84[:, i], burn, TRACE)
        if names[i] in truths:
            a.axhline(truths[names[i]], color=TRUTH, lw=1, ls='--')
        a.set_ylabel(short(names[i], psr), rotation=0, ha='right', va='center', fontsize=8.5)

    axes[-1].set_xlabel('sample')
    for a in axes:
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.grid(False)
    legend = [plt.Line2D([], [], color=TRACE, lw=1.2, label='median over walkers'),
              plt.Rectangle((0, 0), 1, 1, color=TRACE, alpha=0.35, label='16-84% over walkers')]
    if any(n in truths for n in names):
        legend.append(plt.Line2D([], [], color=TRUTH, lw=1, ls='--', label='injected value'))
    fig.legend(handles=legend, loc='upper right', ncol=len(legend), fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.99, 0.995))
    if title:
        fig.suptitle(title, x=0.01, ha='left', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (1.55 * nrow + 0.8)))
    fig.savefig(path, dpi=130)
    plt.close(fig)
