"""
Reading jexplore output, shared by the scripts in scripts/spna and scripts/modsel.
"""

import glob
import json
import os
import re

import numpy as np


def epoch_files(outdir):
    """epochs_<n>.h5 files of a jexplore run, in epoch order."""
    files = sorted(glob.glob(os.path.join(outdir, 'epochs_*.h5')),
                   key=lambda f: int(re.search(r'epochs_(\d+)\.h5', f).group(1)))
    if not files:
        raise FileNotFoundError(f'no epochs_*.h5 files in {outdir}')
    return files


def load_run(outdir):
    """Concatenate all epochs of a jexplore run (one epoch per file).

    Returns (samples, temps, nfiles). samples holds, along the last axis the samples:
        'p'  : (nchain, dim, nsamples)  positions in the unit cube
        'll' : (nchain, nsamples)       log-likelihood (of the current model)
        'k'  : (nchain, nsamples)       model index, model-selection runs only
    plus any other per-sample quantity jexplore saved.
    """
    from jexplore.backends import DefaultBackend

    files = epoch_files(outdir)
    parts = {}
    for f in files:
        ep = DefaultBackend.read_epoch(f, iepoch=-1)
        for key, val in ep['samples'].items():
            parts.setdefault(key, []).append(np.asarray(val))
    samples = {key: np.concatenate(val, axis=-1) for key, val in parts.items()}
    for key in ('k', 'll', 'lp'):
        if key in samples and samples[key].ndim == 3 and samples[key].shape[1] == 1:
            samples[key] = samples[key][:, 0, :]
    return samples, np.asarray(ep['sampling']['temps']), len(files)


def cold_mask(nchain, temps):
    """Chains at T=1. jexplore assigns temperatures cyclically: chain i runs at
    temps[i % ntemps], so the T=1 chains are 0, ntemps, 2*ntemps, ..."""
    return np.arange(nchain) % len(temps) == 0


def load_truths(path):
    """Flat {parameter name: value} from a JSON file, nested dicts included
    (e.g. the _injection.json of scripts/simulations/make_fake_psr.py)."""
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
