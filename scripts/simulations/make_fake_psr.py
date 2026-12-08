"""
Simulate one pulsar with fakepta and save it as a discovery feather file, in two
versions sharing the same TOAs, white-noise and red-noise realisations:

    <outdir>/<name>_wn_rn_dm.feather   : WN + RN + DM
    <outdir>/<name>_wn_rn.feather      : WN + RN only
    <outdir>/<name>_injection.json     : injected parameter values
    <outdir>/<name>_injected_signals.npz : time-domain realisations of the injected noises

Conventions match discovery: power-law PSD with the enterprise normalisation,
DM scaled as (1400 MHz / nu)^2, white noise as efac^2 sigma^2 + 10^(2 log10_tnequad)
(i.e. tnequad=True in makenoise_measurement).

Usage:
    python scripts/simulations/make_fake_psr.py OUTDIR [--dm-log10-A -13.9] [--seed 1]

Calibration datasets (e.g. for a P-P test): with --prior-json, every injected parameter
is drawn from the priors of that noise model (the same priors the analysis uses), and
--nsim datasets are written to OUTDIR/seed_000, OUTDIR/seed_001, ...

    python scripts/simulations/make_fake_psr.py OUTDIR --prior-json noise_models/pp_wn_rn_dm.json \\
        --nsim 100 [--first-seed 0]
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import pyarrow
import pyarrow.feather

from fakepta.fake_pta import Pulsar

YR = 365.25 * 86400.0

# ============================================================================
# Simulation settings
# ============================================================================

TOBS_YR = 10.0                     # observation span [yr]
CADENCE_DAYS = 14.0                # one epoch every two weeks
GAP_FRACTION = 0.25                # fraction of epochs randomly dropped

# Two backends covering 400-1600 MHz, several sub-band TOAs per epoch.
BACKEND_CONFIG = {
    'LBAND': {'sub_bands': [1300, 1400, 1500, 1600], 'RMS': 1e-6, 'p': 0.6},
    'LOW':   {'sub_bands': [400, 450, 500],          'RMS': 2e-6, 'p': 0.4},
}

WHITE_NOISE = {                     # per-backend EFAC and log10 EQUAD (tnequad)
    'LBAND_efac': 1.1, 'LBAND_log10_tnequad': -7.0,
    'LOW_efac':   0.9, 'LOW_log10_tnequad':   -6.5,
}

N_RN, N_DM = 30, 100                # Fourier components used for the injection
RN = {'log10_A': -13.5, 'gamma': 3.5}
DM_GAMMA = 2.5                      # DM amplitude is set from the command line


def to_discovery_feather(psr, filename, noisedict):
    """Write a fakepta Pulsar in the discovery feather format (discovery.pulsar.Pulsar).

    Fields fakepta does not provide (stoas, sunssb, planetssb, pos_t) are filled with
    placeholders: they are not used by white noise, red noise or DM, but they would be
    needed by deterministic signals such as the solar wind.
    """
    n = len(psr.toas)
    pos = np.asarray(psr.pos, dtype=float)

    arrays = {
        'toas': psr.toas.astype(float),
        'stoas': psr.toas.astype(float),                 # placeholder
        'toaerrs': psr.toaerrs.astype(float),
        'residuals': psr.residuals.astype(float),
        'freqs': psr.freqs.astype(float),
        'backend_flags': psr.backend_flags.astype(str),
    }
    vectors = {
        'Mmat': psr.Mmat,
        'sunssb': np.zeros((n, 6)),                      # placeholder
        'pos_t': np.tile(pos, (n, 1)),
    }
    for name, mat in vectors.items():
        for i in range(mat.shape[1]):
            arrays[f'{name}_{i}'] = mat[:, i].astype(float)
    planetssb = np.zeros((n, 9, 6))                      # placeholder
    for i in range(planetssb.shape[1]):
        for j in range(planetssb.shape[2]):
            arrays[f'planetssb_{i}_{j}'] = planetssb[:, i, j]
    for flag, vals in psr.flags.items():
        arrays[f'flags_{flag}'] = np.asarray(vals).astype(str)
    arrays['flags_be'] = psr.backend_flags.astype(str)  # backend flag, as in real data

    meta = {
        'name': psr.name,
        'dm': 0.0,
        'pdist': list(np.atleast_1d(psr.pdist).astype(float)),
        'pos': pos.tolist(),
        'phi': float(psr.phi),
        'theta': float(psr.theta),
        'fitpars': list(psr.fitpars),
        'noisedict': {k: float(v) for k, v in noisedict.items()},
    }
    table = pyarrow.Table.from_pydict(arrays, metadata={'json': json.dumps(meta)})
    pyarrow.feather.write_feather(table, filename)


def simulate(outdir, seed, white_noise, rn, dm, extra=None):
    """Simulate one pulsar and write its two feathers, injection file and realisations."""
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Epochs: regular cadence with random gaps.
    cadence = CADENCE_DAYS * 86400.0
    epochs = np.arange(0.0, TOBS_YR * YR, cadence)
    epochs = epochs[rng.uniform(size=epochs.size) > GAP_FRACTION]

    # Sky position (arbitrary) and pulsar with zero residuals.
    psr = Pulsar(epochs, theta=1.2, phi=2.0, backend_config=BACKEND_CONFIG,
                 custom_noisedict=white_noise,
                 custom_model={'RN': N_RN, 'DM': N_DM, 'Sv': None}, rng=rng)

    # Inject white noise and red noise (shared by both versions).
    psr.add_white_noise(rng=rng)
    psr.add_red_noise(spectrum='powerlaw', rng=rng, **rn)

    psr_nodm = copy.deepcopy(psr)

    # Inject DM noise in one copy only.
    psr.add_dm_noise(spectrum='powerlaw', rng=rng, **dm)

    # Only white-noise values go into the feather noisedict (used to fix the white noise).
    wn_dict = {k: v for k, v in psr.noisedict.items()
               if k.endswith('_efac') or k.endswith('_log10_tnequad')}

    base = os.path.join(outdir, psr.name)
    to_discovery_feather(psr, f'{base}_wn_rn_dm.feather', wn_dict)
    to_discovery_feather(psr_nodm, f'{base}_wn_rn.feather', wn_dict)

    injection = {
        'pulsar': psr.name,
        'seed': seed,
        'n_toas': int(len(psr.toas)),
        'tspan_yr': float(psr.Tspan / YR),
        'white_noise': wn_dict,
        # names as in discovery (rednoise / dmgp), to compare directly with posteriors
        f'{psr.name}_rednoise_log10_A': float(rn['log10_A']),
        f'{psr.name}_rednoise_gamma': float(rn['gamma']),
        f'{psr.name}_dmgp_log10_A': float(dm['log10_A']),
        f'{psr.name}_dmgp_gamma': float(dm['gamma']),
        'note': 'dmgp values injected only in the _wn_rn_dm version',
    }
    injection.update(extra or {})
    with open(f'{base}_injection.json', 'w') as f:
        json.dump(injection, f, indent=2)

    # Time-domain realisations of the injected noises, keyed by the discovery GP name:
    #   <gp>_toa  : delay at each TOA, at its observing frequency [s]
    #   <gp>_fref : same delay referred to FREF = 1400 MHz, i.e. the achromatic time series [s]
    FREF = 1400.0
    signals = {'toas': psr.toas, 'freqs': psr.freqs, 'fref': FREF}
    for fake_name, gp_name, idx in (('red_noise', 'rednoise', 0.0), ('dm_gp', 'dmgp', 2.0)):
        delay = psr.reconstruct_signal([fake_name], freqf=FREF)
        signals[f'{gp_name}_toa'] = delay
        signals[f'{gp_name}_fref'] = delay * (psr.freqs / FREF) ** idx
    signals['note'] = 'dmgp only in the _wn_rn_dm version; rednoise in both'
    np.savez(f'{base}_injected_signals.npz', **signals)
    return psr, base


def draw_from_priors(prior_json, seed):
    """Draw every injected parameter from the priors of a noise-model JSON.

    The priors are resolved by utils/model_builder.py exactly as in the analysis.
    Returns (white_noise, rn, dm) in the format expected by simulate().
    """
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(repo, 'utils'))
    import model_builder as mb

    with open(prior_json) as f:
        cfg = json.load(f)
    # Generic names: the prior patterns match on the suffix, not on the pulsar name.
    names = [f'PSR_{be}_{par}' for be in BACKEND_CONFIG for par in ('efac', 'log10_tnequad')]
    names += [f'PSR_{gp}_{par}' for gp in ('rednoise', 'dmgp') for par in ('log10_A', 'gamma')]
    priors = mb.generate_priors(names, cfg.get('priors'))

    # Separate stream from the noise realisation, so the same seed gives the same noise.
    rng = np.random.default_rng([seed, 1])
    val = {}
    for n in names:
        spec = priors[n]
        val[n] = spec['value'] if spec['dist'] == 'constant' else rng.uniform(spec['min'], spec['max'])

    white_noise = {f'{be}_{par}': val[f'PSR_{be}_{par}']
                   for be in BACKEND_CONFIG for par in ('efac', 'log10_tnequad')}
    rn = {par: val[f'PSR_rednoise_{par}'] for par in ('log10_A', 'gamma')}
    dm = {par: val[f'PSR_dmgp_{par}'] for par in ('log10_A', 'gamma')}
    return white_noise, rn, dm


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir')
    parser.add_argument('--dm-log10-A', type=float, default=-13.9,
                        help='injected DM amplitude (default -13.9; ignored with --prior-json)')
    parser.add_argument('--seed', type=int, default=1, help='seed of a single simulation')
    parser.add_argument('--prior-json', default=None,
                        help='noise-model JSON: draw every injected parameter from its priors')
    parser.add_argument('--nsim', type=int, default=1,
                        help='with --prior-json: number of datasets (OUTDIR/seed_000, ...)')
    parser.add_argument('--first-seed', type=int, default=0,
                        help='with --prior-json: seed of the first dataset (default 0)')
    args = parser.parse_args()

    if args.prior_json is None:
        psr, base = simulate(args.outdir, args.seed, WHITE_NOISE, RN,
                             {'log10_A': args.dm_log10_A, 'gamma': DM_GAMMA})
        print(f'{psr.name}: {len(psr.toas)} TOAs over {psr.Tspan / YR:.1f} yr, '
              f'backends {sorted(set(map(str, psr.backend_flags)))}')
        print(f'written: {base}_wn_rn_dm.feather, {base}_wn_rn.feather, {base}_injection.json, '
              f'{base}_injected_signals.npz')
        return

    for i in range(args.nsim):
        seed = args.first_seed + i
        wn, rn, dm = draw_from_priors(args.prior_json, seed)
        outdir = os.path.join(args.outdir, f'seed_{seed:03d}')
        psr, _ = simulate(outdir, seed, wn, rn, dm,
                          extra={'prior_json': os.path.abspath(args.prior_json)})
        print(f'{outdir}: RN ({rn["log10_A"]:.2f}, {rn["gamma"]:.2f})  '
              f'DM ({dm["log10_A"]:.2f}, {dm["gamma"]:.2f})')


if __name__ == '__main__':
    main()
