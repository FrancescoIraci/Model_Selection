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
"""

import argparse
import copy
import json
import os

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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outdir')
    parser.add_argument('--dm-log10-A', type=float, default=-13.9,
                        help='injected DM amplitude (default -13.9)')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Epochs: regular cadence with random gaps.
    cadence = CADENCE_DAYS * 86400.0
    epochs = np.arange(0.0, TOBS_YR * YR, cadence)
    epochs = epochs[rng.uniform(size=epochs.size) > GAP_FRACTION]

    # Sky position (arbitrary) and pulsar with zero residuals.
    psr = Pulsar(epochs, theta=1.2, phi=2.0, backend_config=BACKEND_CONFIG,
                 custom_noisedict=WHITE_NOISE,
                 custom_model={'RN': N_RN, 'DM': N_DM, 'Sv': None}, rng=rng)

    # Inject white noise and red noise (shared by both versions).
    psr.add_white_noise(rng=rng)
    psr.add_red_noise(spectrum='powerlaw', rng=rng, **RN)

    psr_nodm = copy.deepcopy(psr)

    # Inject DM noise in one copy only.
    dm = {'log10_A': args.dm_log10_A, 'gamma': DM_GAMMA}
    psr.add_dm_noise(spectrum='powerlaw', rng=rng, **dm)

    # Only white-noise values go into the feather noisedict (used by --fix-wn).
    wn_dict = {k: v for k, v in psr.noisedict.items()
               if k.endswith('_efac') or k.endswith('_log10_tnequad')}

    base = os.path.join(args.outdir, psr.name)
    to_discovery_feather(psr, f'{base}_wn_rn_dm.feather', wn_dict)
    to_discovery_feather(psr_nodm, f'{base}_wn_rn.feather', wn_dict)

    injection = {
        'pulsar': psr.name,
        'seed': args.seed,
        'n_toas': int(len(psr.toas)),
        'tspan_yr': float(psr.Tspan / YR),
        'white_noise': wn_dict,
        # names as in discovery (rednoise / dmgp), to compare directly with posteriors
        f'{psr.name}_rednoise_log10_A': RN['log10_A'],
        f'{psr.name}_rednoise_gamma': RN['gamma'],
        f'{psr.name}_dmgp_log10_A': dm['log10_A'],
        f'{psr.name}_dmgp_gamma': dm['gamma'],
        'note': 'dmgp values injected only in the _wn_rn_dm version',
    }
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

    print(f'{psr.name}: {len(psr.toas)} TOAs over {psr.Tspan / YR:.1f} yr, '
          f'backends {sorted(set(map(str, psr.backend_flags)))}')
    print(f'written: {base}_wn_rn_dm.feather, {base}_wn_rn.feather, {base}_injection.json, '
          f'{base}_injected_signals.npz')


if __name__ == '__main__':
    main()
