# Single-pulsar noise analysis and model selection

Single-pulsar noise analysis with [discovery](https://github.com/nanograv/discovery)
likelihoods and the jexplore sampler: parameter estimation, and product-space
(Carlin & Chib) model selection between noise models.

## Layout

```
utils/        shared helpers
              model_builder.py : discovery likelihood and priors from a JSON noise model
              my_rwalk.py      : multivariate random-walk step for jexplore
spna/         parameter estimation
              spna_sampling.py
modsel/       model selection
              modsel_single_psr.py : model-selection run
              modsel_postprocess.py: model probabilities, Bayes factors, per-model posteriors
simulations/  test data
              make_fake_psr.py : fakepta pulsar (WN + RN, with and without DM) as discovery feathers
```

Scripts in `spna/` and `modsel/` find `utils/` by relative path: no `PYTHONPATH` needed.
Works with stock discovery (tested with 0.5.1) and with the patched `discovery_new`.

## Usage

Parameter estimation:
```
python spna/spna_sampling.py --feathers_path DIR --pulsar PSR.feather --noise_model MODEL.json --outdir OUTDIR
```

Model selection and post-processing:
```
python modsel/modsel_single_psr.py PSR.feather PSEUDO.npz OUTDIR [--fix-wn]
python modsel/modsel_postprocess.py OUTDIR [--burn 0.25]
```

Simulated test pulsar (needs fakepta):
```
python simulations/make_fake_psr.py OUTDIR [--dm-log10-A -13.9] [--seed 1]
```

## Pseudo-prior file

One `.npz` per pulsar, from a parameter-estimation run of the largest model:

- `names`: parameter names (discovery convention)
- `mu`, `cov`: mean and covariance of a Gaussian fit in probit space, `z = ndtri(u)`,
  with `u` the unit-cube value of each parameter under the model-selection priors
- `eps_mix`: weight of the uniform plateau mixed with the Gaussian

For each model, the pseudo-prior of its switched-off parameters is the marginal of this
Gaussian on those parameters. If the file covers every parameter, it also provides the
starting points of the walkers.
