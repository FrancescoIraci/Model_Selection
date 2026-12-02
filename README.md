# Single-pulsar noise model selection

Product-space (Carlin & Chib) model selection between single-pulsar noise models, with
[discovery](https://github.com/nanograv/discovery) likelihoods and the jexplore sampler.

All models include white noise (sampled or fixed) and the marginalised timing model.
Each model adds a set of noise components, e.g. `[['rn'], ['rn', 'dm']]` compares
RN against RN + DM.

## Scripts

- `modsel_single_psr.py`: builds the likelihood of each model and runs the model-selection
  sampler. Settings (models, Fourier components, priors, walkers, temperatures) are at the top.
  ```
  python modsel_single_psr.py PSR.feather PSEUDO.npz OUTDIR [--fix-wn]
  ```
- `modsel_postprocess.py`: model probabilities and Bayes factors from the T=1 chains,
  bootstrap uncertainty, number of model switches, per-model posteriors in physical units.
  ```
  python modsel_postprocess.py OUTDIR [--burn 0.25]
  ```

## Pseudo-prior file

One `.npz` per pulsar, from a parameter-estimation run of the largest model:

- `names`: parameter names (discovery convention)
- `mu`, `cov`: mean and covariance of a Gaussian fit in probit space, `z = ndtri(u)`,
  with `u` the unit-cube value of each parameter under the priors of `modsel_single_psr.py`
- `eps_mix`: weight of the uniform plateau mixed with the Gaussian

For each model, the pseudo-prior of its switched-off parameters is the marginal of this
Gaussian on those parameters. If the file covers every parameter, it also provides the
starting points of the walkers.
