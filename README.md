# Single-pulsar noise analysis and model selection

Single-pulsar noise analysis with [discovery](https://github.com/nanograv/discovery)
likelihoods and the jexplore sampler: parameter estimation, and product-space
(Carlin & Chib) model selection between noise models.

## Layout

```
utils/        shared helpers
              model_builder.py : discovery likelihood and priors from a JSON noise model
              my_rwalk.py      : multivariate random-walk step for jexplore
              trace_plots.py   : reading jexplore output, ensemble trace plots
spna/         parameter estimation
              spna_sampling.py
              spna_plots.py    : convergence traces of a spna run
              spna_reconstruct.py: time-domain reconstruction of the GP noises
modsel/       model selection
              make_pseudoprior.py  : pseudo-prior .npz from a spna run
              modsel_single_psr.py : model-selection run
              modsel_postprocess.py: model probabilities, Bayes factors, per-model posteriors
              modsel_plots.py      : diagnostic plots (model jumps, BF convergence, traces, corner, vs spna)
simulations/  test data
              make_fake_psr.py : fakepta pulsar (WN + RN, with and without DM) as discovery feathers,
                                 plus the injected values and time-domain realisations
noise_models/ JSON noise-model definitions, shared by spna and modsel
slurm/        job.sh: run any script of the repository inside the container as a SLURM job
```

Scripts in `spna/` and `modsel/` find `utils/` by relative path: no `PYTHONPATH` needed.
Works with stock discovery (tested with 0.5.1) and with the patched `discovery_new`.
Likelihoods and priors always come from `utils/model_builder.py` and the JSON noise models,
so parameter estimation and model selection use the same parameter names and priors.
A parameter shared by several models must have the same prior in all their JSON files.

## Usage

Parameter estimation:
```
python spna/spna_sampling.py --feathers_path DIR --pulsar PSR.feather --noise_model MODEL.json --outdir OUTDIR
python spna/spna_plots.py OUTDIR [--burn 0.25] [--truths INJECTION.json] [--format png|pdf]
python spna/spna_reconstruct.py OUTDIR --feather PSR.feather [--injected PSR_injected_signals.npz]
```

Model selection: pseudo-prior from a spna run of the largest model, run, post-processing:
```
python modsel/make_pseudoprior.py SPNA_OUTDIR PSEUDO.npz [--burn 0.25]
python modsel/modsel_single_psr.py PSR.feather PSEUDO.npz OUTDIR \
    --models noise_models/wn_rn.json noise_models/wn_rn_dm.json \
    [--nwalker 64] [--ntemps 5] [--temp_max 10] [--niters 200] [--nepoch 20]
python modsel/modsel_postprocess.py OUTDIR [--burn 0.25]
python modsel/modsel_plots.py OUTDIR [--burn 0.25] [--pe SPNA_OUTDIR] [--truths INJECTION.json] [--format png|pdf]
```

Simulated test pulsar (needs fakepta):
```
python simulations/make_fake_psr.py OUTDIR [--dm-log10-A -13.9] [--seed 1]
```

## Running on the cluster

`slurm/job.sh` runs one script inside the container. Submit from the repository root;
GPU or CPU is chosen at submission, and JAX uses the GPU only if the container can drive it:
```
sbatch -p gpu_v100 --gpus 1 slurm/job.sh spna/spna_sampling.py --feathers_path ...   # GPU
sbatch slurm/job.sh spna/spna_sampling.py --feathers_path ...                        # CPU
```
Resources in the script header are defaults (`--mem`, `-t`, `-c` override them).
Optional variables: `SIF` (container), `BIND` (folders visible in the container),
`JAX_CUDA_DIR` (folder with `jax-cuda12-plugin[with-cuda]` and `jax-cuda12-pjrt`, matching the
container's jaxlib, installed with `pip install --target`, for containers with CPU-only jaxlib).

## Pseudo-prior file

One `.npz` per pulsar, from a parameter-estimation run of the largest model:

- `names`: parameter names (discovery convention)
- `mu`, `cov`: mean and covariance of a Gaussian fit in probit space, `z = ndtri(u)`,
  with `u` the unit-cube value of each parameter under the model-selection priors
- `eps_mix`: weight of the uniform plateau mixed with the Gaussian

For each model, the pseudo-prior of its switched-off parameters is the marginal of this
Gaussian on those parameters. If the file covers every parameter, it also provides the
starting points of the walkers.
