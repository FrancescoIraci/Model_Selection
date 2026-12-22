# Single-pulsar noise analysis and model selection

Single-pulsar noise analysis with [discovery](https://github.com/nanograv/discovery)
likelihoods and the jexplore sampler: parameter estimation, and product-space
(Carlin & Chib) model selection between noise models.

## Layout

```
scripts/                  everything you launch
  spna/                   parameter estimation
    sampling.py           run the sampler on one pulsar and one noise model
    plots.py              convergence traces (log-likelihood and parameters)
    reconstruct.py        time-domain reconstruction of the GP noises
  modsel/                 model selection
    pseudoprior.py        pseudo-prior .npz from a parameter-estimation run
    sampling.py           model-selection run
    postprocess.py        model probabilities, Bayes factors, per-model posteriors
    plots.py              model jumps, Bayes-factor convergence, traces, corner, comparison with spna
  simulations/
    make_fake_psr.py      fakepta pulsar (WN + RN, with and without DM) as discovery feathers,
                          with the injected values and time-domain realisations; or many
                          datasets with values drawn from the priors (calibration test)
    pp_test.py            P-P test of parameter estimation over many simulated datasets
utils/                    shared code, imported by the scripts
  model_builder.py        discovery likelihood and priors from a JSON noise model
  my_rwalk.py             multivariate random-walk step for jexplore
  chains.py               reading jexplore output, T=1 chains, injected values
  batched.py              chunked likelihood evaluation over chains (GPU memory guard)
  trace_plots.py          ensemble trace plots
noise_models/             JSON noise-model definitions, shared by spna and modsel
                          (epta_*.json: real data, EFAC + ECORR on the EPTA ECORR groups,
                          EFAC + EQUAD on the other systems)
slurm/
  job.sh                  run any script inside the container as a SLURM job (GPU or CPU)
```

Not tracked by git: `data/` (feathers, simulations), `runs/` (outputs), `reports/`,
`external/` (fakepta clone, earlier scripts).

The scripts find `utils/` by relative path, so they run from any folder with no `PYTHONPATH`.
They work with stock discovery (tested with 0.5.1) and with the patched `discovery_new`.
Likelihoods and priors always come from `utils/model_builder.py` and the JSON noise models, so
parameter estimation and model selection use the same parameter names and priors. A parameter
shared by several models must have the same prior in all their JSON files.

## Workflow

Commands from the repository root.

1. Parameter estimation of the largest model, and its plots:
   ```
   python scripts/spna/sampling.py --feathers_path DIR --pulsar PSR.feather \
       --noise_model noise_models/wn_rn_dm.json --outdir runs/pe_wn_rn_dm
   python scripts/spna/plots.py runs/pe_wn_rn_dm [--truths INJECTION.json] [--format pdf]
   python scripts/spna/reconstruct.py runs/pe_wn_rn_dm --feather PSR.feather \
       [--injected PSR_injected_signals.npz] [--format pdf]
   ```
2. Pseudo-prior from that run:
   ```
   python scripts/modsel/pseudoprior.py runs/pe_wn_rn_dm runs/pe_wn_rn_dm/pseudo.npz
   ```
3. Model selection, post-processing and plots:
   ```
   python scripts/modsel/sampling.py PSR.feather runs/pe_wn_rn_dm/pseudo.npz runs/modsel \
       --models noise_models/wn_rn.json noise_models/wn_rn_dm.json \
       [--nwalker 64] [--ntemps 5] [--temp_max 10] [--niters 200] [--nepoch 20]
   python scripts/modsel/postprocess.py runs/modsel [--burn 0.25]
   python scripts/modsel/plots.py runs/modsel --pe runs/pe_wn_rn_dm [--truths INJECTION.json] [--format pdf]
   ```

Simulated test pulsar (needs fakepta):
```
python scripts/simulations/make_fake_psr.py data/fake_data [--dm-log10-A -13.9] [--seed 1]
```

## Calibration (P-P) test

Datasets whose injected values are drawn from the same priors used in the analysis
(`noise_models/pp_wn_rn_dm.json`, amplitudes restricted to visible signals). If the parameter
estimation is correct, the percentile of each injected value in its posterior is uniform.
```
python scripts/simulations/make_fake_psr.py data/pp --prior-json noise_models/pp_wn_rn_dm.json --nsim 100
sbatch --array=0-99 -p gpu_v100 --gpus 1 slurm/job.sh scripts/spna/sampling.py \
    --feathers_path data/pp/seed_@TASK@ --pulsar J0738+2125_wn_rn_dm.feather \
    --noise_model noise_models/pp_wn_rn_dm.json --outdir runs/pp/seed_@TASK@ --nwalker 64 --ntemps 4
python scripts/simulations/pp_test.py runs/pp --data data/pp [--format pdf]
```
`pp_test.py` writes `runs/pp/pp_test.png` and `pp_test.csv`, and prints the coverage of the
68% and 90% intervals and a KS test per parameter. Unfinished runs are skipped.

## Running on the cluster

`slurm/job.sh` runs one script inside the container. Submit from the repository root; GPU or
CPU is chosen at submission, and JAX uses the GPU only if the container can drive it:
```
sbatch -p gpu_v100 --gpus 1 slurm/job.sh scripts/spna/sampling.py --feathers_path ...   # GPU
sbatch slurm/job.sh scripts/spna/sampling.py --feathers_path ...                        # CPU
```
In a job array (`--array=0-99`), every `@TASK@` in the arguments becomes the array index
as three digits (000-099). Resources in the script header are defaults (`--mem`, `-t`, `-c` override them). The container
runs with `--cleanenv`. By default it is
`external/epta-dr3-singularity/src/discovery_dr3_upstream_gpu.sif` (GPU-capable EPTA DR3 image).
Optional variables: `SIF` (another container image), `BIND` (folders visible in the container),
`JAX_CUDA_DIR` (CUDA plugin for containers with CPU-only jaxlib).

Short scripts (pseudo-prior, post-processing, plots) can run directly:
```
apptainer exec --cleanenv --env JAX_PLATFORMS=cpu $SIF /opt/venv/bin/python scripts/modsel/postprocess.py runs/modsel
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
