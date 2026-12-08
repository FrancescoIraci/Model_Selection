#!/bin/bash
# Run one Python script of this repository inside the container, as a SLURM job.
# JAX uses the GPU if the node has one and the container can drive it, the CPU otherwise.
#
# Submit from the repository root. GPU or CPU is chosen at submission:
#   GPU: sbatch -p gpu_v100 --gpus 1 slurm/job.sh scripts/spna/sampling.py --feathers_path ...
#   CPU: sbatch slurm/job.sh scripts/spna/sampling.py --feathers_path ...
# Resources below are defaults: override them on the command line (e.g. --mem 64G -t 2-00:00:00).
#
# Job arrays: every @TASK@ in the arguments becomes the array index, zero-padded to three
# digits (000, 001, ...), e.g.
#   sbatch --array=0-99 -p gpu_v100 --gpus 1 slurm/job.sh scripts/spna/sampling.py \
#       --feathers_path data/pp/seed_@TASK@ ... --outdir runs/pp/seed_@TASK@
#
# Optional environment variables (export them before sbatch):
#   SIF          container image (default, relative to the repository root:
#                external/epta-dr3-singularity/src/discovery_dr3_upstream_gpu.sif)
#   BIND         folders visible in container (default: /sps/lisaf/firaci)
#   JAX_CUDA_DIR folder with jax-cuda12-plugin installed with pip --target, only for
#                containers whose jaxlib is CPU-only (see README)
#
# The container runs with --cleanenv: the node environment (e.g. a host CUDA in
# LD_LIBRARY_PATH) does not leak in; the variables we need are passed explicitly.
#
#SBATCH --job-name=modsel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_%x_%j.log
#SBATCH --mail-user=firaci@apc.in2p3.fr
#SBATCH --mail-type=END,FAIL

set -eo pipefail

SIF=${SIF:-external/epta-dr3-singularity/src/discovery_dr3_upstream_gpu.sif}
BIND=${BIND:-/sps/lisaf/firaci}
PYTHON=/opt/venv/bin/python

if [ $# -eq 0 ]; then
    echo "usage: sbatch [options] slurm/job.sh SCRIPT.py [script arguments]"
    exit 1
fi

# Job arrays: replace @TASK@ with the zero-padded array index.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    TASK=$(printf "%03d" "${SLURM_ARRAY_TASK_ID}")
    ARGS=()
    for a in "$@"; do ARGS+=("${a//@TASK@/${TASK}}"); done
    set -- "${ARGS[@]}"
fi

cd "${SLURM_SUBMIT_DIR:-.}"

if [ ! -f "${SIF}" ]; then
    echo "error: container not found: ${SIF} (submit from the repository root, or set SIF)"
    exit 1
fi
SIF=$(realpath "${SIF}")

echo "========================================="
echo "job      : ${SLURM_JOB_ID:-local}  on $(hostname)"
echo "start    : $(date)"
echo "workdir  : $(pwd)"
echo "container: ${SIF}"
echo "command  : $*"

# Variables passed into the container (APPTAINERENV_<NAME> becomes <NAME> inside).
# Do not grab the whole GPU memory at start-up.
export APPTAINERENV_XLA_PYTHON_CLIENT_PREALLOCATE=false
# Optional CUDA plugin for CPU-only containers.
if [ -n "${JAX_CUDA_DIR:-}" ]; then
    export APPTAINERENV_PYTHONPATH=${JAX_CUDA_DIR}
fi

run() { apptainer exec --cleanenv --nv --bind "${BIND}" "${SIF}" "${PYTHON}" "$@"; }

# Pick the JAX backend: ask jax, with no platform forced, what it can use here.
# On a node without GPU the CUDA plugin of a GPU image logs an initialisation
# error before falling back to the CPU: harmless.
unset APPTAINERENV_JAX_PLATFORMS
BACKEND=$(run -c 'import jax; print(jax.default_backend())' | tail -1) || BACKEND=unknown
if [ "${BACKEND}" = "gpu" ]; then
    JAX_PLATFORMS=cuda
else
    JAX_PLATFORMS=cpu
fi
export APPTAINERENV_JAX_PLATFORMS=${JAX_PLATFORMS}
echo "backend  : ${JAX_PLATFORMS}  (jax default backend: ${BACKEND})"
echo "========================================="

run "$@"

echo "end      : $(date)"
