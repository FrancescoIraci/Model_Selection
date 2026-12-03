#!/bin/bash
# Run one Python script of this repository inside the container, as a SLURM job.
# JAX uses the GPU if the node has one and the container can drive it, the CPU otherwise.
#
# Submit from the repository root. GPU or CPU is chosen at submission:
#   GPU: sbatch -p gpu_v100 --gpus 1 slurm/job.sh spna/spna_sampling.py --feathers_path ... 
#   CPU: sbatch slurm/job.sh spna/spna_sampling.py --feathers_path ...
# Resources below are defaults: override them on the command line (e.g. --mem 64G -t 2-00:00:00).
#
# Optional environment variables (export them before sbatch):
#   SIF          container image             (default: epta_dr3.sif below)
#   BIND         folders visible in container (default: /sps/lisaf/firaci)
#   JAX_CUDA_DIR folder with jax-cuda12-plugin installed with pip --target, for
#                containers whose jaxlib is CPU-only (see README)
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

SIF=${SIF:-/sps/lisaf/firaci/Model_Selection/epta-dr3-singularity/src/epta_dr3.sif}
BIND=${BIND:-/sps/lisaf/firaci}
PYTHON=/opt/venv/bin/python

if [ $# -eq 0 ]; then
    echo "usage: sbatch [options] slurm/job.sh SCRIPT.py [script arguments]"
    exit 1
fi

cd "${SLURM_SUBMIT_DIR:-.}"

# Do not grab the whole GPU memory at start-up.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Optional CUDA plugin for CPU-only containers (PYTHONPATH inside the container).
if [ -n "${JAX_CUDA_DIR:-}" ]; then
    export APPTAINERENV_PYTHONPATH=${JAX_CUDA_DIR}
fi

run() { apptainer exec --nv --bind "${BIND}" "${SIF}" "${PYTHON}" "$@"; }

# Pick the JAX backend: ask jax (with no platform forced) what it can use here.
BACKEND=$(env -u JAX_PLATFORMS bash -c "$(declare -f run); run -c 'import jax; print(jax.default_backend())'" 2>/dev/null | tail -1)
if [ "${BACKEND}" = "gpu" ]; then
    export JAX_PLATFORMS=cuda
else
    export JAX_PLATFORMS=cpu
fi

echo "========================================="
echo "job      : ${SLURM_JOB_ID:-local}  on $(hostname)"
echo "start    : $(date)"
echo "container: ${SIF}"
echo "backend  : ${JAX_PLATFORMS}  (jax default backend: ${BACKEND:-unknown})"
echo "command  : $*"
echo "========================================="

run "$@"

echo "end      : $(date)"
