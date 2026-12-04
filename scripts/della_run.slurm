#!/bin/bash
# Run one sediment CLI command on Della.
#
# Usage: sbatch scripts/della_run.slurm <command> [arguments...]
#   sbatch scripts/della_run.slurm run --config configs/pilot.yaml --out artifacts/pilot --device cpu --threads 1
# GPU (A100): request the GPU; Slurm picks the partition (Della rejects an explicit gpu or
# gputest partition, and jobs of 1 hour or less go to the gputest queue):
#   sbatch --gres=gpu:1 --constraint=a100 scripts/della_run.slurm run ... --device cuda
# CPU node type: --constraint=icelake (default) or --constraint=genoa. Keep one node type
# for manifest, freeze, the confirmatory run and the report (single-platform rule).
#SBATCH --job-name=sediment
#SBATCH --account=jordanat
#SBATCH --constraint=icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

REPO=/scratch/gpfs/JORDANAT/caleb/sediment
PYTHON=/scratch/gpfs/JORDANAT/caleb/.conda/envs/continuum/bin/python

if [[ "$#" -eq 0 ]]; then
  echo "usage: sbatch scripts/della_run.slurm <command> [arguments...]" >&2
  exit 2
fi

cd "$REPO"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"

# Writable caches, independent of cache paths set by the login profile
# (torch creates the inductor cache directory when it builds an optimizer).
CACHE_ROOT=/scratch/gpfs/JORDANAT/caleb/.cache/sediment
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"

# Install once on the login node via:
#   $PYTHON -m pip install --no-build-isolation --no-deps -e $REPO
# Avoid concurrent `pip install -e` inside Slurm compute jobs.
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "host $(hostname); commit $(git rev-parse HEAD 2>/dev/null || echo unknown); $(git status --porcelain | wc -l) changed paths"
srun "$PYTHON" -m sediment.cli "$@"
