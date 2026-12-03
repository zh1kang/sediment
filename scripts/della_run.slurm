#!/bin/bash
# Run one sediment CLI command on Della.
#
# Usage: sbatch scripts/della_run.slurm <command> [arguments...]
#   sbatch scripts/della_run.slurm run --config configs/pilot.yaml --out artifacts/pilot --device cpu --threads 1
# GPU (A100): override the partition on the command line:
#   sbatch --partition=gpu --gres=gpu:a100:1 --constraint=a100 scripts/della_run.slurm run ... --device cuda
# CPU node type: --constraint=icelake (default) or --constraint=genoa. Keep one node type
# for manifest, freeze, the confirmatory run and the report (single-platform rule).
#SBATCH --job-name=sediment
#SBATCH --account=jordanat
#SBATCH --partition=cpu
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

# Install once on the login node via:
#   $PYTHON -m pip install --no-build-isolation --no-deps -e $REPO
# Avoid concurrent `pip install -e` inside Slurm compute jobs.
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "host $(hostname); commit $(git rev-parse HEAD 2>/dev/null || echo unknown); $(git status --porcelain | wc -l) changed paths"
srun "$PYTHON" -m sediment.cli "$@"
