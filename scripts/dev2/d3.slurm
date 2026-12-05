#!/bin/bash
# Development stage D3 of protocol 2.0.0 on Della: one unit per array task, one CPU.
#
# Usage (from the repository root on Della; scripts/dev2/d3_submit.sh submits every stage):
#   sbatch --array=0-44 scripts/dev2/d3.slurm tune
#   sbatch --array=0-23 scripts/dev2/d3.slurm train
#   sbatch --dependency=afterok:<tune> scripts/dev2/d3.slurm select
#   sbatch --dependency=afterok:<select> --array=0-8 scripts/dev2/d3.slurm eval-rules
#   sbatch --dependency=aftercorr:<train> --array=0-23 scripts/dev2/d3.slurm eval-learned --set new
#   sbatch --array=0-7 scripts/dev2/d3.slurm eval-learned --set reuse
# Logs go to $LOG_DIR (outside the git tree); create it before the first submission.
#SBATCH --job-name=sediment-d3
#SBATCH --account=jordanat
#SBATCH --constraint=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/logs/sediment-d3/%x-%A_%a.out
set -euo pipefail

REPO=/scratch/gpfs/JORDANAT/caleb/sediment
PYTHON=/scratch/gpfs/JORDANAT/caleb/.conda/envs/continuum/bin/python

cd "$REPO"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
CACHE_ROOT=/scratch/gpfs/JORDANAT/caleb/.cache/sediment
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

index=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  index=(--index "$SLURM_ARRAY_TASK_ID")
fi
echo "host $(hostname); commit $(git rev-parse HEAD); $(git status --porcelain | wc -l) changed paths; args $* ${index[*]:-}"
srun "$PYTHON" scripts/dev2/d3.py "$@" "${index[@]}"
