#!/bin/bash
# Protocol 2.0.0 confirmatory run on Della: one stage unit per array task, one CPU,
# one torch thread (the thread count is part of the frozen platform fingerprint).
#
# Usage (from the repository root on Della; scripts/della_confirm2_submit.sh submits
# every stage with its dependencies):
#   sbatch scripts/della_confirm2.slurm freeze
#   sbatch --array=0-80 scripts/della_confirm2.slurm tune
#   sbatch --array=0-111 scripts/della_confirm2.slurm train
#   sbatch scripts/della_confirm2.slurm select
#   sbatch --array=0-8 scripts/della_confirm2.slurm eval-rules
#   sbatch --array=0-87 scripts/della_confirm2.slurm eval-learned
#   sbatch scripts/della_confirm2.slurm report
# Logs go to $LOG_DIR (outside the git tree); the submit script creates it.
#SBATCH --job-name=sediment-confirm2
#SBATCH --account=jordanat
#SBATCH --constraint=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/gpfs/JORDANAT/caleb/logs/sediment-confirm2/%x-%A_%a.out
set -euo pipefail

REPO=/scratch/gpfs/JORDANAT/caleb/sediment
PYTHON=/scratch/gpfs/JORDANAT/caleb/.conda/envs/continuum/bin/python
CONFIG=configs/confirm2.yaml
RUN=artifacts/confirm2
REPORT=artifacts/confirm2_report

cd "$REPO"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
CACHE_ROOT=/scratch/gpfs/JORDANAT/caleb/.cache/sediment
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

stage=${1:?usage: della_confirm2.slurm freeze|tune|train|select|eval-rules|eval-learned|report}
echo "host $(hostname); commit $(git rev-parse HEAD); $(git status --porcelain | wc -l) changed paths; stage $stage; task ${SLURM_ARRAY_TASK_ID:-none}"
cli=("$PYTHON" -m sediment.cli)
case "$stage" in
  freeze)
    mkdir -p "$RUN"
    srun "${cli[@]}" freeze --threads 1 --config "$CONFIG" --out "$RUN/protocol.json" ;;
  tune|train|select|eval-rules|eval-learned)
    index=()
    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
      index=(--index "$SLURM_ARRAY_TASK_ID")
    fi
    srun "${cli[@]}" run --threads 1 --config "$CONFIG" --device cpu --protocol "$RUN/protocol.json" --out "$RUN" \
      --stage "$stage" "${index[@]}" ;;
  report)
    srun "${cli[@]}" report --threads 1 --input "$RUN" --out "$REPORT" ;;
  *)
    echo "unknown stage $stage" >&2; exit 2 ;;
esac
