#!/usr/bin/env bash
# Sync this repository to Della, including .git (so Della sees the exact commit and
# whether the tree is clean). Run artifacts and caches are not sent.
# --delete removes remote files that are absent here, except excluded paths: remote
# artifacts/, caches, *.egg-info and Slurm logs stay.
#
# Usage: scripts/della_sync.sh [--with-pilot] [--dry-run]
#   --with-pilot  also sync artifacts/pilot (freeze on Della needs the pilot run)
#   --dry-run     show the transfer without changing anything
# SEDIMENT_REMOTE overrides the target (default della:/scratch/gpfs/JORDANAT/caleb/sediment).
set -euo pipefail

REMOTE="${SEDIMENT_REMOTE:-della:/scratch/gpfs/JORDANAT/caleb/sediment}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

with_pilot=0
rsync_opts=(-az)
for arg in "$@"; do
  case "$arg" in
    --with-pilot) with_pilot=1 ;;
    --dry-run) rsync_opts+=(--dry-run --itemize-changes) ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

rsync "${rsync_opts[@]}" --delete \
  --exclude '/artifacts/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '*.egg-info' \
  --exclude 'slurm-*.out' \
  --exclude 'slurm-*.err' \
  --exclude '/.venv/' \
  --exclude '/build/' \
  --exclude '/dist/' \
  --exclude '.DS_Store' \
  "$ROOT/" "$REMOTE/"

if [[ "$with_pilot" -eq 1 ]]; then
  if [[ ! -f "$ROOT/artifacts/pilot/metadata.json" ]]; then
    echo "artifacts/pilot has no metadata.json; run the pilot first" >&2
    exit 1
  fi
  # --relative recreates artifacts/pilot under the remote root.
  (cd "$ROOT" && rsync "${rsync_opts[@]}" --relative artifacts/pilot "$REMOTE/")
fi
