#!/bin/bash
# Submits every D3 stage on Della with its dependencies and records the job ids in
# artifacts/dev-2.0.0/d3/jobs.json. Run from the repository root after `d3.py plan`.
# Time limits stay above one hour: shorter jobs fall into the Della ``test`` QOS, which
# runs two jobs per user.
set -euo pipefail
S=scripts/dev2/d3.slurm
mkdir -p /scratch/gpfs/JORDANAT/caleb/logs/sediment-d3
test -f artifacts/dev-2.0.0/d3/plan.sha256
tune=$(sbatch --parsable --array=0-44 --time=01:30:00 "$S" tune)
train=$(sbatch --parsable --array=0-23 --time=03:00:00 "$S" train)
reuse=$(sbatch --parsable --array=0-7 --time=01:30:00 "$S" eval-learned --set reuse)
select=$(sbatch --parsable --dependency=afterok:"$tune" --time=01:05:00 "$S" select)
rules=$(sbatch --parsable --dependency=afterok:"$select" --array=0-8 --time=01:30:00 "$S" eval-rules)
new=$(sbatch --parsable --dependency=aftercorr:"$train" --array=0-23 --time=01:30:00 "$S" eval-learned --set new)
cat > artifacts/dev-2.0.0/d3/jobs.json <<JSON
{"tune": "$tune", "train": "$train", "eval_reuse": "$reuse", "select": "$select", "eval_rules": "$rules", "eval_new": "$new"}
JSON
cat artifacts/dev-2.0.0/d3/jobs.json
