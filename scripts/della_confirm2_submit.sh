#!/bin/bash
# Submits every stage of the protocol 2.0.0 confirmatory run on Della, chained with
# afterok, and records the job ids in artifacts/confirm2/jobs.json. Run from the
# repository root on the registered, committed and timestamped commit with a clean tree
# (freeze refuses a dirty tree). Unit counts follow configs/confirm2.yaml: tune 81
# (9 environments x 9 chunks), train 112 (14 arms x 8 seeds), eval-rules 9, eval-learned
# 88 (11 roles x 8 seeds). Time limits stay above one hour: shorter jobs fall into the
# Della test QOS, which runs two jobs per user.
set -euo pipefail
S=scripts/della_confirm2.slurm
test -z "$(git status --porcelain)" || { echo "the git tree is not clean" >&2; exit 1; }
test ! -e artifacts/confirm2/protocol.json || { echo "artifacts/confirm2/protocol.json exists" >&2; exit 1; }
mkdir -p /scratch/gpfs/JORDANAT/caleb/logs/sediment-confirm2 artifacts/confirm2
freeze=$(sbatch --parsable --time=02:00:00 "$S" freeze)
tune=$(sbatch --parsable --dependency=afterok:"$freeze" --array=0-80 --time=03:00:00 "$S" tune)
train=$(sbatch --parsable --dependency=afterok:"$freeze" --array=0-111 --time=04:00:00 "$S" train)
select=$(sbatch --parsable --dependency=afterok:"$tune":"$train" --mem=16G --time=02:00:00 "$S" select)
rules=$(sbatch --parsable --dependency=afterok:"$select" --array=0-8 --time=03:00:00 "$S" eval-rules)
learned=$(sbatch --parsable --dependency=afterok:"$select" --array=0-87 --time=02:00:00 "$S" eval-learned)
report=$(sbatch --parsable --dependency=afterok:"$rules":"$learned" --mem=16G --time=02:00:00 "$S" report)
cat > artifacts/confirm2/jobs.json <<JSON
{"freeze": "$freeze", "tune": "$tune", "train": "$train", "select": "$select", "eval_rules": "$rules", "eval_learned": "$learned", "report": "$report"}
JSON
cat artifacts/confirm2/jobs.json
