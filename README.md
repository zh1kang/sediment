# sediment

Learned memory consolidation under long-horizon distribution shifts.

`sediment` is a standalone PyTorch reference implementation of a bounded recurrent memory.
A fast delta-rule bank `F`, a slow delta-rule bank `S`, a bounded evidence trace `E`, and a small learned gate (289 parameters) decide when an observation is consolidated into `S`.
The repository trains and evaluates this model against matched-memory, single-bank, symbolic and Bayesian baselines on deterministic synthetic key-value streams.

The specification is [research.md](research.md) (immutable).
The implementation plan is [FINAL_PLAN.md](FINAL_PLAN.md).
Context from the literature is in [related_work.md](related_work.md).

## Installation

Python 3.11 or later.

```bash
pip install -e '.[dev]'
```

This installs `torch`, `numpy`, `pyyaml`, `matplotlib`, `pytest`, and the console script `sediment` (the same as `python -m sediment.cli`).
A GPU is not required.
All tests run on CPU.

## Usage

```bash
python -m sediment.cli verify --config configs/smoke.yaml
pytest -q
python -m sediment.cli profile --config configs/pilot.yaml --device auto
python -m sediment.cli manifest --config configs/pilot.yaml --split pilot_eval --out artifacts/manifests/pilot.json
python -m sediment.cli train --config configs/pilot.yaml --model sediment --seed 11 --out artifacts/pilot/sediment/11
python -m sediment.cli tune --config configs/pilot.yaml --out artifacts/pilot/baselines
python -m sediment.cli run --config configs/pilot.yaml --out artifacts/pilot
python -m sediment.cli report --input artifacts/pilot --out artifacts/pilot/report
python -m sediment.cli report --input artifacts/pilot-1.1.0 --out artifacts/pilot-1.1.0/report  # must exist before freeze
python -m sediment.cli freeze --config configs/confirm.yaml --pilot artifacts/pilot-1.1.0 --out artifacts/confirm/protocol.json
python -m sediment.cli run --config configs/confirm.yaml --protocol artifacts/confirm/protocol.json --out artifacts/confirm
python -m sediment.cli report --input artifacts/confirm --out artifacts/confirm/report
```

| command | what it does |
|---|---|
| `verify` | Analytical checks (delta write, orthogonal interference, evidence trace, Bayesian brute force, prefix consistency, causality) and a tiny training and evaluation cycle. |
| `profile` | Measures generator, forward and BPTT throughput and memory, then projects the cost of the full run against the budget cap. `--out` writes `resources.json`. |
| `manifest` | Writes a deterministic, immutable split manifest with public-stream and target hashes. `--split` takes `all`, a section name (`test`, `ood/<env>`, `diagnostic/<suite>`) or a split namespace. |
| `train` | Trains one learned model. It resumes at batch boundaries. `--lr` is a recorded learning-rate override for validation-only sensitivity studies. |
| `tune` | Scores every deterministic baseline grid on validation and writes the sealed `tuning.json`. |
| `run` | Budget check, manifest, training of every learned method and seed, tuning, sealed validation selection, then every evaluation unit. It resumes and never overwrites completed artifacts. |
| `freeze` | Writes the sealed confirmatory `protocol.json` and the confirm manifest before any confirmatory test access. |
| `report` | Rebuilds `report.md`, `summary.json` and eight figures from the raw artifacts only. It never trains, tunes or evaluates a model. |

Flags that research.md 11 does not list:

- `--log-level` (all commands).
- `--threads N` (commands that compute) sets `torch.set_num_threads`. CPU core-hours are wall time multiplied by this count. On CPU, `--threads 1` is usually best: the per-event recurrence does not speed up with more threads.
- `run --override-cap` runs although the projected cost exceeds the cap. The override is recorded in `metadata.json`.
- `run --skip-ood` and `run --skip-diagnostics` leave those conditions unexecuted. The report lists them as not executed.
- `freeze --allow-dirty` freezes from a dirty git tree. Use it only for non-confirmatory checks.

Exit codes: 0 success, 1 verification failure, 2 run finished with recorded failures or skipped units, 3 refused (budget cap, protocol, selection gate, manifest, immutable artifact, or report integrity check).

### Protocol 2.0.0

`configs/confirm2.yaml` names `amendments/2.0.0.md`.
For this configuration, `freeze`, `run` and `report` use `sediment/protocol2`; the other commands refuse it.

```bash
python -m sediment.cli freeze --config configs/confirm2.yaml --out artifacts/confirm2/protocol.json --threads 1
python -m sediment.cli run --config configs/confirm2.yaml --protocol artifacts/confirm2/protocol.json --out artifacts/confirm2 --stage tune --index 0 --threads 1
python -m sediment.cli report --input artifacts/confirm2 --out artifacts/confirm2_report
```

- `freeze` takes no `--pilot`. It writes `validation_manifest.json` beside `protocol.json`.
- `run --stage` takes `tune`, `train`, `select`, `eval-rules`, `eval-learned` or `all` (the default); `--index` runs one unit of the stage. The stages run on CPU only.
- `select` seals `selection.json` (the re-tuned rules R*(L), the load-blind rule, the learned choices and the checkpoint hashes) and only then writes `test_manifest.json`.
- `select` refuses to seal a selection when `test_manifest.json` or any evaluation output exists.
  It prints `selection_sha256`; the owner may timestamp this hash publicly before the `eval-rules` and `eval-learned` stages.
- A training unit with a non-finite loss, gradient or validation score writes `failed.json` and is not retried; the amendment (sections 3.2 and 6.1) gives how the report treats it.
- The H1 claim compares M with the best of the registered 860-configuration pool of nine hand-rule families, not with every possible in-memory rule.
- `report` detects a 2.0.0 run from its `config.resolved.yaml`.

## Configurations

| config | purpose | evaluation split | budget cap |
|---|---|---|---|
| `configs/smoke.yaml` | fast CPU plumbing check of every stage | `pilot_eval` | 0.5 CPU core-hours |
| `configs/pilot.yaml` | exploratory pilot, 2 seeds | `pilot_eval` | 3 GPU-hours or 6 CPU core-hours |
| `configs/confirm.yaml` | confirmatory run, 5 seeds, needs `protocol.json` | `confirm_test` | 12 GPU-hours or 48 CPU core-hours |
| `configs/confirm2.yaml` | protocol 2.0.0 confirmatory run, 8 seeds, 9 load environments | `v2_confirm_test` | 237 CPU core-hours |

Environments are in `configs/environments.yaml` (ID, orthogonal keys, and six OOD shifts).

## Architecture

```text
sediment/
  config.py           typed configuration, strict validation, canonical SHA-256
  rng.py              deterministic seed derivation per split, environment and episode
  data/               event schema, generator, diagnostic schedules, manifests
  models/             delta primitive, evidence trace, gates, dual-bank memory, baselines, Bayesian filter
  train.py            truncated BPTT, AdamW, checkpoints, resume, validation selection of best.pt
  evaluate.py         single-pass evaluation of natural streams and of the paired-prefix,
                      targeted and idle-gap suites; selection gate; failure records
  metrics.py          exact numerators and denominators, strata, calibration, delay, leak checks
  statistics.py       two-way paired bootstrap (seed x episode, 5,000 draws) and decision rules
  pipeline.py         run directories, tuning, evaluation plan, `run` and `freeze`
  protocol2/          protocol 2.0.0: configuration, design, decision rules, freeze, run stages, report
  profile.py          measured throughput and memory; projected cost against the cap
  report.py           integrity checks, H1 to H4 statistics, figures, report.md, summary.json
  verify.py           checks behind `verify`
  cli.py              command-line interface
```

Run directory (FINAL_PLAN.md 7.3):

```text
artifacts/<run>/
  config.resolved.yaml  manifest.json  metadata.json  protocol.json (confirm only)
  selection.json  resources.json  failures.jsonl (only if a failure occurred)
  baselines/tuning.json
  models/<method>/<config>/seed_<seed>/{checkpoints/{initial,best,final}.pt, train_metrics.jsonl, validation_metrics.jsonl, .done}
  eval_episode_metrics.jsonl  eval_stratum_metrics.jsonl  gate_summary.jsonl  eval_progress.jsonl
  report/{report.md, summary.json, figures/fig1..fig8.png}
```

Every metric record carries the research.md 12 fields: schema version, run ID, method and config ID, seed, split, environment, episode ID, horizon, window bounds, stratum, metric name, numerator, denominator, value and stream hash.
Targeted-suite delay records also carry censoring status, probe count, burst length, distractor count and branch.

## Reproducibility

- Every episode comes from a seed derived from the master seed, the split namespace, the environment and the episode index. Training, validation, evaluation, OOD and diagnostic splits never share a namespace or a derived seed.
- `manifest.json` stores the SHA-256 of the public event bytes and of the private targets of every evaluated stream, and a platform fingerprint. `run` regenerates the streams and stops on any mismatch.
- Every metric record stores the stream hash. `report` checks that every method saw identical streams and that the hashes match the manifest.
- Deterministic baselines and the principal comparator are selected on validation only. `selection.json` is sealed before any test access. Protected splits (`confirm_test`, `confirm_ood_*`, `diagnostic_confirm`) need a sealed `protocol.json` and a linked `selection.json`.
- `freeze` refuses a dirty git tree and records the commit, the research.md hash, the configuration hash, the confirm manifest hash, the platform fingerprint (including the CPU model), the thresholds, the statistics seed and the method roster. `run --protocol` checks all of them again.
- `report` uses the frozen thresholds and bootstrap settings and checks the protocol against the current state. On any mismatch it marks the run as not confirmatory and names the mismatched fields.
- Training on CPU is deterministic: two runs with the same seed and configuration give identical checkpoints and metrics (tested).
- Run the manifest, freeze, confirmatory run and report on one platform with pinned package versions. Linear-algebra and RNG internals can differ across platforms.

## Della

The repository lives at `/scratch/gpfs/JORDANAT/caleb/sediment`.
The Python environment is `/scratch/gpfs/JORDANAT/caleb/.conda/envs/continuum`.

```bash
scripts/della_sync.sh                 # rsync the repository, including .git, without artifacts
scripts/della_sync.sh --with-pilot    # also sync artifacts/pilot (needed to freeze on Della from a local pilot)
scripts/della_sync.sh --dry-run       # show what would be sent
```

On Della, submit any CLI command through the Slurm wrapper.
It puts the repository on `PYTHONPATH` and runs `python -m sediment.cli` with the given arguments; it installs nothing.

```bash
sbatch scripts/della_run.slurm profile --config configs/pilot.yaml --device cpu --threads 1
sbatch scripts/della_run.slurm run --config configs/pilot.yaml --out artifacts/pilot --device cpu --threads 1
sbatch --gres=gpu:1 --constraint=a100 scripts/della_run.slurm run --config configs/pilot.yaml --out artifacts/pilot --device cuda
```

The default job is a CPU job with `--constraint=icelake`, 1 CPU, 32 GB and 8 hours.
For a GPU job, request the GPU and do not name a partition: Della rejects an explicit `gpu` or `gputest` partition and picks it from the request.
Use `--constraint=genoa` for the other CPU node type, but keep one constraint for the manifest, freeze, confirmatory run and report.
`run` resumes after a time limit; submit the same command again.

Protocol 2.0.0 runs on `genoa` with one CPU per unit.
`scripts/della_confirm2_submit.sh` submits freeze, tune, train, select, eval-rules, eval-learned and report as one chain (`afterok`) of `scripts/della_confirm2.slurm` jobs.
Run it only on the registered, committed commit with a clean tree.

## Scope and limitations

- This is a controlled study of online adaptation in recurrent fast weights on synthetic streams. It is not continual pretraining of a foundation model, lifelong retention of arbitrary knowledge, or learning across independent sessions.
- Limitations (research.md 12): synthetic supervision and explicit current/stable query types; fixed key/value representations; known stationary training hazards; approximate associative interference; bounded evidence trace; truncated BPTT; no empirical validation on natural-language foundation models or full-weight continual learning.
- A two-memory architecture with delta-rule writes is not a new contribution. The study characterizes when learned consolidation helps.
- H1 is the single primary hypothesis test. H2 to H4 and the OOD conditions are secondary. A well-verified null result is a valid outcome.
- The pilot is exploratory. Only a run with a frozen protocol on `confirm_test` is confirmatory.
