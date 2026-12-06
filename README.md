# sediment

**Learned Memory Consolidation Under Long-Horizon Distribution Shifts**

`sediment` is a standalone, preregistered PyTorch study investigating **when** a bounded recurrent fast-weight memory should consolidate transient observations into a persistent memory bank. Given an online stream of key–value observations where keys experience both temporary overrides ($1\text{–}8$ observations before reverting) and permanent shifts, a tiny learned controller (~289–354 parameters) gates writes between a fast delta-rule associative bank $F$ and a slow delta-rule associative bank $S$ (8,448 bytes/stream total state) — trained on short horizons ($\le 512$ scored events) and evaluated zero-shot out to **16,384 events** ($32\times$ longer) with frozen weights.

- **Specification**: [`research.md`](research.md) (immutable protocol `1.0.0`) · [`FINAL_PLAN.md`](FINAL_PLAN.md) · [`related_work.md`](related_work.md)
- **Preregistered Amendments**: [`amendments/1.1.0.md`](amendments/1.1.0.md) (tag `protocol-1.1.0`) · [`amendments/2.0.0.md`](amendments/2.0.0.md) (tag `protocol-2.0.0`)
- **Full Confirmatory Reports**: [`results/protocol-1.1.0/report.md`](results/protocol-1.1.0/report.md) · [`results/protocol-2.0.0/report.md`](results/protocol-2.0.0/report.md)

---

## Headline Results

All confirmatory endpoints measure **episode-macro stable-query accuracy over the final quarter of held-out 16,384-event streams** (events `12,288..16,383`), paired with 95% two-way bootstrap confidence intervals (`training seed × episode`, 5,000 draws) under cryptographically sealed validation selections created prior to test-stream generation.

### 1. Protocol 1.1.0 — Long-Horizon Extrapolation & Two-Path Consolidation (`H1 Supported`)
At the default load ($K=32$ keys in $d_k=64$ dimensions, 5 seeds × 64 test streams), two-path learned consolidation (`sediment_twopath`, 354 parameters) extrapolates cleanly from $\le 512$-event training to 16,384-event streams:

| Comparison (`A − B`, 16,384-event final quarter) | Estimate [95% CI] | Verdict |
|---|---|---|
| **H1 (Primary)**: `sediment_twopath` vs. best long-val principal (`dual_novelty`) | **+2.75 pp [+2.15, +3.36]** | **Supported** ($\ge +2.0\text{ pp}$, CI $> 0$) |
| **H1-orig**: original `sediment` vs. 512-val principal (`dual_fixed`, $c=0.03$) | **+8.60 pp [+7.81, +9.34]** | **Supported** |
| **H1-rule**: `sediment_twopath` vs. tuned two-path hand rule (`dual_twopath_rule`, $h=9$) | **+1.75 pp [+1.11, +2.39]** | Positive (descriptive) |
| **H3-mix**: `sediment_twopath` vs. current-only write ablation (`nomix`, $a=0$) | **+5.75 pp [+5.28, +6.24]** | **Supported** |
| **H4**: Advantage across horizons (`4,096` final Q: `+2.29 pp`; `16,384` Q2/Q3/Q4 all $> 0$) | **+2.75 pp [+2.15, +3.36]** | **Supported** |

![Horizon extrapolation across 512 to 16,384 events](results/protocol-1.1.0/figures/fig1_horizon_curves.png)

---

### 2. Protocol 2.0.0 — Stress Test Across Memory Loads vs. 860 Per-Load Tuned Hand Rules (`H1 Not Supported` on 2 pp bar; consistent positive gain at $K/d_k \le 1$)

Protocol 2.0.0 tested a much stricter question across 8 fresh seeds and 9 load environments ($K/d_k \in \{0.25, 0.5, 1.0, 2.0\}$ at $d_k \in \{64, 128\}$): can **one** frozen gate $M$ (`sediment_denoised_notrace`, trained *only* at $K=32, d_k=64$) beat an adversarial pool of **860 hand-rule configurations across 9 rule families**, where the comparator $R^*(L)$ is **re-tuned separately on validation streams at every load $L$**?

| Load Cell | $K$ | $d_k$ | $K/d_k$ | Learned Gate $M$ (%) | Per-Load Tuned $R^*(L)$ (%) | $M - R^*(L)$ (pp, 95% CI) | $M -$ Load-Blind Rule (pp) |
|---|---:|---:|---:|---:|---:|---|---|
| `load_k16_d64` | 16 | 64 | 0.25 | **85.81** | 85.16 | **+0.65** [+0.40, +0.90] | **+0.92** [+0.66, +1.19] |
| `load_k32_d128` | 32 | 128 | 0.25 | **85.54** | 84.84 | **+0.70** [+0.45, +0.96] | **+1.19** [+0.92, +1.46] |
| `id` *(H1b, normal)* | 32 | 64 | 0.50 | **84.11** | 82.53 | **+1.58** [+1.27, +1.89] *(pass)* | **+1.34** [+1.08, +1.61] |
| `load_k32_d64` | 32 | 64 | 0.50 | **84.32** | 83.07 | **+1.25** [+0.90, +1.61] | **+1.25** [+0.90, +1.61] |
| `load_k64_d128` | 64 | 128 | 0.50 | **84.44** | 83.48 | **+0.96** [+0.67, +1.24] | **+0.93** [+0.64, +1.22] |
| `load_k64_d64` *(H1a, unit)* | 64 | 64 | 1.00 | **74.52** | 73.14 | **+1.38** [+0.91, +1.84] *(fail <2 pp)* | **+6.83** [+6.38, +7.31] |
| `load_k128_d128` *(unit rep.)* | 128 | 128 | 1.00 | **74.82** | 73.03 | **+1.79** [+1.17, +2.38] | **+6.10** [+5.52, +6.69] |
| `load_k128_d64` *(overfull)* | 128 | 64 | 2.00 | 49.31 | **63.91** | **−14.61** [−15.50, −13.75] | +9.45 [+8.63, +10.20] |
| `load_k256_d128` *(overfull)* | 256 | 128 | 2.00 | 50.42 | **64.21** | **−13.79** [−14.82, −12.73] | +9.28 [+8.35, +10.12] |

![Accuracy across memory loads](results/protocol-2.0.0/figures/fig1_load_sweep.png)
![Delta per load with 95% confidence intervals](results/protocol-2.0.0/figures/fig2_delta_per_load.png)

### Key Scientific Takeaways

1. **Consistent zero-shot gain up to unit load ($K \le d_k$), below the 2 pp practical threshold under single-load training**:
   - A single gate trained at $K/d_k = 0.5$ outperformed all 860 per-load re-tuned hand rules in **all 7 cells with $K/d_k \le 1$** (`+0.65` to `+1.79 pp`, every 95% CI strictly $> 0$), and beat the best single load-blind hand rule by **+6.10 to +6.83 pp** at unit load.
   - However, because `+1.38 pp` at `load_k64_d64` fell short of the preregistered `+2.0 pp` effect threshold (shrinking from `+2.46 pp` in development), the registered intersection-union **H1 of 2.0.0 is not supported**.
2. **Associative key interference is the primary bottleneck**:
   - Replacing random unit vectors with **orthogonal keys** at unit load ($K = d_k$) expands the learned gate's margin from `+1.38/+1.79 pp` to **+8.28 pp [+7.87, +8.67]** ($d_k=64$) and **+12.22 pp [+11.62, +12.80]** ($d_k=128$).
3. **Why multi-load training (`loadmix`) closed the gap**:
   - In our preregistered `loadmix` control (same architecture and 2,048-step budget, sampling $K \in \{16, 32, 64, 128\}$ per training batch instead of fixing $K=32$), accuracy jumped **+1.64 pp [+1.30, +2.00]** above $M$ at `load_k64_d64` (**~+3.02 pp** above $R^*(L)$) and **+1.40 pp [+0.99, +1.85]** above $M$ at `load_k128_d128` (**~+3.19 pp** above $R^*(L)$). Because `loadmix` was registered as a secondary control, this remains a hypothesis for future confirmation rather than a confirmed H1 claim.
4. **Architectural mechanisms that mattered**:
   - **Deferred previous-value write (`twopath` mix)**: When a key transitions $A \to B \to C$, observing $C$ proves $B$ was not a temporary override reverting to $A$. Allowing the gate to write a learned convex combination $(1 - a)v + a\,\text{cleanup}(f_{\text{old}})$ into $S$ contributed **+5.74 pp** on `id` and **+1.93 to +2.56 pp** over no-mix and fixed-mix ablations across loads.
   - **Mature-state burn-in training (`burnin_steps`)**: Running a 2,048-event unscored burn-in before each 512-event TBPTT segment improved long-horizon accuracy by **+4.38 to +5.80 pp** over short-stream-only TBPTT.
   - **Structured inductive bias**: A generic learned two-bank memory (`generic_twobank`) underperformed by **−2.79 to −7.55 pp**.
5. **Hard scope boundaries & failure modes**:
   - **Overcapacity ($K/d_k = 2$)**: When storing twice as many random keys as vector dimensions, cross-talk corrupts fast reads and decisive consolidation loses by **−13.8 to −14.6 pp** to small-step novelty averaging (`dual_novelty`, $g_{\text{hi}}=0.10, g_{\text{lo}}=0.005$).
   - **Symbolic lookup vs. distributed fast weights**: When exact key IDs are available, a 416-byte exact per-key table (`table_refute`, **~86.8–87.4%**) and exact causal Bayesian filter (`bayes_known_smoothed`, **~86.7–87.5%**) dominate at every load. Learned consolidation is strictly a mechanism for **fixed-dimension distributed associative fast weights** where discrete key tables do not apply.

![Orthogonal vs random key interaction](results/protocol-2.0.0/figures/fig3_orthogonal_keys.png)

---

## Architecture Overview

For batch size $B$, value alphabet $V=16$, and unit-norm key dimension $d_k=64$:

- **Recurrent State** (`8,448` bytes/stream in `float32`):
  - Fast associative bank $F \in \mathbb{R}^{B \times V \times d_k}$ updated via exact delta rule ($\alpha=1, \beta=1$) on every `OBSERVE(k, v)`.
  - Slow associative bank $S \in \mathbb{R}^{B \times V \times d_k}$ updated selectively via learned consolidation gate $(g, a)$:
    $$S' = S + g \left((1 - a)\,v + a\,\tilde{f}_{\text{old}} - S k\right) k^\top$$
  - Bounded key-addressed evidence trace $E \in \mathbb{R}^{B \times 1 \times d_k}$ (allocated identically across matched-state comparators).
- **Strict Causality & Information Firewall**:
  - Neural models receive only public `(kind, key_vector, value)` tensors; private latent modes, durations, timestamps, and key IDs are structurally excluded at the collator and model boundary (enforced by runtime assertions and 400+ tests).
  - Queries (`QUERY_CURRENT` reading $\tau F k$, `QUERY_STABLE` reading $\tau S k$, $\tau=8.0$) never mutate recurrent state.

```text
sediment/
  config.py             typed configuration, schema validation, canonical SHA-256
  rng.py                BLAKE2b deterministic seed derivation across disjoint split namespaces
  data/                 event schema, streaming simulator, diagnostic suites, hashed manifests
  models/               delta primitive, evidence trace, two-path & denoised gates, 9 rule families, exact Bayes filter
  train.py              truncated BPTT & burn-in trainers, AdamW, batch-boundary resume
  evaluate.py           single-pass prefix evaluation, diagnostic suites, sealed selection gate
  metrics.py            float64 exact numerator/denominator accumulators, strata, delay censoring, leak checks
  statistics.py         two-way paired bootstrap (seed × episode, 5,000 draws) & hypothesis evaluators
  pipeline.py           orchestrated 1.x pipeline (`tune`, `train`, `select`, `eval`, `freeze`)
  protocol2/            protocol 2.0.0 multi-load stages, 860-rule pool, verification & reporting
  report.py             reconstructs tables, JSON summaries, and matplotlib figures strictly from raw artifacts
  cli.py                unified CLI (`sediment` / `python -m sediment.cli`)
```

---

## Installation & Quickstart

Requires Python `>= 3.11` (CPU-only supported for all tests and verification; no GPU required).

```bash
pip install -e '.[dev]'

# Run analytical verification checks + smoke train/eval cycle
python -m sediment.cli verify --config configs/smoke.yaml

# Run full unit, causality, gradcheck, Bayesian brute-force & e2e test suite
pytest -q
```

### Reproducing Runs via CLI

```bash
# Smoke / Pilot / Protocol 1.1.0 workflow
python -m sediment.cli profile  --config configs/pilot.yaml --device cpu --threads 1
python -m sediment.cli run      --config configs/pilot.yaml --out artifacts/pilot --device cpu --threads 1
python -m sediment.cli report   --input artifacts/pilot --out artifacts/pilot/report

# Protocol 1.1.0 confirmatory workflow (tag: protocol-1.1.0)
python -m sediment.cli freeze   --config configs/confirm.yaml --pilot artifacts/pilot-1.1.0 --out artifacts/confirm/protocol.json
python -m sediment.cli run      --config configs/confirm.yaml --protocol artifacts/confirm/protocol.json --out artifacts/confirm --threads 1
python -m sediment.cli report   --input artifacts/confirm --out artifacts/confirm/report

# Protocol 2.0.0 confirmatory workflow (tag: protocol-2.0.0)
python -m sediment.cli freeze   --config configs/confirm2.yaml --out artifacts/confirm2/protocol.json --threads 1
python -m sediment.cli run      --config configs/confirm2.yaml --protocol artifacts/confirm2/protocol.json --out artifacts/confirm2 --stage all --threads 1
python -m sediment.cli report   --input artifacts/confirm2 --out artifacts/confirm2_report
```

### Reproducibility & Anti-Leakage Guarantees
- **Cryptographic pre-test sealing**: `freeze` refuses dirty git trees and locks commit SHA, `research.md` SHA-256, amendment SHA-256, config hash, validation manifest hash, and platform fingerprint. In Protocol 2.0.0, `select` seals `selection.json` (locking all 860-pool rule selections $R^*(L)$ and trained checkpoint hashes) *before* `test_manifest.json` or any test stream is generated.
- **Independent verification**: `report` never runs a model; it recomputes all validation rankings from raw tune/train logs, verifies every episode's public-stream and target SHA-256 hashes across all methods, checks protocol invariants, and renders figures strictly from verified JSONL records.
