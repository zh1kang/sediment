# `sediment` — Final Verified Implementation & Experimental Plan

**Protocol Version**: `1.0.0`  
**Source Specification**: `research.md` (immutable byte-for-byte copy of `sediment.md`)  
**Advisor Audit Status**: **GO** from Claude Fable 5.2 (High) — all B1–B9, M1–M17, and A1–A9 amendments incorporated  
**Local Workspace**: `/Users/caleb/.t3/scratch/2026-12-03-sediment-md-t3-context-v1-73426850`  
**Della Workspace (when offloaded)**: `/scratch/gpfs/JORDANAT/caleb/sediment`  
**Orchestration Roles**:
- **Implementer**: Claude Opus 5.5 (`effort: high`)
- **Scientific & Technical Advisor / Verifier**: Claude Fable 5.2 (`effort: high`)
- **Coordinator**: Parent orchestrator (gating tests, profiling, local/Della execution, cross-checks)

---

## 1. Scientific Objective, Hypotheses & Scope (§1, §9, §13)

Implement and evaluate `sediment`, a bounded recurrent associative memory that learns when to consolidate observations from a fast delta-rule bank (`F`) into a slow delta-rule bank (`S`) using a bounded key-addressed evidence trace (`E`) and a small learned consolidation gate trained end-to-end via supervised truncated BPTT on query prediction losses.

### 1.1 Predeclared Hypotheses & Decision Rules
- **H1 (Primary — single confirmatory hypothesis test)**: On held-out 16,384-event ID streams (`confirm_test`), final-quarter (event indices `12288..16383`, 0-based inclusive) episode-macro-averaged stable-query accuracy of `sediment` exceeds the validation-selected principal simple baseline (selected from `{dual_fixed, dual_surprise, dual_evidence, dual_threshold, dual_trainable_constant}` via frozen selection rule) by **≥ +2.0 percentage points**, with the 95% two-way paired bootstrap CI excluding `0`. H1 is marked **incomplete** if any confirmatory seed is missing. Also report against every individual baseline, best-in-hindsight grid config (exploratory), `dual_instant`, `table_threshold`, and `bayes_known`.
- **H2 (Secondary — Stability–Plasticity)**: In the targeted evaluation suite:
  - **Temporary retention aggregation rule (A7)**: for each cell `(D, distractor_count)` with `D ∈ {1, 2, 4, 8}` and `distractor_count ∈ {0, 8, 32}` (12 cells total), compute per-case fraction of correct stable predictions over probes `1..D`, average over the `128` cases in that cell, then take the **unweighted mean across the 12 cells** (prevents `D=8` from dominating a pooled mean; `D=16` is reported separately as out-of-ID-range burst stress). Must improve by **≥ +2.0 pp** over the primary comparator.
  - **Permanent adaptation delay aggregation rule**: pooled across all permanent branches (all distractor counts `{0, 8, 32}`). Restricted mean delay over the fixed 16-observation window (uncensored sustained delay `d ∈ 1..16`, right-censored capped at `16.0`) must be **≤ 1.0 designated-key observation worse** than the primary comparator. Report full trade-off curves, censoring fractions, and uncertainty.
- **H3 (Secondary — Evidence Mechanism)**: Full `sediment` exceeds the retrained parameter-matched instantaneous-feature control (`dual_instant`, `z[4]=0`) on the primary endpoint with a positive 95% paired CI, supported by `sediment_no_slow_features`, `sediment_reset_trace`, evaluation-only `sediment_shuffle_evidence`, and validation-mean write-matched constant control (`sediment_mean_write_matched`).
- **H4 (Secondary — Horizon Extrapolation)**: The primary advantage holds at 16,384 events, is not confined to early windows, and is characterized alongside `horizon_drop` and long idle-gap retention (orthogonal vs. nonorthogonal keys).
- **Null Outcome**: A well-verified null result (simple causal baseline or symbolic comparator matching/beating `sediment`, or failure to extrapolate) is a complete, valid scientific outcome. Never tune on test/OOD splits or patch metrics/splits to rescue hypotheses.

### 1.2 Hard Scope Boundaries
Standalone PyTorch reference implementation runnable and testable on CPU. No LLMs, external retrieval services, RL rollouts, test-time gradient descent, custom kernels (without equivalence proofs), or natural-language benchmarks.

---

## 2. Repository Structure, Packaging & Determinism (§2, §6.4)

```text
sediment/                            # workspace root (git initialized on main)
  .gitignore
  pyproject.toml                     # editable install: pip install -e '.[dev]'
  README.md
  research.md                        # immutable byte-for-byte copy of sediment.md
  related_work.md                    # §1.2 literature synthesis (published findings vs. H1-H4)
  FINAL_PLAN.md                      # this verified frozen plan
  configs/
    smoke.yaml
    pilot.yaml
    confirm.yaml
    environments.yaml
  scripts/
    della_sync.sh                    # git-preserving sync to /scratch/gpfs/JORDANAT/caleb/sediment
    della_run.slurm                  # Slurm wrapper (account=jordanat, cpu or gpu per profile)
  sediment/
    __init__.py
    config.py                        # typed dataclasses, YAML loader, strict schema validation, canonical SHA-256
    rng.py                           # BLAKE2b deterministic seed derivation + substream registry
    data/
      __init__.py
      events.py                      # EventKind, TransitionKind, PublicEvent, PrivateEvent, batched tensor containers
      schedules.py                   # natural, skewed, paired-prefix, targeted bursts, idle-gap, orthogonal suites
      generator.py                   # codebooks (Gaussian unit, orthogonal QR, wide), per-key simulator, hashing
      manifests.py                   # immutable manifests (public + target hashes), split collision checks
    models/
      __init__.py
      state.py                       # MemoryState, detach/clone/zero, persistent allocated & logical byte accounting
      delta.py                       # functional read() and delta_write()
      evidence.py                    # causal bounded evidence trace E + exact 7-dim feature extractor z
      gates.py                       # LearnedGateMLP (289 params) + deterministic/ablated gate policies
      memory.py                      # OnlineMemory ABC, DualBankMemory (sediment + matched-memory baselines/ablations)
      baselines.py                   # delta_single, gated_delta_single, delta_wide, table_threshold, oracle, chance
      bayes.py                       # bayes_known_exact (eps=0) & bayes_known_smoothed (eps=1e-6), sparse float64
    train.py                         # TBPTT training, AdamW, checkpointing, batch-boundary resume, LR sensitivity support
    evaluate.py                      # single-pass max-horizon prefix eval, OOD, targeted, paired-prefix, idle-gap, interventions
    metrics.py                       # exact num/den accumulators, strata, NLL/Brier/ECE, censoring & delay, leak checks
    statistics.py                    # 2-way paired bootstrap (seed x episode, 5000 draws, empty-stratum masking)
    profile.py                       # CPU/CUDA throughput, RSS/VRAM, cost projection & hard budget cap enforcement
    report.py                        # reconstructs markdown/JSON final report + all 8 figures from raw artifacts only
    cli.py                           # verify, profile, manifest, train, tune, run, freeze, report
  tests/
    test_generator.py
    test_causality.py
    test_delta.py
    test_evidence.py
    test_models.py
    test_bayes.py
    test_metrics.py
    test_training.py
    test_reproducibility.py
  artifacts/                         # gitignored
```

### Runtime, Determinism & Security Rules
- Dependencies: Python `>=3.11`, `torch>=2.5`, `numpy>=1.26`, `pyyaml>=6.0`, `matplotlib>=3.8`; dev: `pytest>=8.0`. No mandatory SciPy dependency (statistics implemented in pure NumPy).
- Deterministic algorithms: call `torch.use_deterministic_algorithms(True, warn_only=True)` and record any non-deterministic warnings/exceptions and exact numeric tolerance in `metadata.json`.
- Safe checkpoint loading: ALWAYS use `torch.load(path, map_location=device, weights_only=True)` (store only tensors and plain Python primitives/dicts/lists in checkpoints).
- Platform consistency (B9): Because LAPACK QR/BLAS and NumPy RNG internals can differ across OS/versions, **tune, freeze, and confirm MUST execute on a single platform with pinned package versions**. `manifest.json` stores platform/package fingerprint plus SHA-256 hashes of BOTH public event bytes AND private target bytes; any mismatch aborts immediately with a hard error.
- Device selection (M15): `--device auto` resolves to `cuda` if `torch.cuda.is_available()` else `cpu` (never silently selects `mps`, because MPS lacks float64 and incurs high small-tensor kernel launch overhead; `mps` is opt-in via `--device mps` with explicit float32 notice).

---

## 3. Deterministic RNG & Split Separation (§3.3, §3.4, §6.4, §7)

### 3.1 Stable Seed Derivation (`sediment/rng.py`)
- Never use Python's `hash()`.
- Derive deterministic 128-bit seeds via:
  `digest = hashlib.blake2b(f"{master_seed}|{split}|{env_name}|{episode_index}|{component}".encode("utf-8"), digest_size=16).digest()`
- NumPy RNG: `np.random.Generator(np.random.PCG64(np.random.SeedSequence(int.from_bytes(digest, "little"))))`.
- PyTorch RNG: `torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))`.
- **Fixed statistics bootstrap seed**: `STATISTICS_SEED = 20260101` (recorded in `protocol.json` and `metadata.json`).

### 3.2 Disjoint Split Namespaces (B6)
Every namespace is checked for zero `(split, env_name, episode_index)` and derived-seed collisions in `manifests.py`:
- `train`: online batches indexed by collision-free string `episode_index = f"{batch_idx}:{slot_idx}"` with `split = f"train_seed_{train_seed}"` (A4) so all learned models sharing a `train_seed` consume the exact same sequence of episodes and codebooks with zero seed collisions.
- `validation`: fixed ID episodes — `4` episodes of length `64` (smoke, A4), `32` episodes of length `512` (pilot), `64` episodes of length `512` (confirm).
- `pilot_eval`: `24` fixed ID episodes generated at `16384` (prefixes `512, 4096, 16384`).
- `pilot_ood_<env>`: pilot OOD stress episodes (separate from confirm OOD!).
- `diagnostic_dev`: unit-test / development inspection fixtures.
- `diagnostic_pilot`: pilot orthogonal, paired-prefix, targeted, and idle-gap diagnostics.
- `confirm_test`: **untouched until `freeze` + `selection.json` exist**; `64` fixed ID episodes generated at `16384` (prefixes `512, 1024, 4096, 16384`).
- `confirm_ood_<env>`: fresh held-out episodes per stress environment at `16384` (prefixes `4096, 16384`).
- `diagnostic_confirm`: fresh held-out paired-prefix, targeted, idle-gap, and orthogonal diagnostics for confirmatory reporting.

### 3.3 Dedicated Per-Episode Substreams (Horizon-Independent)
None of these substreams depend on requested `horizon`, guaranteeing bit-exact prefix consistency:
1. `codebook`: primary `[K, d_k]` unit-norm matrix
2. `codebook_wide`: second independent `[K, d_k]` unit-norm matrix for `delta_wide` (`k_wide = cat([k, k2], dim=-1) / sqrt(2)`)
3. `init_values`: initial `stable[0..K-1]` uniform in `0..V-1`
4. `warmup_perm`: two independent permutations of `0..K-1`
5. `visitation_ranks`: random rank permutation for `skewed_visitation` (`p(rank) ∝ rank^-1.2`)
6. `key_select`: observation key selection
7. `transition`: categorical (`permanent`, `temp_start`, `normal`) and replacement value (uniform excluding old `stable[i]`)
8. `duration`: temporary duration `D ~ Uniform{D_min..D_max}`
9. `query`: query emission (`p_query`), same-key vs uniform-key (`0.5`), and `QUERY_CURRENT` vs `QUERY_STABLE` (`0.5`)
10. `noise`: reserved for optional observation noise (unused in default noiseless environment)

### 3.4 Codebook Conventions (§3.3)
- `random_unit`: draw `Z ~ N(0, I)` `[K, d_k]` in `float64`, normalize each row by its L2 norm, cast to `float32`. Verify `max(| ||k_i||_2 - 1 |) < 1e-6`. Supports any `K` including `K > d_k`.
- `orthogonal_qr`: require `K <= d_k` (raise `ValueError` otherwise). Draw `A ~ N(0, I)` `[d_k, K]` in `float64`, compute `Q, R = np.linalg.qr(A, mode="reduced")`, apply deterministic sign convention `signs = np.where(np.diag(R) >= 0, 1.0, -1.0); Q = Q * signs[None, :]`, transpose `C = Q.T` -> `[K, d_k]`, cast to `float32`. Verify unit norms and `max(|C @ C.T - I_K|) < 1e-5` (A2).
- Optional `clustered`: controlled by documented `cluster_corr` parameter `rho ∈ [0, 1)` and `num_clusters`.

---

## 4. Streaming Environment & Diagnostic Suites (§3)

### 4.1 Event Schemas & Causality Firewall (`sediment/data/events.py`)
```python
class EventKind(IntEnum):
    OBSERVE = 0
    QUERY_CURRENT = 1
    QUERY_STABLE = 2
    PAD = 3

class TransitionKind(IntEnum):
    INITIAL = 0
    NORMAL = 1
    TEMP_START = 2
    TEMP_CONTINUE = 3
    TEMP_END = 4
    PERMANENT = 5
    NONE = -1
```
- `PublicEventBatch`: `kind: LongTensor[B, T]`, `key_vector: FloatTensor[B, T, d_k]`, `value: LongTensor[B, T]` (`-1` for non-OBSERVE). Optional `key_vector_wide: FloatTensor[B, T, 2*d_k]` passed **only** to `delta_wide`. Optional `opaque_key_id: LongTensor[B, T]` passed **only** to symbolic comparators (`table_threshold`, `bayes_known_*`, `oracle`).
- Neural models NEVER receive `opaque_key_id`, `PrivateEventBatch`, timestamps, episode lengths, or hidden metadata.
- `PrivateEventBatch` (evaluation/loss only; never enters forward pass):
  - `key_id`, `target` (`current[k]` for `QUERY_CURRENT`, `stable[k]` for `QUERY_STABLE`, `-1` otherwise)
  - `transition` (`TransitionKind`)
  - `stable_value`, `current_value`
  - `in_temp_mode` (`bool`: `mode[k] == temporary` at event time, including `remaining == 0` prior to observed reversion)
  - `remaining_temp` (`int`)
  - `phase_id` (`int`: cumulative permanent change count for `key_id`, starts at `0`)
  - `event_index` (`int`: `0..T-1`, stream position for §8.3 position curves)
  - `local_observation_count` (`int`: cumulative `OBSERVE` count of `key_id` up to and including this event)
  - `events_since_last_obs` (`int`: **uniform formula for both event kinds** (M2): `event_index - prev_obs_event[key_id] - 1` if `prev_obs_event[key_id] >= 0` else `-1`, where on `OBSERVE` `prev_obs_event` is the *prior* observation index of `key_id` before updating `last_obs_event[key_id] = event_index`, and on `QUERY` it is the *most recent* observation index of `key_id`. Thus an immediate query right after an observation has `events_since_last_obs == 0`, matching bin `0..15`!)
  - `perm_change_obs_age` (`int`: `-1` before first permanent change; `1` on `PERMANENT`; incremented by `1` on every subsequent `OBSERVE` of `key_id` until next `PERMANENT`)
  - `intervening_temp_since_perm` (`bool`: `False` on `PERMANENT`; set `True` on `TEMP_START` while `perm_change_obs_age >= 1`)
  - `reversion_obs_age` (`int`: `-1` initially and reset to `-1` on `TEMP_START` or `PERMANENT`; `0` on `TEMP_END`; incremented by `1` on subsequent `NORMAL` observations of `key_id`)

### 4.2 Exact Transition Loop & Smoke Fixture (§3.1, §3.4, M5)
1. **Validation**: Reject `horizon <= 2 * K + 1` or (`key_mode == "orthogonal_qr"` and `K > d_k`).
2. **Warm-up** (`t = 0 .. 2*K - 1`): Two independently shuffled passes over `0..K-1`, emitting `OBSERVE(k_i, stable[i])`, `transition=INITIAL`. No changes, no queries.
3. **Post-warm-up** (while `t < horizon`):
   - Sample observation key `i`.
   - If `mode[i] == temporary`:
     - If `remaining[i] > 0`: emit `current[i]`, `remaining[i] -= 1`, `transition = TEMP_CONTINUE`.
     - Else (`remaining[i] == 0`): emit `stable[i]`, `current[i] = stable[i]`, `mode[i] = normal`, `transition = TEMP_END`, `reversion_obs_age[i] = 0`. No new transition permitted on reversion.
   - Else (`mode[i] == normal`):
     - `u ~ Uniform[0, 1)`:
       - `u < p_perm`: `new_val ~ Uniform({0..V-1} \ {stable[i]})`; `stable[i] = current[i] = new_val`; `phase_id[i] += 1`; `perm_change_obs_age[i] = 1`; `intervening_temp_since_perm[i] = False`; `reversion_obs_age[i] = -1`; `transition = PERMANENT`.
       - `u < p_perm + p_temp`: `temp_val ~ Uniform({0..V-1} \ {stable[i]})`; `D ~ Uniform{D_min..D_max}`; `current[i] = temp_val`; `mode[i] = temporary`; `remaining[i] = D - 1`; `reversion_obs_age[i] = -1` (unconditional, A5); if `perm_change_obs_age[i] >= 1`: `intervening_temp_since_perm[i] = True`; `transition = TEMP_START`.
       - Else: emit `stable[i]`, `current[i] = stable[i]`, `transition = NORMAL`; if `reversion_obs_age[i] >= 0`: `reversion_obs_age[i] += 1`.
   - Update `observations[i] += 1`, increment `perm_change_obs_age[i]` if `transition != PERMANENT and perm_change_obs_age[i] >= 1`, update `last_obs_event[i] = t`. Emit `OBSERVE`.
   - **Optional Query**: Advance `query` RNG (`emit_q = rng.random() < p_query`, `same_key = rng.random() < 0.5`, `rand_key = rng.integers(0, K)`, `is_curr = rng.random() < 0.5`). If `t < horizon` and `emit_q`, emit `QUERY_CURRENT` or `QUERY_STABLE` on `i if same_key else rand_key` with target `current[q_key]` or `stable[q_key]`. Never modify latent state!
4. **Smoke fixture guarantee (M5)**: In `configs/smoke.yaml` (`K=8, V=8, d_k=16, horizon=64`), verify the deterministic fixture seeds produce at least 1 `QUERY_CURRENT` and 1 `QUERY_STABLE` event in every episode (verified by unit test without altering generator semantics).

### 4.3 Environment Table (`configs/environments.yaml`)
| Env ID | K | V | d_k | p_perm | p_temp | D | p_query | Visitation | Key Mode | Eval Horizons |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `smoke` | 8 | 8 | 16 | 0.04 | 0.12 | 1..8 | 0.50 | uniform | random_unit | 64, 128 |
| `id` | 32 | 16 | 64 | 0.04 | 0.12 | 1..8 | 0.50 | uniform | random_unit | 512, 1024, 4096, 16384 |
| `id_orthogonal` | 32 | 16 | 64 | 0.04 | 0.12 | 1..8 | 0.50 | uniform | orthogonal_qr | 512, 4096, 16384 |
| `long_bursts` | 32 | 16 | 64 | 0.04 | 0.12 | 4..16 | 0.50 | uniform | random_unit | 4096, 16384 |
| `high_drift` | 32 | 16 | 64 | 0.10 | 0.20 | 1..8 | 0.50 | uniform | random_unit | 4096, 16384 |
| `low_drift` | 32 | 16 | 64 | 0.01 | 0.04 | 1..8 | 0.50 | uniform | random_unit | 4096, 16384 |
| `sparse_visitation` | 64 | 16 | 64 | 0.04 | 0.12 | 1..8 | 0.50 | uniform | random_unit | 4096, 16384 |
| `capacity_pressure` | 128 | 16 | 64 | 0.04 | 0.12 | 1..8 | 0.50 | uniform | random_unit | 4096, 16384 |
| `skewed_visitation` | 32 | 16 | 64 | 0.04 | 0.12 | 1..8 | 0.50 | zipf_1.2 | random_unit | 4096, 16384 |

### 4.4 Deterministic Diagnostic Suites (B1, B2, M4)
All three suites use disjoint namespaces (`diagnostic_pilot` vs. `diagnostic_confirm`) and `K=32, V=16, d_k=64`:

1. **Paired-Prefix Ambiguity Suite (M4)**:
   - `128` paired episodes per `m ∈ {1, 2, 4, 8}`.
   - Warm up all `K=32` keys twice (`64` obs), then emit `4` pre-change observations of designated key `k*` (with `4` ID-dynamics distractor observations on keys `!= k*` between each `k*` observation).
   - Emit `m` observations of changed value `v_new != v_old` for `k*` (with `4` matched distractor observations between each `k*` observation and an immediate `QUERY_STABLE(k*)` after every `k*` observation).
   - At observation `m+1` of `k*` (the divergence event): permanent branch continues `v_new` for `4` more cycles (each preceded by `4` matched distractors and immediately followed by `QUERY_STABLE(k*)`, A5); temporary branch reverts to `v_old` for `4` more cycles with the exact same distractor and query schedule (providing post-divergence trajectories for Figure 5).
   - Distractors, codebook, warm-up, and query positions are bit-identical across branches; public events are bit-identical strictly before divergence.
   - Pre-divergence mixture metrics (at probes `1..m`):
     - `NLL_mix = -0.5 * log(p(v_old)) - 0.5 * log(p(v_new))`
     - `acc_mix = 0.5 * I(argmax == v_old) + 0.5 * I(argmax == v_new)`
     - Plus prediction confidence `max_v p(v)` and entropy `H(p)`.

2. **Targeted Stability–Plasticity Suite (B1, M9)**:
   - `128` paired cases per `(burst_length D ∈ {1, 2, 4, 8, 16}) × (distractor_count ∈ {0, 8, 32})`.
   - Schedule (identical event count and query positions across BOTH branches and ALL `D`!):
     - Warm-up: `2*K = 64` observations of all keys.
     - Pre-change stabilization: `4` designated observations of `k*` emitting `v_old`, each preceded by `distractor_count` distractor observations drawn from keys `!= k*` following ID transition dynamics (identical distractor stream across both branches).
     - Post-change window: **exactly `32` post-change designated observations** of `k*` in BOTH branches, each preceded by `distractor_count` ID-dynamics distractor observations and immediately followed by `QUERY_STABLE(k*)`:
       - **Permanent branch**: all `32` designated observations emit `v_new != v_old`. Adaptation delay `d ∈ 1..16` requires correct prediction of `v_new` at probes `d, d+1, d+2` (so probes `17, 18` cleanly confirm `d = 15, 16` without boundary truncation!).
       - **Temporary branch**: probes `1..D` emit `v_new`, probe `D+1` reverts (`TEMP_END`, emits `v_old`), and probes `D+2..32` emit `v_old` (`NORMAL`). Even for `D=16`, this provides `16` post-reversion recovery probes (`17..32`), and guarantees identical query schedules across branches!

3. **Long Idle-Gap Retention Suite (B2)**:
   - `64` episodes per `(key_mode ∈ {orthogonal_qr, random_unit}) × (write_count W ∈ {4, 8}) × (pre_gap_override ∈ {False, True})`, evaluated across gaps `G ∈ {0, 32, 128, 512, 2048, 8192}`.
   - Exact protocol:
     - Warm-up: `2*K = 64` observations of all keys with initial values.
     - Target write phase (D1 Option A): repeat `k*`'s **initial stable value** `v0 = initial_stable[k*]` using `W - 2` additional ordinary (`NORMAL`) observations of `(k*, v0)` after warm-up (each preceded by `4` ID-dynamics distractor observations on keys `!= k*`), giving `W ∈ {4, 8}` total stable observations of `(k*, v0)` with no permanent-change ambiguity so near-optimal policies (`bayes_known`, learned gates) are accurate at `G=0` and the gap cleanly measures memory survival. Also report conditional retention given correct `G=0` prediction (with coverage), prediction persistence between `G=0` and `G`, and NLL.
     - Pre-gap temporary override arm (A1):
       - `pre_gap_override == False` (control): proceeds directly from the `W` stable writes into the idle gap (exact `4`-write and `8`-write retention curves!).
       - `pre_gap_override == True` (override arm): immediately after the `W` stable writes and before the gap, emits `D_gap = 4` temporary observations of `(k*, v_temp)` (`v_temp != v0`), each preceded by `4` ID-dynamics distractors, with **no reversion before the gap** (tests whether an un-reverted transient burst right before an idle gap corrupts long-term retention).
     - Idle gap phase: generate one `8192`-event distractor stream strictly on keys `!= k*` (ID transition dynamics, **zero queries during the gap**). Shorter gaps `G ∈ {0, 32, 128, 512, 2048}` are exact prefixes of the `8192`-event distractor stream!
     - Final probe: emit a single `QUERY_STABLE(k*)` with target `v0` right after gap `G`. (Because no queries occur during the gap and `G` is a prefix of `8192`, all 6 gap lengths can be evaluated in a single forward pass by probing `read(S, k*)` at gap offsets `{0, 32, 128, 512, 2048, 8192}` without mutating state — verified equal to standalone per-gap runs by unit test!)

---

## 5. Neural Architecture, Baselines & Mathematical Details (§4, §5)

### 5.1 Delta Primitive (`sediment/models/delta.py`)
```python
def read(M: Tensor, k: Tensor) -> Tensor:
    return torch.einsum("bck,bk->bc", M, k)

def delta_write(M: Tensor, k: Tensor, v: Tensor, beta: Tensor, alpha: Tensor | float = 1.0) -> Tensor:
    M0 = M * alpha if isinstance(alpha, (int, float)) else M * alpha[:, :, None]
    residual = v - read(M0, k)
    return M0 + beta[:, :, None] * residual[:, :, None] * k[:, None, :]
```
Purely functional; float32 and float64 compatible; no in-place mutations.

### 5.2 Evidence Trace & 7-Dim Features (`sediment/models/evidence.py`, M6)
From OLD `(F, S, E)`, unit key `k: [B, d_k]`, safe one-hot `v: [B, V]`, `R = 16`:
- `f = read(F, k)`, `s = read(S, k)`, `e_read = read(E, k)`.
- `m_f = (v * f).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)`
- `m_s = (v * s).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)`
- `r_old = R * e_read.clamp(0.0, 1.0)` (`0.0` in `sediment_reset_trace`)
- `r_new = (1.0 + m_f * r_old).clamp(1.0, float(R))`
- **Exact L2 norm (M6)**: use `torch.linalg.vector_norm(v - f, dim=-1, keepdim=True)` and `torch.linalg.vector_norm(v - s, dim=-1, keepdim=True)`. Matches the spec formula exactly AND yields a finite zero subgradient at `s == v` in PyTorch 2.5+ (verified in unit tests for both `sediment` and `gated_delta_single`!).
- Feature vector `z: [B, 7]`:
  `[m_f, m_s, clamp(||v-f||_2 / sqrt(2), 0, 2)/2, clamp(||v-s||_2 / sqrt(2), 0, 2)/2, r_new/R, clamp(max(f), 0, 1), clamp(max(s), 0, 1)]`.
- Autograd boundary: `F` and `E` reads/features (`z[:, 0], z[:, 2], z[:, 4], z[:, 5]`) and updates (`F_cand, E_cand`) run under `torch.no_grad()`. `S` read, `S`-derived features (`z[:, 1], z[:, 3], z[:, 6]`), gate `g`, and `S_cand` remain inside autograd.

### 5.3 Gates, Threshold Tolerance & Model Roster (§4.5, §5, B4, M5, M8)
- `LearnedGateMLP`: `Linear(7, 32) -> SiLU() -> Linear(32, 1)` (289 params). Layer 0: default PyTorch init under training seed. Layer 2: `normal_(0, 0.01)` weights, `logit(0.25)` bias. Output: `sigmoid(net(z))`.
- Logit scale `tau = 8.0` across all neural comparators.
- **`dual_threshold` numerical tolerance (B4, A6)**: On float32 orthogonal keys, `r_new` undershoots integer `h` by up to `1.5e-5` in ~53% of steps. Use documented tolerance `g = (r_new >= (h - 1e-3)).to(dtype)`. Verification asserts: (1) `round(r_new) == run_count` and `g == (run_count >= h)` on every observation for all `h ∈ {1, 2, 4, 8}`; (2) exact stable-prediction equality with `table_threshold(h)` after warm-up for `h ∈ {1, 2}`, and for `h ∈ {4, 8}` on all keys that have reached at least one run of length `h`. Document `dual_threshold`'s cold-start behavior for `h >= 4` (keeps `S = 0` until first run of `h`, unlike `table_threshold` which commits on first observation) as a known property, not a bug.
- **`gated_delta_single` (M5)**: Single `[B, V, d_k]` matrix. Features `[clip(dot(v,r),0,1), clip(||v-r||_2/sqrt(2),0,2)/2, clip(max(r),0,1)]` (computed with exact `torch.linalg.vector_norm`, kept in autograd!). MLP `Linear(3, 32) -> SiLU() -> Linear(32, 2)` (194 params); final layer weights `normal_(0, 0.01)`, biases `[logit(0.99), logit(0.75)]`; sigmoid outputs `(alpha, beta)`. Apply decay `alpha` and write `beta` ONLY on `OBSERVE` events (`QUERY`/`PAD` are exact identity).
- **`table_threshold` (§5.3)**: Symbolic comparator receiving `opaque_key_id`. Per key `i`: `last_val[i]` (int32, init `-1`), `stable_val[i]` (int32, init `-1`), `run_count[i]` (int32, init `0`), `valid[i]` (bool, init `False`). On `OBSERVE(i, y)`: if not `valid[i]`: set `last_val[i] = stable_val[i] = y`, `run_count[i] = 1`, `valid[i] = True`; else if `y == last_val[i]`: `run_count[i] = min(run_count[i] + 1, R)`; else: `last_val[i] = y`, `run_count[i] = 1`; if `run_count[i] >= h`: `stable_val[i] = y`. On `QUERY_CURRENT(i)` return `last_val[i]`; on `QUERY_STABLE(i)` return `stable_val[i]`. Tune `h ∈ {1, 2, 3, 4, 6, 8, 12, 16}` on validation. Report both logical bytes (`3*4*K + K = 13*K` = 416 B for `K=32`) and actual NumPy/Python allocation. Probability metrics (NLL/Brier/ECE) marked `N/A`.
- **`bayes_known_exact` (`eps=0.0`) & `bayes_known_smoothed` (`eps=1e-6`) (M8)**:
  - Sparse `float64` per-key filter `normal[K, V]` + `temp[K, V, V, D_max]` (`528,384` B for `K=32, V=16, D_max=8`, diagonal `temp[:, s, s, :] = 0`).
  - Uses frozen ID prior (`p_perm=0.04, p_temp=0.12, D ~ Uniform{1..8}`) and shared deterministic warm-up convention (`event_index < 2*K` -> `N[k, y] = 1.0`, `T[k] = 0`).
  - Run **both** `bayes_known_exact` and `bayes_known_smoothed` on ID with distinct config IDs; run `bayes_known_smoothed` uniformly across all OOD conditions AND all diagnostic suites (A9, since `D=16` in targeted suite exceeds the ID duration prior `1..8`). Log `zero_support_count`. For NLL/Brier/ECE reporting, apply common floor `1e-12` and renormalize.
- **Persistent state byte reporting**:
  - `DualBankMemory`: `8,448` B allocated (`2*V*d_k + d_k` float32). Logically unused `E` (`256` B) reported explicitly for `dual_fixed`, `dual_surprise`, `dual_trainable_constant`, AND `dual_instant` (minor audit item!).
- **Ablations & Interventions (§5.4, M11, M12)**:
  - `sediment_no_slow_features` (retrained, `z[1]=z[3]=z[6]=0`).
  - `sediment_reset_trace` (retrained, `r_old=0` so `z[4]=1/R`).
  - `sediment_shuffle_evidence` (eval-only on frozen `sediment` `best.pt`, **natural streams only**): fixed batch = all episodes of the horizon in ascending `episode_id` order (`B >= 2`); deterministic permutation per `(method_id, seed, event_index)` across active `OBSERVE` rows replacing only `z[4]` supplied to the gate; log `active_obs_fraction`, `rows_moved_fraction`, and `rows_value_changed_fraction`.
  - `sediment_mean_write_matched` (eval-only on frozen `sediment` `best.pt`): constant `g = mean(g)` computed across ALL validation `OBSERVE` rows under `best.pt`; report both validation mean gate and test mean gate (explicitly noting the warm-up fraction difference: 12.5% in 512-event val vs. 0.4% in 16,384-event test).

---

## 6. Training, Validation Selection, Freeze & Resume (§6, §7, B5, M5, M14, M17)

### 6.1 Training Schedule (`sediment/train.py`)
- Loss: `0.5 * CE(curr) + 0.5 * CE(stab)` (available type if only one; skip step and count `skipped_steps` if zero queries in segment, still carrying/detaching state).
- Optimizer: `AdamW(lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)`, grad clip `1.0`, constant LR.
- TBPTT: sample `ep_len` uniformly from `{256, 512}` per batch (or `{64}` smoke), generate `B` episodes (`4` smoke, `16` pilot/confirm), iterate segments of length `seg_len` (`64` smoke, `128` pilot/confirm), carry state across segments, detach after each segment, stop cleanly at `max_optimizer_steps` (`4` smoke, `128` pilot, `384` confirm).
- Validation checkpoints: step `4` (smoke); `32, 64, 96, 128` (pilot); `64, 128, 192, 256, 320, 384` (confirm). Save `initial.pt`, `best.pt` (minimum validation stable-query NLL, tie-break earliest step), `final.pt`.
- **LR sensitivity protocol (M5)**: Only if default `lr=3e-3` fails to yield finite gradients or validation improvement during pilot, allow a recorded validation-only sweep over `{1e-3, 3e-3, 1e-2}` applied symmetrically to all learned models (never tuned on OOD or long horizons).
- **Batch-boundary resume & atomic completion (M14)**: Resume is enforced strictly at batch boundaries (checkpoint stores `step`, `batch_idx`, `episode_counter`, model/optimizer state, RNG states, config/manifest hash; mid-episode resume is rejected cleanly). All JSON/JSONL/checkpoint writes use atomic temp-file + `os.replace`, and completed units write a `.done` sentinel containing `(config_hash, manifest_hash, schema_version)`.

### 6.2 Frozen Protocol & Selection Ordering (B5, M17)
1. `python -m sediment.cli freeze --config configs/confirm.yaml --pilot artifacts/pilot --out artifacts/confirm/protocol.json`:
   - **Refuses a dirty git working tree** (fails unless `--allow-dirty` is explicitly passed for non-confirmatory dev tests; confirm requires a clean commit).
   - Freezes: `protocol_version`, `git_commit`, `research_md_sha256`, `config_sha256`, `confirm_manifest_sha256`, `platform_fingerprint`, `statistics_seed` (`20260101`), H1–H4 thresholds, split namespaces, method roster, and the **frozen validation selection rule**:
     - Select principal simple baseline from `{dual_fixed, dual_surprise, dual_evidence, dual_threshold, dual_trainable_constant}` by **maximum validation stable-query macro accuracy**, tie-break **minimum validation stable-query NLL**, then **lexicographic `config_id`**.
     - For `dual_trainable_constant`, use its seed-averaged `best.pt` validation score across all confirmatory seeds.
2. `python -m sediment.cli run --config configs/confirm.yaml --protocol artifacts/confirm/protocol.json --out artifacts/confirm`:
   - Verifies platform/commit/config/manifest hashes against `protocol.json` and verifies projected compute cost ≤ budget cap (M15).
   - Stage 1: Train all learned models (`sediment`, `dual_instant`, `dual_trainable_constant`, `gated_delta_single`, and ablations `sediment_no_slow_features`, `sediment_reset_trace`) across all seeds; evaluate all deterministic baseline grids (`dual_fixed`, `dual_surprise`, `dual_evidence`, `dual_threshold`, `table_threshold`) on `confirm` validation.
   - Stage 2: Execute the frozen selection rule on validation results and write immutable hashed `selection.json` (identifying the winning primary comparator and tuned `table_threshold`).
   - Stage 3: Evaluator **refuses any model evaluation on `confirm_test` / `confirm_ood_*` / `diagnostic_confirm`** unless `selection.json` exists and verifies against `protocol.json`! (Note: manifest generation and stream hashing of `confirm_test` before `freeze` is explicitly permitted so `protocol.json` locks `confirm_manifest_sha256`.)
   - Stage 4: Evaluate ALL trained models, ALL ablations/interventions, ALL tuned grid configs (M10 — so both validation-selected confirmatory H1 and best-in-hindsight exploratory diagnostic are available), architectural context baselines (`delta_single`, `delta_wide`, `gated_delta_single`, A9), and symbolic comparators (`table_threshold`, `bayes_known_exact`, `bayes_known_smoothed`, `oracle`, `chance`) in a **single pass at max horizon 16,384** with shorter horizons (`512, 1024, 4096`) computed as exact prefix windows (M16, backed by unit test!).

---

## 7. Metrics, Leakage Guards, Statistics & Artifact Schema (§8, §9, §12)

### 7.1 Stratification & Leak Checks (M1, M3, M13)
- **Stable-query strata**:
  - `stable_regime` (`not in_temp_mode`), split into:
    - `ordinary_stable` (`perm_change_obs_age == -1` or `perm_change_obs_age >= 17`) (M1)
    - `recent_permanent` (`1 <= perm_change_obs_age <= 16`) (M1)
  - `active_temporary` (`in_temp_mode == True`, including `remaining_temp == 0` before reversion) — **Temporary Retention**
  - `post_reversion` binned by `reversion_obs_age`: `0, 1, 2, 3-4, 5+`
  - `post_permanent_all` AND `post_permanent_clean` (`intervening_temp_since_perm == False`), binned by `perm_change_obs_age`: `1, 2, 3-4, 5-8, 9-16, 17+`
  - `global_event_age` binned by `events_since_last_obs`: `0-15, 16-63, 64-255, 256+`
  - `stream_quarters`: Q1 (`0..4095`), Q2 (`4096..8191`), Q3 (`8192..12287`), Q4 (`12288..16383`)
  - Wrong-old-value rate during `post_permanent_all` and `post_permanent_clean`.
- **Long-horizon & rapid-tracking diagnostics (§8.2, §8.3, A9)**:
  - `rapid_tracking`: current-query accuracy during `active_temporary` (`in_temp_mode == True`), verified identical across shared-`F` dual-bank methods.
  - `horizon_drop = A_stable(final_quarter_16384) - A_stable(final_quarter_512)` (episode-paired).
  - Slow-state Frobenius norm `||S||_F` and per-key read residual quantiles (`p50, p90, p99`) at log-spaced checkpoints `128, 256, 512, 1024, 2048, 4096, 8192, 16384`.
  - Gate summaries: mean `g`, saturation fractions (`g < 0.01`, `g > 0.99`), and write mass `sum(g)` per `1,000` observations.
- **Post-hoc per-transition gate classes (M3)**:
  `initial`, `ordinary` (`NORMAL` with `perm_change_obs_age == -1` or `>= 17`), `permanent_continue` (`NORMAL` with `2 <= perm_change_obs_age <= 16`), `temp_start`, `temp_continue`, `temp_end`, `permanent`.
- **Automatic leakage & sanity diagnostics (M13)**:
  1. `temp_start_vs_permanent_gate_gap`: check that mean gate at `TEMP_START` minus mean gate at `PERMANENT` is consistent with zero within bootstrap/SE bounds (same public history distribution!). Flag warning if `|z| > 3`.
  2. `neural_vs_bayes_ceiling_check`: flag warning if any neural method exceeds `bayes_known_exact` on ID 16,384-event final-quarter stable accuracy beyond bootstrap noise (would indicate leakage or Bayes bug).

### 7.2 Two-Way Paired Bootstrap with Empty-Stratum Masking (B5, B7)
- `B_boot = 5,000` draws using `STATISTICS_SEED = 20260101`.
- For comparison `(method_A, method_B)`:
  - Represent per-episode metrics as `(value[S, E], valid[S, E])` where `valid` masks `denominator > 0` (identical across methods for the same stream!).
  - If `method_B` is deterministic (`S_B == 1`), broadcast along `S_A`; if `method_B` is seeded learned (e.g., `dual_instant` or `dual_trainable_constant` if selected!), pair directly by matching seed index `s`!
  - Each draw resamples `S` seed indices with replacement AND `E` episode indices with replacement, computes mean difference over valid `(s, e)` entries; if a draw has zero valid entries, record `dropped_draws += 1` and skip it.
  - Report: pooled mean, per-seed values, paired difference (pp), 95% CI, episode coverage (`valid_episodes / total_episodes`), `dropped_draws`, AND ratio-of-sums micro accuracy for sparse strata.

### 7.3 Canonical Artifact & JSONL Schema (B3, §12)
- **Run ID format**: `<stage>_<utc_YYYYMMDDTHHMMSSZ>_<git_short_sha>_<config_sha8>` (e.g., `pilot_20261203T051000Z_a1b2c3d_9f8e7d6c`), resolving uniquely to one immutable manifest and resolved config.
- **Directory layout under `--out`**:
  ```text
  artifacts/<run_dir>/
    config.resolved.yaml
    manifest.json
    metadata.json
    protocol.json              # confirm only
    selection.json             # written before test access
    resources.json
    failures.jsonl
    models/<method_id>/<config_id>/seed_<seed>/
      checkpoints/{initial,best,final}.pt
      train_metrics.jsonl
      validation_metrics.jsonl
      .done
    eval_episode_metrics.jsonl
    eval_stratum_metrics.jsonl
    gate_summary.jsonl
    report/
      report.md
      summary.json
      figures/fig1..fig8.png
  ```
- **Required fields on every JSONL metric record**:
  - `schema_version` (`"1.0.0"`), `run_id`, `method_id`, `config_id`, `seed` (`int | null`), `split`, `environment`, `episode_id`, `horizon`, `window_start`, `window_end`, `stratum`, `metric_name`, `numerator` (`float | null`), `denominator` (`int`), `value` (`float | null`), `stream_hash`.
  - Targeted delay records add: `censored` (`bool`), `probe_count` (`int`), `burst_length` (`int`), `distractor_count` (`int`), `branch` (`"permanent" | "temporary"`).
- **`failures.jsonl` fields**: `schema_version`, `run_id`, `timestamp_utc`, `failure_class` (`"implementation" | "numerical" | "resource" | "scientific"`), `method_id`, `config_id`, `seed`, `stage`, `exception_type`, `message`, `traceback_tail`.

---

## 8. Verification Tests, Profiling & Della Execution (§10, §11, B8, B9, M7, M15)

### 8.1 Acceptance Test Suite (`tests/` — CPU, `pytest -q`)
All 22 invariants from §10 plus every audit-added check:
1. `test_generator.py`: warm-up (2x every key before first query, codebook/value independence), exact `D` + reversion + interleaving invariance, permanent persistence, prefix consistency (`short == long[:short]`), unit-norm & orthogonal QR sign/orthogonality checks, skewed visitation, smoke query existence, invalid configs (`horizon <= 2*K+1`, `K > d_k` orthogonal, missing fields, `K > d_k` allowed in random mode), paired-prefix & targeted (32 probes, identical schedule) & idle-gap (prefix consistency) suites.
2. `test_causality.py`: Phase 1 implements generator & collator causality tests (query non-mutation of env state, no key-ID/timestamp leakage in neural collator, paired-prefix public-stream identity before divergence); Phase 2 adds model causality tests (private metadata mutation invariance of predictions/states/gates, paired-prefix bit-identical model predictions/states/gates before divergence, cross-episode zero state leak, parameter checksum invariance during eval) (A3).
3. `test_delta.py`: exact `alpha=1, beta=1` recall, `beta=0` identity, zero orthogonal interference, exact analytical nonorthogonal cross-talk, float64 `torch.autograd.gradcheck`.
4. `test_evidence.py`: repeated observation increment up to `R`, value-change reset to `1`, old `F` usage, bounded finite 7-dim features, finite zero gradient at `s == v` for exact `vector_norm` (M6), **strengthened float64 `gradcheck` (M7)**: direct feature gradcheck AND gate+S gradcheck with `O(1)` final weights, random non-zero `S`, residual `>= 1e-2`, no `max` ties, inputs strictly `(S, *gate_params)`.
5. `test_models.py`: gate bounds `[0, 1]`, event masks (`QUERY_CURRENT, QUERY_STABLE, PAD` identity), batch isolation, chunked vs. uninterrupted equivalence, single-pass 16,384 prefix equivalence vs. standalone short run (M16), shared fast-state invariant across all dual-bank variants, `dual_threshold(h)` vs. `table_threshold(h)` orthogonal gate-decision equality (`round(r_new) == run_count`, `g == (run_count >= h)`) and prediction equality for `h ∈ {1, 2}` and post-first-commit keys for `h ∈ {4, 8}` (B4, A6), `gated_delta_single` observation-only decay & zero-residual finite gradient, zero-query batch handling, 16,384-event long stability (no NaN/Inf), persistent byte accounting (including `E` unused for `dual_instant`).
6. `test_bayes.py`: posterior normalization, brute-force enumeration match (`< 1e-12`) for `V=2, D=1..2` AND `V=3, D=2..3` (exposes `V-1` normalizer errors! M8) in BOTH exact (`eps=0`) and smoothed (`eps=1e-6`) modes, warm-up convention, OOD zero-support counting.
7. `test_metrics.py`: hand-coded exact denominators, macro vs. micro accuracy, `ordinary_stable` vs `recent_permanent` (1..16), terminal window `12288..16383`, censoring fraction & restricted mean delay (including `d=15, 16` confirmed by probes `17, 18`), NLL/Brier/ECE, two-way paired bootstrap determinism + empty-stratum masking + seeded vs. fixed pairing.
8. `test_training.py`: nonzero finite gate gradients from delayed stable query, no private labels in forward graph, TBPTT detach semantics, tiny overfit sanity test (stable-query NLL strictly decreases), batch-boundary checkpoint save/resume equivalence, `weights_only=True` load check.
9. `test_reproducibility.py`: split namespace separation & zero seed collisions, public+target manifest hashing, CPU determinism within tolerance, `freeze` dirty-tree rejection & `selection.json` gate before test access, end-to-end `smoke` CLI pipeline (`verify -> manifest -> tune -> train -> run -> report`).

### 8.2 Profiling, Budget Caps & Della Cluster Plan (B8, B9, M15)
- **Measured-first profiling**: Run `python -m sediment.cli profile --config configs/pilot.yaml --device auto` to measure generator, forward-only, and BPTT throughput + RSS/VRAM and project full pilot & confirmatory cost.
- **Hard Resource Caps (M15)**:
  - Pilot cap: `≤ 3.0 GPU-device-hours` OR `≤ 6.0 CPU-core-hours`
  - Confirm cap: `≤ 12.0 GPU-device-hours` OR `≤ 48.0 CPU-core-hours`
  - `run` checks projected cost before launching and refuses to start if over cap (must explicitly adjust grid/use equivalence-verified `torch.jit.script` block optimization, never silently exceed).
- **Verified Della Setup (`/scratch/gpfs/JORDANAT/caleb/sediment`)**:
  - Verified Slurm account: `jordanat` (FairShare `0.688`); verified partitions: `cpu`, `gpu` (`a100`), `gputest`.
  - Verified Python environment on Della: `/scratch/gpfs/JORDANAT/caleb/.conda/envs/continuum` (Python `3.11.18`, PyTorch `2.15.0+cu132`, NumPy, PyYAML, pytest, matplotlib already installed — works offline on compute nodes with `pip install --no-build-isolation --no-deps -e /scratch/gpfs/JORDANAT/caleb/sediment`!).
  - **Git-preserving sync (B8, A8)**: Sync via `rsync -az --exclude artifacts --exclude __pycache__ --exclude .pytest_cache` **INCLUDING `.git`** (so Della has exact commit SHA & clean status); `.gitignore` MUST ignore `artifacts/`, `*.egg-info/`, `*.egg-info`, `slurm-*.out`, `slurm-*.err`, `__pycache__/`, `.pytest_cache/` (A5). When freezing on Della using a pilot run, either run the pilot on Della OR explicitly sync `artifacts/pilot` (A8).
  - **Single-platform rule (B9)**: If confirmatory execution runs on Della, run `manifest`, `freeze`, `run`, and `report` ALL on Della (pinning CPU/GPU node constraint, e.g. `--constraint=icelake` or `--constraint=a100`) so manifest hashes and numeric tolerances are 100% single-platform consistent.

---

## 9. Phased Execution Roadmap

1. **Phase 0 (NOW)**: Fable 5.2 High quick sign-off on `FINAL_PLAN.md` confirming B1–B9 and M1–M17 are fully closed.
2. **Phase 1 (Opus 5.5 High)**: Repo scaffolding, `pyproject.toml`, `configs/*.yaml`, `config.py`, `rng.py`, `data/*`, `tests/test_generator.py`, `tests/test_causality.py`. Gate: `pytest` passes.
3. **Phase 2 (Opus 5.5 High -> Fable 5.2 High Review)**: `models/*` (`state.py`, `delta.py`, `evidence.py`, `gates.py`, `memory.py`, `baselines.py`, `bayes.py`), `tests/test_delta.py`, `tests/test_evidence.py`, `tests/test_models.py`, `tests/test_bayes.py`. Gate: all tests + float64 gradchecks pass, followed by Fable 5.2 High mathematical & causality audit.
4. **Phase 3 (Opus 5.5 High -> Fable 5.2 High Review)**: `train.py`, `evaluate.py`, `metrics.py`, `statistics.py`, `profile.py`, `report.py`, `cli.py`, `related_work.md`, `README.md`, `scripts/della_*`, remaining tests (`test_metrics.py`, `test_training.py`, `test_reproducibility.py`). Gate: full `pytest -q` + `python -m sediment.cli verify --config configs/smoke.yaml` pass, followed by Fable 5.2 High statistical/leakage audit.
5. **Phase 4 (Profile & Pilot -> Fable 5.2 High Go/No-Go)**: Run `profile` locally (and on Della if needed), run full `pilot` (including orthogonal diagnostic for all methods!), evaluate §11.1 pilot decision rules with Fable 5.2 High.
6. **Phase 5 (Confirm & Final Report)**: Commit clean git state, `freeze` confirmatory protocol, execute `confirm` (local or Della on one consistent platform), run `report` generating all 8 figures + final scientific report, and perform final Fable 5.2 High verification audit.
