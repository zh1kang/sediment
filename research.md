# sediment

## Learned memory consolidation under long-horizon distribution shifts

**Implementation and experimental specification**

## 1. Objective and scope

Implement and evaluate a bounded recurrent neural memory that learns when to consolidate observations into a persistent memory state. The central question is whether a learned consolidation policy can distinguish transient changes from persistent changes and retain that ability over streams substantially longer than those used during training.

The experimental unit is an online stream of key–value observations and memory queries. A key has a persistent value and may temporarily exhibit a different value. Permanent changes replace the persistent value; temporary changes do not. A model must retain the persistent value, track the currently observed value, and incorporate permanent changes without being given the type of change or its duration.

The proposed architecture uses a fast delta-rule associative memory, a slow delta-rule associative memory, a bounded evidence trace, and a small learned consolidation gate. The gate is trained end to end from query prediction losses. Its parameters are frozen during evaluation; its recurrent states continue to update causally.

The main contribution is an empirical characterization of the conditions under which learned consolidation improves the stability–plasticity trade-off and extrapolates across observation horizons. Multiple memory timescales, delta-rule updates, and adaptive learning rates are established ideas. Do not present the existence of a two-memory architecture as a novel contribution.

This is a controlled study of online adaptation in recurrent fast weights. It is not a demonstration of continual pretraining of a foundation model, lifelong retention of arbitrary knowledge, or learning across independent sessions. The word “persistent” refers to the latent stable value in the defined environment, not an infinite guarantee of retention.

### 1.1 Hypotheses

- H1: At a matched recurrent state budget, a learned history-dependent consolidation policy improves persistent-value recall relative to fixed-rate, surprise-dependent, and evidence-threshold consolidation policies on held-out long streams.
- H2: The improvement is not obtained solely by suppressing slow-memory writes. The learned policy also incorporates permanent changes with comparable or lower adaptation delay.
- H3: The improvement depends on evidence accumulated across observations rather than only instantaneous prediction error. Removing or disrupting the evidence trace reduces the advantage.
- H4: A gate trained on streams of at most 512 events retains a measurable advantage at 4,096 and 16,384 events, without positional features, extra inference-time optimization, or recurrent state resets.
- Null: Tuned simple causal baselines match or exceed the learned gate within the predeclared effect threshold, or the learned gate fails to generalize. A well-verified null result is a valid research outcome.

### 1.2 Related implementations and scientific context

Use these references to understand the relevant mechanisms. The implementation below is a deliberately reduced experimental model, not a reproduction of their full language-model architectures.

- Yang, Kautz, and Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464), ICLR 2025; [official implementation](https://github.com/NVlabs/GatedDeltaNet). Motivates gated recurrent associative memory and error-correcting writes.
- Behrouz et al., [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663), NeurIPS 2025. Motivates learned test-time memory and surprise-based adaptation.
- Behrouz et al., [Nested Learning: The Illusion of Deep Learning Architectures](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html), NeurIPS 2025; [Google Research explanation](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/). Motivates different update frequencies and learned memory rules.
- [Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/abs/2605.22791), 2026 preprint. Relevant to distinguishing erasure from writing; not implemented in the core experiment.
- [Detecting and Adapting to Irregular Distribution Shifts in Bayesian Online Learning](https://papers.nips.cc/paper_files/paper/2021/hash/362387494f6be6613daea643a7706a42-Abstract.html), NeurIPS 2021. Motivates a strong causal probabilistic change-detection comparator.
- [Selective consolidation of learning and memory via recall-gated plasticity](https://pmc.ncbi.nlm.nih.gov/articles/PMC11257680/), 2024. Relevant prior work on selective consolidation and protection from spurious updates.

These references support the research motivation but do not establish novelty of the exact experimental question. Record additional directly relevant work in `related_work.md`, distinguishing published findings from hypotheses tested here. Do not make unsupported claims about production systems or frontier-scale performance.

## 2. Starting environment and edit scope

Start from an empty repository named `sediment`. Use a standalone PyTorch reference implementation. Do not fork a full LLM training framework or require a proprietary model/API, CUDA extension, remote service, or external dataset. The reference recurrence must be readable and independently testable on CPU. Optimized implementations are permitted only after equivalence testing.

Recommended runtime: Python 3.11+, PyTorch 2.5+, NumPy 1.26+, PyYAML 6+, pytest 8+, matplotlib 3.8+. Use SciPy for statistics if needed. Resolve mutually compatible versions on the target hardware, lock the exact installed versions, and record the PyTorch/CUDA versions and device. Avoid making a GPU mandatory for tests.

```text
sediment/
  pyproject.toml
  README.md
  research.md                   # this specification; immutable during a run
  related_work.md
  configs/
    smoke.yaml
    pilot.yaml
    confirm.yaml
    environments.yaml
  sediment/
    __init__.py
    config.py
    rng.py
    data/
      events.py
      generator.py
      schedules.py
      manifests.py
    models/
      state.py
      delta.py
      evidence.py
      gates.py
      memory.py
      baselines.py
      bayes.py
    train.py
    evaluate.py
    metrics.py
    statistics.py
    profile.py
    report.py
    cli.py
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
  artifacts/                   # ignored by git; manifests, checkpoints, results
```

Allowed changes: memory update policy, gate features, explicitly declared ablations, training and evaluation plumbing, and performance-equivalent implementations. Freeze the public event schema, latent transition semantics, primary evaluation metrics, split assignment, and confirmatory comparisons after the protocol is registered. If a bug requires a correction to a frozen component, version the protocol, invalidate affected runs, and rerun all relevant methods under the corrected configuration. Never patch a metric or test set merely to improve the proposed method's score.

## 3. Streaming environment

### 3.1 Latent state

Let there be `K` keys and `V` discrete values. For each key `i`, maintain a simulator-only state:

- `stable[i]`: the persistent value.
- `current[i]`: the most recently emitted value.
- `mode[i]`: `normal` or `temporary`.
- `remaining[i]`: number of temporary emissions still to produce.
- `observations[i]`: number of observations emitted for that key.
- `last_permanent_change[i]`, `last_observation[i]`, `episode_id`, and additional diagnostic metadata.

All values are sampled uniformly from `0..V-1`, excluding the old stable value when generating a change. Initial stable values are independent across keys and episodes. No key has a preferred value. A permanent change remains in force until a subsequent permanent change; a temporary override emits a different value for a finite number of observations of that key, then reverts to its stable value on the next observation. No transition occurs in the absence of an observation of the affected key. A query never triggers a latent transition.

### 3.2 Public events and private labels

```python
@dataclass(frozen=True)
class PublicEvent:
    kind: int             # OBSERVE=0, QUERY_CURRENT=1, QUERY_STABLE=2, PAD=3
    key_vector: Tensor   # [d_k], float32; zero for PAD
    value: int           # 0..V-1 for OBSERVE; -1 otherwise

@dataclass(frozen=True)
class PrivateEvent:
    key_id: int
    target: int          # query target, otherwise -1
    transition: int      # initial, normal, temp_start, temp_continue, temp_end, permanent
    stable_value: int
    current_value: int
    phase_id: int
    local_observation_age: int
    global_event_age: int
    # additional evaluation-only bookkeeping as required
```

Only `PublicEvent` fields may enter a recurrent model or online comparator. A symbolic comparator may receive an opaque key identifier solely as an alternative address; document that representational advantage. Neural models receive key vectors only. Query targets and private metadata enter the loss or evaluator after predictions have been emitted, never the state update, gate features, input normalization, checkpoint selection beyond permitted validation, or an online test-time optimizer. No query answer is fed back into the memory. `PAD` performs an identity transition and contributes no loss or metric.

### 3.3 Key representations

Primary configuration: `K=32`, `V=16`, `d_k=64`. Draw each episode's codebook independently from a standard Gaussian and normalize every row to unit L2 norm. Use one codebook for that episode only. The same stream and codebook are supplied to all methods. Codebook identity, key IDs, and episode seeds are not trainable features. Values are represented by the fixed one-hot vector `e_v` in R^V.

An orthogonal-code diagnostic samples `K <= d_k` orthonormal vectors using QR decomposition with a deterministic sign convention. It isolates policy behavior from associative interference. Stress tests use `K=64` and `K=128` at fixed `d_k=64`, including nonorthogonal keys; do not silently increase capacity for larger workloads. Optionally evaluate clustered keys with pairwise correlations controlled by a documented parameter.

Generate codebooks with a dedicated RNG independent of transition scheduling. Verify unit norms and train/validation/test seed disjointness.

### 3.4 Observation scheduler

Use a per-key stochastic process whose transition hazard is measured in observations of that key, not in total stream events.

1. Warm up every key using two observations of its initial stable value, in two independently shuffled passes. No changes are allowed during warm-up. Warm-up observations update memory normally; no scored queries are emitted.
2. Select the next observation key uniformly at random among `K` keys (unless a stress configuration specifies a different visitation distribution).
3. If `mode[i] == temporary` and `remaining[i] > 0`, emit the temporary value and decrement `remaining[i]`. If `remaining[i] == 0`, emit the stable value and return to normal mode. Do not initiate another transition on that reversion observation.
4. Otherwise, in normal mode, sample a categorical outcome: permanent change with probability `p_perm`, temporary start with probability `p_temp`, ordinary stable observation with remaining probability. For a permanent change, set `stable[i]` and `current[i]` to a new value and emit it. For a temporary start, draw a new value and duration `D >= 1`, emit the temporary value, set `remaining[i]=D-1`, and mark the key temporary. For an ordinary observation emit its stable value. Update `current[i]` on every emission, increment the local observation counter, and record transition metadata. A permanent-change age is 1 at its first emission and increases on subsequent observations of that key until the next permanent change; flag an intervening temporary override separately.
5. After every observation, independently emit a query with probability `p_query`. The queried key is the just-observed key with probability 0.5, otherwise a uniformly sampled key. Select query kind independently with probability 0.5 for each of current and stable. Query targets are `current[query_key]` or `stable[query_key]` respectively. Neither query selection nor event encoding may depend on hidden change type, future duration, or the model prediction.
6. Continue until the requested number of public events, counting both observations and queries and including warm-up, has been emitted. If the final event slot is consumed by an observation, omit its optional query. Never reset the memory mid-episode.

Initialize `current[i]=stable[i]` internally, but require the full warm-up before scored queries so every target has been observed. If an episode length cannot accommodate warm-up plus scored queries, reject the configuration. Train and evaluation RNG streams must be independent. Use separate RNG substreams for codebook, key selection, transitions, durations, queries, and observation noise if enabled.

### 3.5 Environment configurations

The default environment is noiseless. Noise is a separate robustness experiment; do not introduce noise into the main environment because the definition of current value would become ambiguous.

| Setting | K | p_perm | p_temp | Temporary duration D | p_query |
|---|---:|---:|---:|---|---:|
| ID (main) | 32 | 0.04 | 0.12 | Uniform integers 1..8 | 0.50 |
| Long bursts | 32 | 0.04 | 0.12 | Uniform integers 4..16 | 0.50 |
| High drift | 32 | 0.10 | 0.20 | Uniform integers 1..8 | 0.50 |
| Low drift | 32 | 0.01 | 0.04 | Uniform integers 1..8 | 0.50 |
| Sparse visitation | 64 | 0.04 | 0.12 | Uniform integers 1..8 | 0.50 |
| Capacity pressure | 128 | 0.04 | 0.12 | Uniform integers 1..8 | 0.50 |
| Skewed visitation | 32 | 0.04 | 0.12 | Uniform integers 1..8 | 0.50 |

For skewed visitation, sample keys with probabilities proportional to rank^-1.2 after randomly permuting ranks per episode. All non-ID environments are held-out distribution shifts, not part of the default training or tuning set. The core claim concerns horizon extrapolation under ID transition statistics; distinguish this from generalization under shifts in volatility, burst duration, or capacity.

The warm-up cost grows with K. At training lengths 256 and 512 use K=32; evaluate capacity stress only at lengths 1,024 and above. During long evaluation, stationary changes continue throughout; never generate a short stream and pad or repeat it to mimic a long stream.

### 3.6 Identifiability and paired-prefix controls

A temporary override and a permanent change can emit identical observations for the same key. Before their histories diverge, a causal model cannot identify which branch it occupies with certainty. This is an intended uncertainty, not label noise to remove.

Implement a deterministic paired-prefix suite: construct two episodes that share the same key codebook, initial stable value, distractors, queries, and first `m` changed observations, with one branch temporary and the other permanent. Their stable targets differ after the first change. Their predictions and recurrent states must be identical before the first different public event, regardless of private labels. Vary `m=1,2,4,8`. Measure prediction confidence and error against an equally weighted branch mixture. Do not claim perfect early change detection or compare a causal predictor against a future-aware oracle as if both had the same information.

A separate targeted evaluation suite deterministically creates a temporary burst, a permanent change, isolated distractors, and a long idle gap for a designated key. Insert queries on a fixed schedule independent of the branch label. These streams provide adequately populated event-aligned diagnostics; do not mix their scores into the natural-stream primary metric.

## 4. Neural memory architecture

### 4.1 Tensor conventions

Use row-batched vectors and explicit matrix dimensions. For batch size B:

| Symbol | Shape | Description |
|---|---|---|
| k | [B, d_k] | unit key vector |
| v | [B, V] | one-hot observed value |
| F | [B, V, d_k] | fast memory |
| S | [B, V, d_k] | slow memory |
| E | [B, 1, d_k] | bounded key-addressed evidence trace |
| g | [B, 1] | scalar consolidation gate |

`F`, `S`, and `E` start at zero for every independent episode. They are recurrent tensors, not optimizer parameters. Persist all three between events within an episode. Store them in float32 in the reference implementation. All methods using these banks have `2*V*d_k + d_k = 2,112` recurrent float elements (8,448 bytes per stream in the default setting), excluding constant codebooks, weights and transient workspace. Report actual allocated and logically used bytes; the codebook is shared environment input, not hidden model memory.

### 4.2 Delta update primitive

For memory matrix M, unit key k, target v, write strength beta in [0,1], and optional retention alpha in [0,1]:

```text
M0 = alpha * M
r  = M0 @ k
M' = M0 + beta * (v - r) outer k
```

The alpha=1, beta=1 update gives exact immediate recall of the written value for that key in real arithmetic. Orthogonal key updates do not alter each other's reads when alpha=1. Nonorthogonal keys can interfere. Use alpha=1 in the main two-bank comparison to isolate consolidation; learned decay is a separate baseline.

```python
def read(M, k):
    return torch.einsum('bvk,bk->bv', M, k)

def delta_write(M, k, v, beta, alpha=1.0):
    M0 = M * alpha if isinstance(alpha, (int, float)) else M * alpha[..., None]
    residual = v - read(M0, k)
    return M0 + beta[..., None] * residual[..., None] * k[:, None, :]
```

`beta` and tensor `alpha` have shape `[B,1]`. Avoid in-place tensor mutations that invalidate gradients. Use an explicit observation mask to select the new state only on OBSERVE events. Use functional state updates so batched streams, padding, and independent reference runs remain equivalent. Do not apply global decay on queries or padding in any comparator.

### 4.3 Fast memory

On an observation, compute the pre-write read `f = F @ k`. Update `F` with beta=1 and alpha=1 using the observed one-hot value. For a current query, return `logits = tau * (F @ k)` where `tau=8.0` is a fixed common logit scale. Do not apply a softmax before cross-entropy. Report top-1 accuracy and NLL; use the same scale for the shared-memory neural comparisons. Ties follow deterministic `argmax`; optionally report tie frequency.

The fast memory is identical across all principal two-bank methods. Current-query accuracy should therefore be numerically identical for them under a common stream; this is a verification invariant, not evidence that the learned gate independently improves fast adaptation.

### 4.4 Evidence trace

The gate needs causal evidence about whether the same value has been observed repeatedly. Avoid an unbounded history buffer or exact per-key lookup in the proposed neural architecture. Maintain a single scalar delta-memory trace E sharing the key addressing mechanism.

For an observed value with one-hot encoding v, compute the following before any fast/slow write:

```text
f = F @ k
s = S @ k
m_f = clip(dot(v, f), 0, 1)
m_s = clip(dot(v, s), 0, 1)
r_old = R * clip(E @ k, 0, 1)
r_new = clip(1 + m_f * r_old, 1, R)
```

Use `R=16` for the default experiment. In the ideal exact-address case, `m_f` is one for a repeated value and zero for a changed value, so `r_new` counts consecutive equal observations up to R. With interference it is only a soft evidence estimate; do not call it an exact counter. Update `E` with beta=1, alpha=1 and scalar target `r_new/R`. Do not update E on queries. Compute the evidence from the old fast memory, not the already-written memory; otherwise every new observation would appear to confirm itself.

For an observation, construct a 7-dimensional feature vector:

```text
z = [m_f,
     m_s,
     clip(||v-f||_2 / sqrt(2), 0, 2) / 2,
     clip(||v-s||_2 / sqrt(2), 0, 2) / 2,
     r_new/R,
     clip(max(f), 0, 1),
     clip(max(s), 0, 1)]
```

No input includes key ID, absolute timestep, sequence length, future observation count, latent mode, duration, stable label, or query target. The features are bounded and use no batch-dependent normalization. There is no GRU or recurrent hidden state in the gate beyond the explicitly accounted evidence trace.

### 4.5 Learned consolidation

Use the smallest practical learned controller:

```python
self.gate = nn.Sequential(
    nn.Linear(7, 32),
    nn.SiLU(),
    nn.Linear(32, 1),
)
```

The gate has 289 trainable parameters. Initialize the first layer with PyTorch's default initialization under the recorded training seed; initialize the final layer weights from a normal distribution with std=0.01 and bias to `logit(0.25)`. The initial write strength is approximately 0.25. Define `g = sigmoid(gate(z))` and update `S` using the same observed value, beta=g, alpha=1. For a stable query return `tau * (S @ k)`.

The fast memory provides evidence about recent observations. The slow memory receives a selectively weighted copy of the observed value; it does not receive a ground-truth persistent label. The architecture learns when to write, not an independent value encoder or an arbitrary prediction shortcut.

Do not detach S between events within a training segment. The gate must receive a gradient through its effect on future query predictions. F and E have no trainable parameters in the primary design and may be computed without autograd, but gradients through S-derived gate features must remain intact. No gate regularization or auxiliary hidden-mode supervision in the main method. An optional budget-matched write penalty is a separate preregistered ablation, not a default objective.

### 4.6 Event ordering and API

```python
class OnlineMemory(nn.Module):
    def initial_state(self, batch_size, device) -> MemoryState: ...
    def step(self, event_batch, state) -> tuple[Tensor, MemoryState, dict]: ...
    def forward(self, public_events, state=None) -> tuple[Tensor, MemoryState, dict]: ...
```

`step` returns logits `[B,V]` and a new state. Only query logits are scored; use zeros for non-query events. Diagnostics such as gate value and residual norm are returned separately and may not influence future steps except through declared state tensors. `forward` is exactly repeated application of `step` in temporal order; it must accept an initial state for chunked inference. The public event batch contains only allowed fields. Pass private labels in a separate data structure to the trainer/evaluator.

For each event: read from old state; calculate candidate features on observations; compute gate; compute candidate E, F and S; select updates with the observation mask; emit query logits from the unchanged state for query rows. Mixed event types in a batch are permitted. Avoid invalid one-hot indexing on query rows: clamp or replace sentinel values before one-hot and ensure those candidate writes are masked. Padding must not modify any state or metric.

## 5. Baselines and ablations

### 5.1 Principal matched-memory baselines

Every method in this group uses the identical F/S/E shapes, same readout, same key vectors, same evidence-trace recurrence, same alpha=1, and same observation/query streams. Only the slow write gate differs. All gates use observations available at that event. Even when a gate does not consume E, retain the allocation in the matched-state experiment and report unused state separately.

| ID | Gate g | Selection |
|---|---|---|
| `dual_fixed` | constant c | c in {0.03,0.1,0.25,0.5,1.0} |
| `dual_surprise` | sigmoid(a + b * residual_s) | c0 in {0.1,0.25,0.5}; a=logit(c0); b in {-8,-2,2,8}; residual_s=feature z[3] |
| `dual_evidence` | sigmoid(a * (r_new - h)) | h in {1.5,2.5,4.5,8.5}; a in {1,4} |
| `dual_threshold` | 1 if r_new >= h else 0 | h in {1,2,4,8} |
| `dual_instant` | learned 7→32→1 MLP | set only evidence feature z[4] to zero; train identically |
| `sediment` | learned 7→32→1 MLP | all seven features; train identically |

Tune deterministic baseline hyperparameters on validation streams only. `dual_instant` is parameter-matched and the most direct test of the incremental value of the accumulated evidence signal. Because its remaining inputs include recurrent memory reads, it is not a memoryless model; characterize it as an instantaneous-feature controller, not as a controller with no historical information.

Optional stronger comparator `dual_hazard`: compute a causal per-key Bayesian posterior probability of a permanent change using the algorithm in §5.3; use a function of that posterior for slow writes. This uses additional symbolic state and is not part of the exactly matched-state comparison. It must be reported separately with bytes and assumptions if implemented.

### 5.2 Architectural context baselines

These establish what separate fast and slow memories buy. They are secondary to the gate comparison. Use the same key codebook and evaluation streams.

- `delta_single`: one V×d_k matrix, alpha=1, beta=1; both query types use the same read. A deliberately constrained structural baseline.
- `gated_delta_single`: one matrix with data-dependent alpha and beta, computed by a small MLP from observed-value agreement and residual features of that matrix. Train on the same joint query objective. Both query types use the same read. Record its smaller state budget; do not interpret a dual-bank win as a pure policy improvement.
- `delta_wide`: one V×(2*d_k) matrix using a deterministic, unit-normalized concatenation of k and a second independent key vector per key from a separate codebook substream. Match the two-bank matrix element count (E is absent). Both query types read the same memory. This controls capacity for a single-store architecture, not query-dependent readout expressivity.
- `dual_trainable_constant`: slow write strength is a single learned scalar `sigmoid(a)`, with a initialized to logit(0.25); train under the same loss. Separates learned global learning rate from learned per-observation selection.

For `gated_delta_single`, use features `[clip(dot(v,r),0,1), clip(||v-r||/sqrt(2),0,2)/2, clip(max(r),0,1)]`, a 3→32→2 MLP with SiLU, and sigmoid outputs alpha and beta; initialize final biases to logit(0.99) and logit(0.75), respectively. Apply decay only on observation events. No additional temporal state. The single-store comparisons are not claimed to reproduce full DeltaNet or Gated DeltaNet sequence blocks.

### 5.3 Strong symbolic causal baselines

The neural model must be compared with simple online algorithms rather than only weak neural variants. These are important for determining whether learning a gate is necessary for the specified environment.

**Exact key table with consecutive evidence (`table_threshold`).** For each opaque key ID maintain last observed value, committed stable estimate, and consecutive-run count capped at R. On a new observation, increment or reset the run count, update current estimate immediately, and commit the value to the stable estimate if run count >= h. Initialize committed estimate on the first observation. Tune h in {1,2,3,4,6,8,12,16} on validation. Report actual logical bytes (including counters and validity) and implementation allocation. This baseline is given exact key addressing, unlike the associative neural memory. It is a strong engineering reference; do not hide it if it wins or costs less memory.

**Exact causal Bayesian filter (`bayes_known`).** Use the known ID simulator transition law (p_perm, p_temp, uniform duration distribution) but no hidden labels, future events, or evaluation targets. Maintain a posterior per key over normal stable values and active temporary states. Define states:

- `N(s)`: normal, stable value s, current emitted value s.
- `T(s,u,r)`: stable s, temporary u != s, and r additional temporary observations remaining (r from 0 to D_max-1).

Initialize the posterior after the first observation to N(observed), since warm-up guarantees no change. At subsequent warm-up observations retain N(observed) without applying transition hazards; the comparator may use the shared deterministic warm-up convention (the first 2*K events), not hidden branch metadata. Outside warm-up, for an observation y of a key:

1. From N(s), ordinary transition has mass `1-p_perm-p_temp`, emits s, and remains N(s). A permanent transition chooses u != s uniformly, emits u, and enters N(u) with total mass p_perm. A temporary transition chooses u != s and duration d uniformly according to the configured duration prior, emits u, and enters T(s,u,d-1) with total mass p_temp.
2. From T(s,u,r>0), deterministically emit u and enter T(s,u,r-1). From T(s,u,0), deterministically emit s and enter N(s).
3. Keep only transitions whose emitted value equals y, sum masses into destination states, and normalize. Use float64 for the reference filter. Assert positive normalization under the modeled distribution; if a held-out stream has zero likelihood under the ID prior, apply a documented epsilon observation-likelihood smoothing variant (e.g. epsilon=1e-6 uniform across V) and report the smoothing and zero-support count. Prefer using the same smoothed filter for all OOD conditions rather than choosing it after observing results.
4. On stable queries sum posterior mass by s. On current queries sum posterior mass by emitted value (or use the latest observed value for the noiseless environment). Never update on queries.

For efficiency, implement observation-conditioned sparse transitions rather than a dense state-to-state matrix. Maintain `normal[K,V]` and `temp[K,V,V,D_max]` with impossible diagonal states zeroed. For ID, D_max=8. OOD evaluations use the frozen ID prior and duration support, with the predeclared smoothing; an optional environment-informed Bayesian filter is labeled separately as a simulator-aware oracle. `bayes_known` is causal, not clairvoyant, and has privileged knowledge of transition statistics. It is not expected to be beaten under the exact ID model on expected 0–1 stable-query loss. Compare it as a reference for irreducible uncertainty, not as a matched-memory competitor. Report its full recurrent state size and runtime.

**Latent oracle (`oracle`).** Return actual query targets from private metadata. Use only to validate metric plumbing and establish an unattainable perfect-information ceiling. Never use oracle outputs to train or tune sediment.

**Chance**: expected uniform accuracy 1/V=6.25%; NLL log(V). Report this analytical reference rather than sampling random outputs.

### 5.4 Mechanism ablations

Required if H1 has a positive pilot signal: `dual_instant`; `sediment_no_slow_features` (zero z[1], z[3], z[6]); `sediment_reset_trace` (set r_old=0 before each observation, keep other features); and an evaluation-only shuffled-evidence intervention. For the latter, use a seeded permutation across active observation rows within each event batch, replacing only z[4] supplied to the frozen gate, not the actual E update or key/value. Ensure at least two active rows; report intervention coverage. This intervention is off-policy and potentially out of distribution; interpret it alongside retrained ablations, not as standalone proof of causality.

A write-strength-matched constant intervention replaces each trained model's gate by its mean validation gate value. Compute this mean on validation observations, freeze it, and evaluate on test streams. It distinguishes dynamic selectivity from the average write rate. Compare permanent adaptation delay at matched temporary retention or matched mean write strength where possible. Do not tune a threshold against final test results.

## 6. Training protocol

### 6.1 Objective

For each segment, collect logits and targets for both query types. The primary optimization loss is the equally weighted mean of per-type cross-entropy:

```text
L = 0.5 * mean(CE(logits_current, target_current))
  + 0.5 * mean(CE(logits_stable, target_stable))
```

If a segment contains only one query type, use the available type's mean; if it contains no scored queries skip the optimizer update and record that occurrence. Current loss is constant with respect to the gate in the principal dual-bank architectures, so it does not drive gate learning; retain the same reporting and loss normalization across methods. The stable loss provides delayed credit through S. Do not supervise the consolidation gate with transition labels, future persistence, or an oracle posterior. Use no RL rollouts and no test-time gradient descent. The learned gate is optimized offline with supervised BPTT.

### 6.2 Default configurations

| Parameter | smoke | pilot | confirm |
|---|---:|---:|---:|
| K / V / d_k | 8 / 8 / 16 | 32 / 16 / 64 | 32 / 16 / 64 |
| Batch size | 4 | 16 | 16 |
| Training lengths | 64 | 256,512 | 256,512 |
| Optimizer steps | 4 | 128 | 384 |
| TBPTT segment length | 64 | 128 | 128 |
| Training seeds | 11 | 11,23 | 11,23,37,41,53 |
| Validation episodes / length | 4 / 64 | 32 / 512 | 64 / 512 |
| Eval episodes per horizon | 4 | 24 | 64 |
| Eval horizons (events) | 64,128 | 512,4096,16384 | 512,1024,4096,16384 |

All configurations use the ID environment except smoke, which uses smaller K and V. In pilot/confirm, sample an episode length uniformly from {256,512} per batch. A batch is a set of independent streams of that length. Process sequential segments of up to 128 events, carry the recurrent state forward, perform an optimizer update at each nonempty-loss segment, and detach all recurrent state tensors after that segment. A segment is not a new episode; the state is not zeroed. At the optimizer step cap, complete the current segment and discard any remaining episode suffix rather than exceeding the budget. For smoke use the specified length and ensure at least one query in the deterministic fixture.

This is truncated BPTT with a changing controller across segments during training. Evaluation always uses one frozen controller per checkpoint. Record the number of observed and queried events, actual optimizer steps, gradient truncation length, and any skipped steps. Include a full-episode BPTT validation/ablation at length 256, with matching processed-event budget, if truncation is suspected to limit delayed credit assignment. Do not claim credit assignment across arbitrary horizons; long-horizon evaluation tests extrapolation of a learned local update policy.

### 6.3 Optimizer and checkpointing

Use AdamW for learnable gate parameters only, learning rate 3e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=1e-4, global gradient norm clipping at 1.0. Use constant learning rate in the core experiment. For pilot/confirm choose validation checkpoint by minimum stable-query NLL at evaluations after steps 32, 64, 96, 128 (pilot) and every 64 steps plus final step (confirm). Resolve ties by earliest checkpoint. Evaluate the exact same validation streams for each checkpoint, start from zero recurrent state, use eval mode and `torch.no_grad()`. Store initial, best, and final checkpoints; initial checkpoint provides a useful untrained-gate reference.

All learnable comparators use the same seed-specific episode schedule, optimizer settings, step count and checkpoint-selection rule. Fixed policies are not trained; report training cost as zero and tune them on the same validation streams. The learned model has an offline fitting advantage relative to hand-coded policies; report this honestly and compare the learned constant and instantaneous MLP controls.

If the default optimizer fails to produce finite gradients or useful validation improvement, first verify the recurrence and objective. Any learning-rate sensitivity study is limited to {1e-3,3e-3,1e-2} on validation and must be recorded; either use the same selection allowance for all learned methods or retain the default as the confirmatory setting. Do not tune using final horizons or held-out shift environments.

### 6.4 State, checkpoint, and seed reproducibility

Store model and optimizer state dicts, update counter, config hash, training RNG states, episode IDs, segment offset, recurrent state if resuming mid-episode, and environment manifest hash. Alternatively support resume only at episode boundaries and clearly enforce it. Use a stable hash (SHA-256 or BLAKE2) to derive RNG seeds from `(master_seed, split, episode_index, stream_component)`; never Python's randomized `hash()`. Record exact git commit and dirty status, package versions and device metadata. Set deterministic algorithms where supported; record exceptions and numeric tolerance. Save tensors via PyTorch state dicts; load only trusted local artifacts.

## 7. Dataset partition and held-out protocol

There is no downloaded dataset. Generate immutable manifest files describing streams, codebooks and seeds; store hashes and optional compressed serialized fixtures. Derive independent namespaces for `train`, `validation`, `pilot_eval`, `confirm_test`, and `diagnostic`. Pilot results may guide decisions; `confirm_test` must remain untouched until the confirmatory configuration and baseline selection are frozen. If confirmatory test results are subsequently used to redesign a method, label that evaluation exploratory and register a new untouched seed namespace for another confirmation.

- Train: ID only, lengths 256 and 512, independent new episode/codebook each batch.
- Validation: ID, length 512, fixed episode IDs. Choose baseline hyperparameters, checkpoints, numerical settings and any permitted optimizer adjustments here. Do not choose settings based on OOD or longer confirmatory streams.
- Pilot evaluation: independent ID episodes at 512, 4,096, and 16,384 events. Use this split for the go/no-go diagnostic. It is not the final test.
- Confirmatory test: fresh ID streams at 512, 1,024, 4,096, 16,384 events. Use 64 independent streams per horizon shared by all methods and seeds. Generate one 16,384-event stream per episode and use its exact prefixes for shorter horizons; choose independent episode seeds across split namespaces. This pairs horizon comparisons and ensures the short stream is genuinely the prefix of a long stream.
- OOD: fresh held-out stream IDs for each stress environment in §3.5, evaluate at 4,096 and 16,384 events. Report ID and each shift separately.
- Diagnostic: paired prefixes, controlled bursts, orthogonal keys, and analytical fixtures. Use independent IDs from confirmatory streams. Distinguish fixtures inspected during implementation from held-out diagnostics.

Test that identical seed and config reproduce the same event bytes and codebook; prefix consistency must hold because generation uses the same per-episode seed independent of requested horizon. For every episode and query, compare methods on the identical public stream and target sequence; store a stream hash and assert it on result aggregation.

## 8. Evaluation and metrics

### 8.1 Primary endpoint

The primary endpoint is stable-query accuracy over the final quarter of each 16,384-event ID stream (event indices 12,288..16,383 with zero-based indexing). Calculate accuracy per episode and macro-average over episodes; exclude episodes without any relevant query and report coverage. Then average across learned training seeds. Use the best principal simple baseline selected by validation stable-query accuracy (tie break by NLL, then lexicographic config ID) from `dual_fixed`, `dual_surprise`, `dual_evidence`, `dual_threshold`, and `dual_trainable_constant`. Freeze its identity/config before final evaluation. Also compare sediment directly to `dual_instant` and report all baselines, including stronger symbolic ones.

The terminal window prevents initial high accuracy from hiding late degradation. Report full-stream accuracy and all fixed horizon windows as secondary outcomes. Use exact denominators; do not average batch means with unequal query counts accidentally. Retain both per-episode macro and query-weighted micro accuracy and label them.

### 8.2 Stability and plasticity endpoints

For stable queries, stratify according to simulator-only metadata at query time. Strata may overlap: permanent-change age and temporary/reversion status are independent axes. For permanent adaptation curves also report a subset with no intervening temporary override. At a minimum:

- stable regime (no active temporary emissions); distinguish initial/ordinary from recent permanent changes;
- active temporary override (including state after its last temporary emission but before observed reversion);
- post-reversion, binned by local observations since the reversion;
- post-permanent change, binned by local observations since the change: 1, 2, 3–4, 5–8, 9–16, 17+;
- age since last observation of the queried key: 0–15, 16–63, 64–255, 256+ global events.

Report stable-target accuracy during active temporary overrides as temporary retention; report current-target accuracy during those overrides as rapid tracking. The latter is an invariant among shared-F baselines. For permanent adaptation, report stable accuracy by local observation age, as well as a targeted-suite adaptation delay: number of changed-value observations required for the stable prediction to become correct and remain correct at the next two scheduled probes. A delay not observed before the probe window ends is right-censored; report censoring fraction and restricted mean delay over a fixed 16-observation window (cap unrecovered cases at 16), not the average of successful cases alone. Include NLL, wrong-old-value rate, and recovery curves after temporary reversion.

In the targeted suite, emit a stable query after each designated key observation, and insert a fixed number of distractor observations between designated key observations. Branch type must not alter query schedule. Evaluate at least 128 paired cases per burst length, with burst lengths {1,2,4,8,16} and distractor counts {0,8,32}; use fresh seeds for held-out diagnostics. Use the same stream for each model. For permanent branches continue the new value for at least 16 designated observations. For temporary branches revert after D observations. Keep the distractor count, identities, and values matched across branches until divergence.

### 8.3 Long-horizon measurements

Compute stable and current accuracy for each fixed horizon and each quarter of the maximum-length stream. Report:

- `horizon_drop = A_stable(final_quarter_16384) - A_stable(final_quarter_512)`; negative values denote degradation.
- Accuracy versus global event age and local observation age.
- Slow-state Frobenius norm and per-key read residual quantiles at fixed log-spaced checkpoints (e.g., 128,256,...,16384).
- Gate saturation fraction (`g<0.01`, `g>0.99`), mean gate value, and write mass `sum(g)` per 1,000 observations.
- Per-transition gate distributions using private metadata only after inference: ordinary, temporary start/continue/reversion, permanent start/continue. Treat a difference between temporary and permanent starts as suspicious unless public histories differ; compare paired-prefix values exactly.
- Query accuracy in each cumulative horizon and terminal quarter. A flat curve under a stationary workload alone is not evidence of retention of the same fact across 16,384 events; the idle-gap diagnostics below are necessary for that claim.

**Long idle-gap diagnostic:** write a target key to a stable value using 4 or 8 observations, then omit that key for `G` public observation events (`G` in {32,128,512,2048,8192}), with all distractor writes confined to other keys. Query the target's persistent value after the gap. Include a paired no-gap control, and a matched temporary-override case before the gap. No repeated target observations or intervening query feedback. Use fixed K and codebook, report orthogonal and nonorthogonal versions. This distinguishes survival of an individual memory from merely reaching a stationary stream-level accuracy.

### 8.4 Calibration and computational cost

For neural methods report NLL and multiclass Brier score in addition to accuracy. Use softmax of the fixed-scale logits. For symbolic tables report accuracy; probability metrics require an explicit common smoothing/calibration scheme selected on validation, or mark them not applicable. The Bayesian filter returns a calibrated model posterior under its assumptions; use a small common floor (1e-12) before log for numerical reporting, renormalize, and document it. Report expected calibration error with 10 equal-width confidence bins as a secondary descriptive measure.

Record trainable parameter count, persistent recurrent bytes per stream, maximum allocated GPU memory, CPU RSS if available, observed events/s, query events/s, and total wall and GPU device time. GPU timings require warm-up and synchronization; do not infer speedup from parameter counts or update frequency. Training graph memory and recurrent inference memory are different quantities. Record optional optimizations and hardware. All comparisons involving cost must state batch size and precision.

## 9. Statistics and interpretation

Use paired episode-level comparisons because all methods see the same streams. Do not treat individual queries in a stream as independent samples. Report means, per-seed values, paired differences in percentage points, and 95% confidence intervals. For learned methods use a two-way bootstrap over training seed indices and shared episode indices, resampling each axis independently with replacement and preserving model pairing; for fixed methods broadcast their episode scores across learned seeds for the difference computation. Use 5,000 bootstrap draws and a fixed statistics RNG seed. For horizon comparisons preserve the common prefix episode pairing. With two pilot seeds, treat intervals as exploratory; even five confirmatory seeds give limited evidence about seed variability. Do not overstate statistical precision.

Predeclare the following practical effect thresholds (not universal scientific standards):

- H1 supported if primary accuracy exceeds the validation-selected principal baseline by at least 2 percentage points and the paired 95% interval excludes zero. Report the result against each baseline and specifically whether the exact symbolic table or Bayesian reference is stronger.
- H2 supported if temporary retention improves by at least 2 percentage points in the targeted suite and restricted mean permanent-adaptation delay is no more than one designated-key observation worse than the primary comparator; report uncertainty and the full trade-off curves. The shared fast bank is not an independent H2 success condition.
- H3 supported if the full gate beats the retrained instantaneous-feature ablation on the primary endpoint with a positive paired interval; report reset/shuffle and constant interventions as supporting evidence. If only the shuffle intervention worsens performance, mechanism evidence is insufficient.
- H4 supported if the primary advantage holds at 16,384 events, the advantage is not confined to early windows, and idle-gap retention and horizon curves show the limits of the policy. If performance is low for every model, distinguish memory capacity failure from consolidation failure using the orthogonal-key diagnostic.

Report H1 as the single primary hypothesis test. Treat H2–H4 and multiple OOD conditions as secondary/exploratory unless additional multiplicity procedures are registered in advance. An effect smaller than the threshold is practically inconclusive even if statistically distinguishable; intervals overlapping zero do not establish equivalence. If claiming equivalence, preregister an equivalence margin and use appropriate interval/testing methods. Do not require a positive result to mark the implementation complete.

A learned policy may simply approximate a deterministic persistence threshold. If it does, quantify that fact rather than inventing a more complex controller. If the Bayesian comparator wins, discuss that known dynamics permit principled filtering and compare cost and robustness to prior misspecification. If the neural method beats matched-memory baselines but loses to a cheaper exact-key table, report the advantage as limited to distributed associative memory; do not claim general superiority over online memory algorithms.

## 10. Verification and acceptance tests

Implement CPU tests before expensive runs. Use float64 analytical tests for equations and float32 tests with explicit tolerances (typically atol=1e-5, rtol=1e-5 for short sequences). Require all core tests to pass; failing tests invalidate affected experimental results.

| Test | Required invariant |
|---|---|
| Generator initial state | All keys observed twice before the first scored query; initial values independent of codebook |
| Temporary duration | Exactly D temporary emissions for a key, then observed reversion; interleaving unrelated keys does not consume D |
| Permanent transition | Stable and current update together; stable persists across later ordinary emissions |
| Query causality | Queries never modify environment or model state; target matches latent state at that event |
| Metadata exclusion | Mutating private labels and transition metadata cannot change forward predictions, state, or gate values for identical public inputs |
| Prefix consistency | A generated short stream equals the exact prefix of a longer stream with the same seed/config |
| Paired ambiguity | Identical public prefixes produce identical predictions and gates even when private stable targets differ |
| Exact delta write | alpha=1, beta=1 writes desired value for unit key; beta=0, alpha=1 is identity |
| Orthogonal interference | Updating one orthogonal key does not change other reads; nonorthogonal cross-talk matches analytical update |
| Evidence trace | Exact-address repeated values increase r up to R; a changed value resets r to 1; old F is used |
| Gate bounds | 0<=g<=1; all features finite and within documented bounds |
| Event masks | QUERY_CURRENT, QUERY_STABLE and PAD leave every recurrent tensor unchanged |
| Batch isolation | Batched outputs equal independent per-stream execution; reset of one episode cannot contaminate another |
| Chunk equivalence | Uninterrupted and chunked evaluation with carried state produce identical results within tolerance |
| Backpropagation | A later stable-query loss produces finite nonzero gate gradients after a prior observation; no private label in forward graph |
| Detach semantics | State is numerically preserved after detach; gradients do not cross a TBPTT boundary |
| Shared fast state | All principal dual-bank variants produce identical current logits on the same stream |
| Bayesian filter | Posterior normalizes; enumerate a tiny V=2,D=2 case by brute force and compare posterior after each public observation |
| Metrics | Hand-coded tiny fixtures produce exact correct denominators, bin membership, terminal windows, and censoring |
| Manifest separation | No episode ID or derived seed collisions between split namespaces; method stream hashes match |
| Reproducibility | Same CPU seed/config yields identical fixtures and matching training outputs within tolerance |
| Long stability | No NaN/Inf in recurrent states, gate features, logits or metrics over at least one 16,384-event smoke stream |

Add a `torch.autograd.gradcheck` for the delta primitive and a small differentiable gate path in float64; test points away from clip boundaries. Test gradient flow with a nondegenerate fixture (a write followed by a stable query whose prediction is wrong). Include a tiny overfit test with repeated observations and queries, demonstrating a decrease in stable-query loss; this is an implementation sanity check, not evidence supporting H1.

Verify the learned controller does not receive key identities or absolute timestamps indirectly through the collator. Verify evaluation with `torch.no_grad()` and frozen model parameters by comparing the parameter checksum before and after a full stream. Verify that models do not carry hidden state between independent evaluation episodes. Add test coverage for K>d_k in random-key mode, invalid orthogonal config, zero query rows, missing config fields, and censored event windows.

## 11. Execution and compute control

Expose a single CLI, installable with `pip install -e '.[dev]'`. Commands below define the required interface; implement arguments as specified and document any additional flags. A run ID must resolve to one immutable manifest and configuration.

```bash
python -m sediment.cli verify --config configs/smoke.yaml
pytest -q
python -m sediment.cli profile --config configs/pilot.yaml --device auto
python -m sediment.cli manifest --config configs/pilot.yaml --split pilot_eval --out artifacts/manifests/pilot.json
python -m sediment.cli train --config configs/pilot.yaml --model sediment --seed 11 --out artifacts/pilot/sediment/11
python -m sediment.cli tune --config configs/pilot.yaml --out artifacts/pilot/baselines
python -m sediment.cli run --config configs/pilot.yaml --out artifacts/pilot
python -m sediment.cli freeze --config configs/confirm.yaml --pilot artifacts/pilot --out artifacts/confirm/protocol.json
python -m sediment.cli run --config configs/confirm.yaml --protocol artifacts/confirm/protocol.json --out artifacts/confirm
python -m sediment.cli report --input artifacts/confirm --out artifacts/confirm/report
```

`verify` runs deterministic analytical checks and a small training/evaluation cycle. `profile` measures generator throughput, forward-only and BPTT throughput, memory, and projects the complete run cost from measured counters. `manifest` generates deterministic split manifests. `train` fits one learned model. `tune` evaluates registered deterministic baseline grids on validation and stores frozen selections. `run` orchestrates registered methods and seeds, evaluates the permitted split, and resumes completed artifacts without overwriting them. `freeze` writes the confirmatory protocol, thresholds, split IDs, method configs and SHA-256 hashes before confirmatory test access; reselect deterministic baselines on confirm validation only if this rule is recorded in the frozen protocol and selection finishes before test access. `report` aggregates raw outputs and produces tables and figures without rerunning or tuning models.

The reference model is intentionally much smaller than a language model: a few hundred trainable gate parameters and small matrix states. No LLM training or inference is required. A Python loop over events can dominate runtime, especially on GPU; profile CPU and GPU rather than assuming acceleration. Batch episodes, avoid Python per-key loops in the neural model, and avoid per-event device-to-host transfers. Generate streams on CPU and transfer batched tensors. Log sampled diagnostics or aggregate them online rather than storing all recurrent matrices at every event.

Use a measured-cost cap for the exploratory experiment: target at most 3 GPU-device-hours total for the pilot (or comparable documented CPU resources); default confirmatory GPU cap 12 device-hours. These are resource limits, not measured runtime forecasts or project timelines. Compute the projected cost including baseline tuning, all training seeds and evaluation; use sequential execution unless explicitly provisioned for concurrency. If the grid exceeds the cap, before examining final tests reduce validation grid or pilot episode count, use optimized equivalent inference, or record the experiment as incomplete. Preserve the main long horizon and the core matched baseline comparisons; do not silently drop difficult conditions. Never increase the budget automatically to obtain a positive result.

Optional optimization: compile fixed-length blocks of the recurrence or implement a fused kernel, keeping the reference implementation as the source of truth. The nonlinear dependence of the gate on the slow state makes a generic associative parallel scan invalid unless equivalence is proved. Require forward, backward, and chunked equivalence tests for any optimized path. Default to float32 recurrent state; mixed precision is an explicit, separately verified experiment. Evaluation must hold memory bounded in horizon: store only recurrent state and bounded metric accumulators in the online model; output logging and simulator data storage are external to the model and separately accounted.

### 11.1 Pilot decision rules

The pilot is exploratory and must use only `pilot_eval`. First require valid streams, finite training, nonzero stable-query gradients, and a strong table/Bayesian reference on controlled cases. If the model fails even on orthogonal keys, diagnose policy/implementation rather than spending compute on scale. If all associative methods fail under nonorthogonal keys but work with orthogonal keys, report a capacity/interference issue and optionally register a larger fixed key dimension before the confirmatory protocol is frozen; rerun every matched method. If the learned method shows no consistent improvement over the tuned evidence baseline or learned instantaneous gate, a negative result is acceptable; do not add architectural complexity simply to rescue the hypothesis. Expand to confirmatory runs only if the pilot resolves an interesting question worth confirming, including a robust apparent null or a meaningful failure mode.

## 12. Required outputs

Use machine-readable artifacts for every run. Minimum files:

```text
artifacts/<run_id>/
  config.resolved.yaml
  manifest.json
  metadata.json
  checkpoints/{initial,best,final}.pt     # learned methods only
  train_metrics.jsonl
  validation_metrics.jsonl
  eval_episode_metrics.jsonl
  eval_stratum_metrics.jsonl
  gate_summary.jsonl
  resources.json
  failures.jsonl
```

Every metric record includes schema version, run ID, method/config ID, seed, split, environment, episode ID, horizon, window bounds, numerator, denominator, metric name, and value where applicable. For latency statistics include censoring status and probe counts. Store a stream hash per episode. `resources.json` includes hardware, precision, event counts, parameter counts, persistent bytes, peak allocation, device time and wall time. `failures.jsonl` records exception, configuration, and whether a failure is implementation, numerical, resource, or scientific. A skipped run is not a zero-scoring run. Avoid logging private labels in training input artifacts; evaluator outputs may include labeled strata and explicit provenance.

Generate these figures from actual outputs only:

1. Stable-query accuracy and NLL versus horizon, with seed and paired-episode uncertainty where applicable.
2. Terminal-quarter primary comparison across all methods; include exact table and causal Bayesian reference with state-size distinctions.
3. Temporary retention and permanent adaptation curves; highlight the stability–plasticity trade-off.
4. Long idle-gap retention versus gap length for orthogonal/nonorthogonal keys.
5. Gate value versus consecutive evidence, conditioned on observed agreement and post-hoc transition type; paired-prefix predictions before/after divergence.
6. Ablation comparison and mean-write-matched constant control.
7. Accuracy versus state bytes and measured evaluation throughput; distinguish symbolic from associative representations.
8. OOD environment results and capacity/visitation stress outcomes.

The final report must state the exact question, protocol version, hypotheses, method differences, all baseline results, uncertainty, failure cases, and conclusions supported by measured evidence. Include the most competitive simple alternative even if it defeats sediment. Do not fabricate plots or results when experiments are incomplete. Record limitations: synthetic supervision and explicit current/stable query types; fixed key/value representations; known stationary training hazards; approximate associative interference; bounded evidence trace; truncated BPTT; and no empirical validation on natural-language foundation models or full-weight continual learning.

## 13. Completion criteria

The project is implementation-complete when the repository installs, all verification tests pass, the reference models and strong causal baselines run on the same deterministic streams, the smoke and pilot CLI paths produce valid artifacts, the frozen confirmatory protocol can execute without manual metric changes, and the reporting pipeline reconstructs results from raw artifacts. If resource limits prevent executing some confirmatory conditions, report exactly which conditions remain unexecuted. The research hypothesis is evaluated separately using §9. A valid negative result is not an implementation failure.

Do not introduce agents, external retrieval services, pretrained LLMs, reinforcement learning, multi-layer language modeling, custom kernels, or natural-language benchmarks into the required scope. The controlled experiment should establish whether learned consolidation is useful before any such extension is justified.
