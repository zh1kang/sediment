# sediment report: confirm

## Question and protocol

> The central question is whether a learned consolidation policy can distinguish transient changes from persistent changes and retain that ability over streams substantially longer than those used during training.

- Protocol version: `1.1.0`; schema version `1.0.0`.
- Protocol amendment: `amendments/1.1.0.md`; development variants: `amendments/1.1.0-variants.md`.
- Run ID: `confirm_20261204T165558Z_60724ce_1377b66e`; configuration hash `1377b66e43ef6f5a929798b3cb4fb0a48365f46c86c0822b01c70a9bf5307d14`.
- Manifest hash: `a847e5a0dac7f7a8c433e062c8b52275bd1335d3f18252ad39defdda28786f01`; selection hash `1fb5dfb11119fc72b7660ee766e4339ec4683d1a484109218ff6a96eec9a5818`.
- Git state of the run invocations (commit, dirty): [('60724ce7d3197b36bb8bd7c44e57f8036adcf0d6', False)].
- Frozen protocol: `6995c9207549987066c9b91f3dfd2975067761e6673a50221f84ed8ce496fcc0`.
- Evaluation split: `confirm_test`; status: confirmatory.
- Training seeds: [11, 23, 37, 41, 53]; bootstrap: 5000 draws, two-way over seeds and episodes, statistics seed 20260101 (decision rules from protocol.json).
- Proposed method: `sediment_twopath`. Principal baselines: `dual_novelty__g_hi=0.2__g_lo=0.03` (long selection, the H1 comparator) and `dual_fixed__c=0.03` (original selection). Rule: maximum validation stable-query episode-macro accuracy; tie-break minimum validation stable-query episode-macro NLL; then lexicographic config_id.
- Development gate (amendment section 7): passed on pilot `pilot_20261204T082635Z_58ea904_b8d5068c`. `sediment_twopath` is the proposed method of this run.
- Evaluation units: 898 of 898 complete.

## Hypotheses and verdicts

- H1: At a matched recurrent state budget, a learned history-dependent consolidation policy improves persistent-value recall relative to fixed-rate, surprise-dependent, and evidence-threshold consolidation policies on held-out long streams.
- H2: The improvement is not obtained solely by suppressing slow-memory writes. The learned policy also incorporates permanent changes with comparable or lower adaptation delay.
- H3: The improvement depends on evidence accumulated across observations rather than only instantaneous prediction error. Removing or disrupting the evidence trace reduces the advantage.
- H4: A gate trained on streams of at most 512 events retains a measurable advantage at 4,096 and 16,384 events, without positional features, extra inference-time optimization, or recurrent state resets.

Protocol 1.1.0 (amendment section 5): H1 compares `sediment_twopath` with the long-selected principal `dual_novelty__g_hi=0.2__g_lo=0.03`. H1 is the single primary hypothesis test. All other rows are secondary and exploratory.

| hypothesis | scope | comparison (A - B) | status | estimate and 95% CI | rule | absent |
|---|---|---|---|---|---|---|
| H1 | primary | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | supported | +2.75 pp [2.15, 3.36] | A - B >= 2.0 pp and the 95% CI above 0; a CI above 0 with a smaller estimate is practically inconclusive | none |
| H1-orig | secondary | sediment - dual_fixed__c=0.03 | supported | +8.60 pp [7.81, 9.34] | A - B >= 2.0 pp and the 95% CI above 0; a CI above 0 with a smaller estimate is practically inconclusive | none |
| H1-sed-long | secondary | sediment - dual_novelty__g_hi=0.2__g_lo=0.03 | not_supported | -2.37 pp [-2.83, -1.92] | A - B >= 2.0 pp and the 95% CI above 0; a CI above 0 with a smaller estimate is practically inconclusive | none |
| H1-rule/dual_twopath_rule | secondary | sediment_twopath - dual_twopath_rule__h=9 | descriptive | +1.75 pp [1.11, 2.39] | descriptive: estimate and 95% CI, no decision threshold | none |
| H1-rule/table_refute | secondary | sediment_twopath - table_refute__h=9 | descriptive | -7.19 pp [-7.78, -6.63] | descriptive: estimate and 95% CI, no decision threshold | none |
| H2 | secondary | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | not_supported | retention +39.39 pp [37.73, 40.99]; delay 10.593 [9.861, 11.265] | temporary retention >= 2.0 pp and restricted mean delay at most +1.0 observation | none |
| H3 | secondary | sediment_twopath - sediment_twopath_noevid | not_supported | +0.18 pp [-0.02, 0.40] | 95% CI above 0 and estimate >= 1.0 pp; a smaller positive estimate is practically inconclusive | none |
| H3-mix | secondary | sediment_twopath - sediment_twopath_nomix | supported | +5.75 pp [5.28, 6.24] | 95% CI above 0 and estimate >= 1.0 pp; a smaller positive estimate is practically inconclusive | none |
| H3-orig | secondary | sediment - dual_instant | practically_inconclusive | +0.13 pp [0.03, 0.23] | 95% CI above 0 and estimate >= 1.0 pp; a smaller positive estimate is practically inconclusive | none |
| H4 | secondary | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | supported | final quarter 4096: +2.29 pp [1.33, 3.23]; final quarter max: +2.75 pp [2.15, 3.36]; later windows Q2 2.45 pp, Q3 2.47 pp, Q4 2.75 pp | 95% CI above 0 in the final quarter at [4096, 16384] events and Q2, Q3, Q4 differences above 0 at the maximum horizon; supported only if H1 is supported | none |
| equivalence | secondary | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | not_shown_equivalent | +2.75 pp [2.15, 3.36] | 95% CI of the difference inside [-2.0, +2.0] pp | none |

A hypothesis is incomplete if an expected record of its endpoint is absent (section Completeness). H4 can be supported only if H1 is supported; otherwise its status is `not_evaluated_h1_not_supported` and its numbers are still reported.

Status legend: `supported`: the rule holds. `not_supported`: the rule does not hold. `practically_inconclusive`: the 95% CI is above 0, but the estimate is less than the minimum effect (H1 rows: 2.0 pp; H3 rows: 1.0 pp). `descriptive`: a difference with its 95% CI and no decision threshold (H1-rule rows). `incomplete`: an expected record is absent. `not_evaluated_h1_not_supported`: H4 is not evaluated because H1 is not supported. `practically_equivalent` and `not_shown_equivalent`: result of the equivalence margin rule.

Headline conclusion: read H1 and H1-rule together (amendment section 5). An H1 result does not show that learning is better than the hand-designed two-path rule unless the H1-rule interval also excludes zero. In this run, H1 is `supported` and the H1-rule interval against `dual_twopath_rule` is above zero.

An effect below the threshold is practically inconclusive. An interval that includes zero does not show equivalence.

## Completeness

Every decision needs every expected (method, config, seed, episode) record of its endpoint. The expected episodes come from manifest.json. A record with zero queries in its stratum is present.

- All expected records are present.

## Selection

Two sealed selections (amendment 1.1.0, section 4). `original` ranks the 1.0.0 principal families and grids on the 512-event `validation` streams (whole stream). `long` ranks every principal family on the final quarter of the 16384-event `validation_long` streams. Both use the rule: maximum stable accuracy, then minimum stable NLL, then config id. Tables rank by accuracy, then config id.

| selection | role | config | validation (512 events) accuracy (%) | validation NLL | validation_long (16384 events, final quarter) accuracy (%) | validation_long NLL | primary accuracy (%) |
|---|---|---|---|---|---|---|---|
| original | principal | dual_fixed__c=0.03 | 79.72 | 1.902 | 64.39 | 1.371 | 66.19 |
| original | table_threshold | table_threshold__h=8 | 85.71 | n/a | 56.03 | n/a | 54.96 |
| long | principal | dual_novelty__g_hi=0.2__g_lo=0.03 | 79.28 | 1.211 | 76.01 | 0.923 | 77.16 |
| long | table_threshold | table_threshold__h=1 | 72.55 | n/a | 65.05 | n/a | 64.86 |
| long | table_refute | table_refute__h=9 | 89.72 | n/a | 86.22 | n/a | 87.10 |
| long | dual_twopath_rule | dual_twopath_rule__h=9 | 81.97 | 1.043 | 75.53 | 1.461 | 78.16 |

Validation scores come from the rankings in `selection.json` (learned candidates: mean over seeds) and from `baselines/tuning.json` (deterministic grids). The primary score is the macro mean on the evaluation split (exploratory, not used for selection). n/a: no score for that split.

| principal family | best on `validation` (original) | best on `validation_long` (long) |
|---|---|---|
| dual_fixed | dual_fixed__c=0.03 | dual_fixed__c=0.07 |
| dual_surprise | dual_surprise__b=-8__c0=0.1 | dual_surprise__b=-2__c0=0.25 |
| dual_evidence | dual_evidence__a=1__h=2.5 | dual_evidence__a=1__h=1.5 |
| dual_threshold | dual_threshold__h=1 | dual_threshold__h=1 |
| dual_trainable_constant | dual_trainable_constant | dual_trainable_constant |
| dual_novelty | not in the pool | dual_novelty__g_hi=0.2__g_lo=0.03 |

- 512-event `validation` streams, whole stream: 4093 of 4786 stable queries (85.52%) are on a key with no permanent change before the query.
- 16384-event `validation_long` streams, final quarter: 0 of 11076 stable queries (0.00%) are on a key with no permanent change before the query.
- Source: private labels of the regenerated validation streams (public and target hashes match manifest.json).

## Methods and state budget

| method | config | role | representation | trainable params | state bytes/stream | logical bytes | precision | primary accuracy (%) | eval events/s |
|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | sediment_twopath | proposed method (1.1.0) | associative | 354 | 8448 | 8448 | float32 | 79.91 | 69,737 |
| sediment | sediment | original proposed method (1.0.0) | associative | 289 | 8448 | 8448 | float32 | 74.79 | 72,880 |
| dual_instant | dual_instant | H3-orig control | associative | 289 | 8448 | 8192 | float32 | 74.66 | 72,582 |
| sediment_no_slow_features | sediment_no_slow_features | ablation | associative | 289 | 8448 | 8448 | float32 | 72.68 | 72,587 |
| sediment_reset_trace | sediment_reset_trace | ablation | associative | 289 | 8448 | 8192 | float32 | 74.65 | 73,086 |
| dual_trainable_constant | dual_trainable_constant | baseline | associative | 1 | 8448 | 8192 | float32 | 66.88 | 75,217 |
| sediment_twopath_nomix | sediment_twopath_nomix | H3-mix ablation | associative | 321 | 8448 | 8448 | float32 | 74.16 | 69,665 |
| sediment_twopath_nofeat | sediment_twopath_nofeat | ablation | associative | 354 | 8448 | 8448 | float32 | 80.16 | 69,616 |
| sediment_twopath_noevid | sediment_twopath_noevid | H3 ablation | associative | 354 | 8448 | 8192 | float32 | 79.73 | 69,630 |
| gated_delta_single | gated_delta_single | baseline | associative | 194 | 4096 | 4096 | float32 | 65.01 | 136,273 |
| sediment_shuffle_evidence | sediment_shuffle_evidence | evaluation-only intervention | associative | 289 | 8448 | 8448 | float32 | 74.46 | 60,895 |
| sediment_mean_write_matched | sediment_mean_write_matched | write-matched control | associative | 0 | 8448 | 8192 | float32 | 66.78 | 75,645 |
| delta_single | delta_single | baseline | associative | 0 | 4096 | 4096 | float32 | 64.83 | 164,428 |
| delta_wide | delta_wide | baseline | associative | 0 | 8192 | 8192 | float32 | 64.87 | 102,512 |
| bayes_known_exact | bayes_known_exact | baseline | symbolic | 0 | 528384 | 528384 | float64 | 87.21 | 56,669 |
| bayes_known_smoothed | bayes_known_smoothed | baseline | symbolic | 0 | 528384 | 528384 | float64 | 87.21 | 31,120 |
| oracle | oracle | ceiling (private targets) | reference | 0 | 0 | 0 | None | 100.00 | 1,015,197 |
| chance | chance | floor | reference | 0 | 0 | 0 | None | 6.25 | 1,393,283 |
| dual_fixed | dual_fixed__c=0.03 | selected: principal, original; dual_fixed best, original | associative | 0 | 8448 | 8192 | float32 | 66.19 | 75,642 |
| dual_surprise | dual_surprise__b=-8__c0=0.1 | selected: dual_surprise best, original | associative | 0 | 8448 | 8192 | float32 | 31.45 | 81,802 |
| dual_evidence | dual_evidence__a=1__h=2.5 | selected: dual_evidence best, original | associative | 0 | 8448 | 8448 | float32 | 63.34 | 81,860 |
| dual_threshold | dual_threshold__h=1 | selected: dual_threshold best, original; dual_threshold best, long | associative | 0 | 8448 | 8448 | float32 | 64.83 | 81,534 |
| table_threshold | table_threshold__h=8 | selected: table_threshold best, original | symbolic | 0 | 416 | 416 | float32 | 54.96 | 353,479 |
| dual_novelty | dual_novelty__g_hi=0.2__g_lo=0.03 | selected: principal, long; dual_novelty best, long | associative | 0 | 8448 | 8192 | float32 | 77.16 | 74,017 |
| dual_fixed | dual_fixed__c=0.07 | selected: dual_fixed best, long | associative | 0 | 8448 | 8192 | float32 | 72.61 | 82,460 |
| dual_surprise | dual_surprise__b=-2__c0=0.25 | selected: dual_surprise best, long | associative | 0 | 8448 | 8192 | float32 | 70.26 | 81,148 |
| dual_evidence | dual_evidence__a=1__h=1.5 | selected: dual_evidence best, long | associative | 0 | 8448 | 8448 | float32 | 64.42 | 81,999 |
| table_threshold | table_threshold__h=1 | selected: table_threshold best, long | symbolic | 0 | 416 | 416 | float32 | 64.86 | 351,351 |
| table_refute | table_refute__h=9 | selected: table_refute best, long | symbolic | 0 | 416 | 416 | float32 | 87.10 | 318,999 |
| dual_twopath_rule | dual_twopath_rule__h=9 | selected: dual_twopath_rule best, long | associative | 0 | 8448 | 8448 | float32 | 78.16 | 68,734 |

Throughput is the measured wall-clock rate of the main natural test units (batch and device in figure 7).

## H1: primary endpoint and all baselines

Endpoint: stable-query accuracy in the final quarter of each 16384-event ID stream, episode macro average, then the mean over seeds. Micro (query-weighted) accuracy is also shown.

### H1 (primary): `sediment_twopath` against `dual_novelty__g_hi=0.2__g_lo=0.03` (principal, long selection)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 (principal, long selection) | primary | +2.75 pp | [+2.15, +3.36] | 79.91 | 77.16 | 79.90 | 77.15 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 (principal, original; dual_fixed best, original) | primary | +13.72 pp | [+12.92, +14.51] | 79.91 | 66.19 | 79.90 | 66.18 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 (principal, long; dual_novelty best, long) | primary | +2.75 pp | [+2.15, +3.36] | 79.91 | 77.16 | 79.90 | 77.15 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_surprise__b=-8__c0=0.1 (dual_surprise best, original) | primary | +48.46 pp | [+47.30, +49.58] | 79.91 | 31.45 | 79.90 | 31.42 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_evidence__a=1__h=2.5 (dual_evidence best, original) | primary | +16.57 pp | [+15.69, +17.45] | 79.91 | 63.34 | 79.90 | 63.33 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_threshold__h=1 (dual_threshold best, original; dual_threshold best, long) | primary | +15.08 pp | [+14.18, +16.03] | 79.91 | 64.83 | 79.90 | 64.83 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_trainable_constant | primary | +13.03 pp | [+12.26, +13.83] | 79.91 | 66.88 | 79.90 | 66.88 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_fixed__c=0.07 (dual_fixed best, long) | primary | +7.30 pp | [+6.55, +8.05] | 79.91 | 72.61 | 79.90 | 72.60 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_surprise__b=-2__c0=0.25 (dual_surprise best, long) | primary | +9.65 pp | [+8.91, +10.37] | 79.91 | 70.26 | 79.90 | 70.26 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_evidence__a=1__h=1.5 (dual_evidence best, long) | primary | +15.49 pp | [+14.62, +16.38] | 79.91 | 64.42 | 79.90 | 64.41 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_twopath_rule__h=9 (dual_twopath_rule best, long) | primary | +1.75 pp | [+1.11, +2.39] | 79.91 | 78.16 | 79.90 | 78.15 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 (table_refute best, long) | primary | -7.19 pp | [-7.78, -6.63] | 79.91 | 87.10 | 79.90 | 87.09 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 (table_threshold best, original) | primary | +24.95 pp | [+23.96, +25.93] | 79.91 | 54.96 | 79.90 | 54.97 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=1 (table_threshold best, long) | primary | +15.04 pp | [+14.14, +15.99] | 79.91 | 64.86 | 79.90 | 64.86 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | primary | +5.12 pp | [+4.58, +5.71] | 79.91 | 74.79 | 79.90 | 74.79 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | primary | +5.25 pp | [+4.67, +5.87] | 79.91 | 74.66 | 79.90 | 74.66 | 64/64 | seed_matched | 0 |
| sediment_twopath | delta_single | primary | +15.08 pp | [+14.18, +16.03] | 79.91 | 64.83 | 79.90 | 64.83 | 64/64 | broadcast | 0 |
| sediment_twopath | gated_delta_single | primary | +14.90 pp | [+13.98, +15.85] | 79.91 | 65.01 | 79.90 | 65.01 | 64/64 | seed_matched | 0 |
| sediment_twopath | delta_wide | primary | +15.04 pp | [+14.14, +15.99] | 79.91 | 64.87 | 79.90 | 64.86 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_exact | primary | -7.30 pp | [-7.89, -6.74] | 79.91 | 87.21 | 79.90 | 87.20 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | primary | -7.30 pp | [-7.89, -6.74] | 79.91 | 87.21 | 79.90 | 87.20 | 64/64 | broadcast | 0 |
| sediment_twopath | oracle | primary | -20.09 pp | [-20.85, -19.31] | 79.91 | 100.00 | 79.90 | 100.00 | 64/64 | broadcast | 0 |
| sediment_twopath | chance | primary | +73.66 pp | [+72.90, +74.44] | 79.91 | 6.25 | 79.90 | 6.25 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 (best in hindsight, exploratory) | primary | +2.75 pp | [+2.15, +3.36] | 79.91 | 77.16 | 79.90 | 77.15 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | all_stable/accuracy@16384 | +2.87 pp | [+2.53, +3.22] | 79.81 | 76.94 | 79.81 | 76.94 | 64/64 | broadcast | 0 |

- `table_threshold` is not stronger than sediment_twopath on the primary endpoint (CI excludes 0).
- `table_threshold@long` is not stronger than sediment_twopath on the primary endpoint (CI excludes 0).
- `table_refute@long` is stronger than sediment_twopath on the primary endpoint (CI excludes 0).
- `bayes_known_exact` is stronger than sediment_twopath on the primary endpoint (CI excludes 0).
- `bayes_known_smoothed` is stronger than sediment_twopath on the primary endpoint (CI excludes 0).
- Most competitive non-reference alternative: `bayes_known_smoothed` with primary accuracy 87.21% (sediment_twopath minus it: -7.30 pp).
- Per-seed sediment_twopath primary accuracy: {'11': 0.7986168537457096, '23': 0.7986164233800213, '37': 0.8029149009067778, '41': 0.7944099816268136, '53': 0.8008274197304353}.

H1-rule (secondary, descriptive): the proposed method against the long-selected structure-aware rules. These rows give the difference and its 95% CI; no decision threshold applies. The last row compares with the best-in-hindsight `dual_twopath_rule` configuration on the evaluation split (exploratory).

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_twopath_rule__h=9 | primary | +1.75 pp | [+1.11, +2.39] | 79.91 | 78.16 | 79.90 | 78.15 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | primary | -7.19 pp | [-7.78, -6.63] | 79.91 | 87.10 | 79.90 | 87.09 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_twopath_rule__h=9 (dual_twopath_rule best in hindsight, exploratory) | primary | +1.75 pp | [+1.11, +2.39] | 79.91 | 78.16 | 79.90 | 78.15 | 64/64 | broadcast | 0 |

- Equivalence with `dual_novelty__g_hi=0.2__g_lo=0.03`: not_shown_equivalent (95% CI +2.75 pp [2.15, 3.36]; margin +/-2.0 pp).

### H1-orig (secondary): `sediment` against `dual_fixed__c=0.03` (principal, original selection)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment | dual_fixed__c=0.03 (principal, original selection) | primary | +8.60 pp | [+7.81, +9.34] | 74.79 | 66.19 | 74.79 | 66.18 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 (principal, original; dual_fixed best, original) | primary | +8.60 pp | [+7.81, +9.34] | 74.79 | 66.19 | 74.79 | 66.18 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 (principal, long; dual_novelty best, long) | primary | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |
| sediment | dual_surprise__b=-8__c0=0.1 (dual_surprise best, original) | primary | +43.34 pp | [+42.15, +44.48] | 74.79 | 31.45 | 74.79 | 31.42 | 64/64 | broadcast | 0 |
| sediment | dual_evidence__a=1__h=2.5 (dual_evidence best, original) | primary | +11.45 pp | [+10.69, +12.21] | 74.79 | 63.34 | 74.79 | 63.33 | 64/64 | broadcast | 0 |
| sediment | dual_threshold__h=1 (dual_threshold best, original; dual_threshold best, long) | primary | +9.96 pp | [+9.18, +10.77] | 74.79 | 64.83 | 74.79 | 64.83 | 64/64 | broadcast | 0 |
| sediment | dual_trainable_constant | primary | +7.91 pp | [+7.23, +8.61] | 74.79 | 66.88 | 74.79 | 66.88 | 64/64 | seed_matched | 0 |
| sediment | dual_fixed__c=0.07 (dual_fixed best, long) | primary | +2.18 pp | [+1.49, +2.86] | 74.79 | 72.61 | 74.79 | 72.60 | 64/64 | broadcast | 0 |
| sediment | dual_surprise__b=-2__c0=0.25 (dual_surprise best, long) | primary | +4.53 pp | [+3.87, +5.18] | 74.79 | 70.26 | 74.79 | 70.26 | 64/64 | broadcast | 0 |
| sediment | dual_evidence__a=1__h=1.5 (dual_evidence best, long) | primary | +10.37 pp | [+9.58, +11.16] | 74.79 | 64.42 | 74.79 | 64.41 | 64/64 | broadcast | 0 |
| sediment | dual_twopath_rule__h=9 (dual_twopath_rule best, long) | primary | -3.37 pp | [-4.07, -2.71] | 74.79 | 78.16 | 74.79 | 78.15 | 64/64 | broadcast | 0 |
| sediment | table_refute__h=9 (table_refute best, long) | primary | -12.32 pp | [-12.93, -11.72] | 74.79 | 87.10 | 74.79 | 87.09 | 64/64 | broadcast | 0 |
| sediment | table_threshold__h=8 (table_threshold best, original) | primary | +19.83 pp | [+18.84, +20.79] | 74.79 | 54.96 | 74.79 | 54.97 | 64/64 | broadcast | 0 |
| sediment | table_threshold__h=1 (table_threshold best, long) | primary | +9.92 pp | [+9.14, +10.74] | 74.79 | 64.86 | 74.79 | 64.86 | 64/64 | broadcast | 0 |
| sediment | sediment_twopath | primary | -5.12 pp | [-5.71, -4.58] | 74.79 | 79.91 | 74.79 | 79.90 | 64/64 | seed_matched | 0 |
| sediment | dual_instant | primary | +0.13 pp | [+0.03, +0.23] | 74.79 | 74.66 | 74.79 | 74.66 | 64/64 | seed_matched | 0 |
| sediment | delta_single | primary | +9.96 pp | [+9.18, +10.77] | 74.79 | 64.83 | 74.79 | 64.83 | 64/64 | broadcast | 0 |
| sediment | gated_delta_single | primary | +9.78 pp | [+8.98, +10.60] | 74.79 | 65.01 | 74.79 | 65.01 | 64/64 | seed_matched | 0 |
| sediment | delta_wide | primary | +9.92 pp | [+9.14, +10.74] | 74.79 | 64.87 | 74.79 | 64.86 | 64/64 | broadcast | 0 |
| sediment | bayes_known_exact | primary | -12.42 pp | [-13.03, -11.83] | 74.79 | 87.21 | 74.79 | 87.20 | 64/64 | broadcast | 0 |
| sediment | bayes_known_smoothed | primary | -12.42 pp | [-13.03, -11.83] | 74.79 | 87.21 | 74.79 | 87.20 | 64/64 | broadcast | 0 |
| sediment | oracle | primary | -25.21 pp | [-25.92, -24.49] | 74.79 | 100.00 | 74.79 | 100.00 | 64/64 | broadcast | 0 |
| sediment | chance | primary | +68.54 pp | [+67.83, +69.26] | 74.79 | 6.25 | 74.79 | 6.25 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 (best in hindsight, exploratory) | primary | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | all_stable/accuracy@16384 | +8.02 pp | [+7.64, +8.39] | 74.83 | 66.81 | 74.83 | 66.81 | 64/64 | broadcast | 0 |

- `table_threshold` is not stronger than sediment on the primary endpoint (CI excludes 0).
- `table_threshold@long` is not stronger than sediment on the primary endpoint (CI excludes 0).
- `table_refute@long` is stronger than sediment on the primary endpoint (CI excludes 0).
- `bayes_known_exact` is stronger than sediment on the primary endpoint (CI excludes 0).
- `bayes_known_smoothed` is stronger than sediment on the primary endpoint (CI excludes 0).
- Most competitive non-reference alternative: `bayes_known_smoothed` with primary accuracy 87.21% (sediment minus it: -12.42 pp).
- Per-seed sediment primary accuracy: {'11': 0.748077478980858, '23': 0.7517584596878303, '37': 0.7452262492318592, '41': 0.7444365283889172, '53': 0.7498272175972486}.

### H1-sed-long (secondary): `sediment` against `dual_novelty__g_hi=0.2__g_lo=0.03` (principal, long selection)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 (principal, long selection) | primary | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 (principal, original; dual_fixed best, original) | primary | +8.60 pp | [+7.81, +9.34] | 74.79 | 66.19 | 74.79 | 66.18 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 (principal, long; dual_novelty best, long) | primary | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |
| sediment | dual_surprise__b=-8__c0=0.1 (dual_surprise best, original) | primary | +43.34 pp | [+42.15, +44.48] | 74.79 | 31.45 | 74.79 | 31.42 | 64/64 | broadcast | 0 |
| sediment | dual_evidence__a=1__h=2.5 (dual_evidence best, original) | primary | +11.45 pp | [+10.69, +12.21] | 74.79 | 63.34 | 74.79 | 63.33 | 64/64 | broadcast | 0 |
| sediment | dual_threshold__h=1 (dual_threshold best, original; dual_threshold best, long) | primary | +9.96 pp | [+9.18, +10.77] | 74.79 | 64.83 | 74.79 | 64.83 | 64/64 | broadcast | 0 |
| sediment | dual_trainable_constant | primary | +7.91 pp | [+7.23, +8.61] | 74.79 | 66.88 | 74.79 | 66.88 | 64/64 | seed_matched | 0 |
| sediment | dual_fixed__c=0.07 (dual_fixed best, long) | primary | +2.18 pp | [+1.49, +2.86] | 74.79 | 72.61 | 74.79 | 72.60 | 64/64 | broadcast | 0 |
| sediment | dual_surprise__b=-2__c0=0.25 (dual_surprise best, long) | primary | +4.53 pp | [+3.87, +5.18] | 74.79 | 70.26 | 74.79 | 70.26 | 64/64 | broadcast | 0 |
| sediment | dual_evidence__a=1__h=1.5 (dual_evidence best, long) | primary | +10.37 pp | [+9.58, +11.16] | 74.79 | 64.42 | 74.79 | 64.41 | 64/64 | broadcast | 0 |
| sediment | dual_twopath_rule__h=9 (dual_twopath_rule best, long) | primary | -3.37 pp | [-4.07, -2.71] | 74.79 | 78.16 | 74.79 | 78.15 | 64/64 | broadcast | 0 |
| sediment | table_refute__h=9 (table_refute best, long) | primary | -12.32 pp | [-12.93, -11.72] | 74.79 | 87.10 | 74.79 | 87.09 | 64/64 | broadcast | 0 |
| sediment | table_threshold__h=8 (table_threshold best, original) | primary | +19.83 pp | [+18.84, +20.79] | 74.79 | 54.96 | 74.79 | 54.97 | 64/64 | broadcast | 0 |
| sediment | table_threshold__h=1 (table_threshold best, long) | primary | +9.92 pp | [+9.14, +10.74] | 74.79 | 64.86 | 74.79 | 64.86 | 64/64 | broadcast | 0 |
| sediment | sediment_twopath | primary | -5.12 pp | [-5.71, -4.58] | 74.79 | 79.91 | 74.79 | 79.90 | 64/64 | seed_matched | 0 |
| sediment | dual_instant | primary | +0.13 pp | [+0.03, +0.23] | 74.79 | 74.66 | 74.79 | 74.66 | 64/64 | seed_matched | 0 |
| sediment | delta_single | primary | +9.96 pp | [+9.18, +10.77] | 74.79 | 64.83 | 74.79 | 64.83 | 64/64 | broadcast | 0 |
| sediment | gated_delta_single | primary | +9.78 pp | [+8.98, +10.60] | 74.79 | 65.01 | 74.79 | 65.01 | 64/64 | seed_matched | 0 |
| sediment | delta_wide | primary | +9.92 pp | [+9.14, +10.74] | 74.79 | 64.87 | 74.79 | 64.86 | 64/64 | broadcast | 0 |
| sediment | bayes_known_exact | primary | -12.42 pp | [-13.03, -11.83] | 74.79 | 87.21 | 74.79 | 87.20 | 64/64 | broadcast | 0 |
| sediment | bayes_known_smoothed | primary | -12.42 pp | [-13.03, -11.83] | 74.79 | 87.21 | 74.79 | 87.20 | 64/64 | broadcast | 0 |
| sediment | oracle | primary | -25.21 pp | [-25.92, -24.49] | 74.79 | 100.00 | 74.79 | 100.00 | 64/64 | broadcast | 0 |
| sediment | chance | primary | +68.54 pp | [+67.83, +69.26] | 74.79 | 6.25 | 74.79 | 6.25 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 (best in hindsight, exploratory) | primary | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | all_stable/accuracy@16384 | -2.12 pp | [-2.42, -1.82] | 74.83 | 76.94 | 74.83 | 76.94 | 64/64 | broadcast | 0 |

- `table_threshold` is not stronger than sediment on the primary endpoint (CI excludes 0).
- `table_threshold@long` is not stronger than sediment on the primary endpoint (CI excludes 0).
- `table_refute@long` is stronger than sediment on the primary endpoint (CI excludes 0).
- `bayes_known_exact` is stronger than sediment on the primary endpoint (CI excludes 0).
- `bayes_known_smoothed` is stronger than sediment on the primary endpoint (CI excludes 0).
- Most competitive non-reference alternative: `bayes_known_smoothed` with primary accuracy 87.21% (sediment minus it: -12.42 pp).
- Per-seed sediment primary accuracy: {'11': 0.748077478980858, '23': 0.7517584596878303, '37': 0.7452262492318592, '41': 0.7444365283889172, '53': 0.7498272175972486}.

## H2: stability and plasticity (targeted suite)

### Primary: `sediment_twopath` against `dual_novelty__g_hi=0.2__g_lo=0.03`

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | h2_temporary_retention | +39.39 pp | [+37.73, +40.99] | 96.93 | 57.54 | 94.78 | 41.35 | 1536/1536 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | restricted_mean_delay | +10.593 | [+9.861, +11.265] | 13.727 | 3.134 | 13.727 | 3.134 | 1920/1920 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | temporary_retention_D16 | +70.28 pp | [+64.27, +75.67] | 83.54 | 13.26 | 83.54 | 13.26 | 384/384 | broadcast | 0 |
| sediment_twopath | dual_instant | h2_temporary_retention | +3.37 pp | [+2.07, +4.78] | 96.93 | 93.56 | 94.78 | 89.95 | 1536/1536 | seed_matched | 0 |
| sediment_twopath | dual_instant | restricted_mean_delay | +2.701 | [+1.552, +3.969] | 13.727 | 11.026 | 13.727 | 11.026 | 1920/1920 | seed_matched | 0 |
| sediment_twopath | table_threshold__h=8 | h2_temporary_retention | +0.06 pp | [-0.57, +0.65] | 96.93 | 96.88 | 94.78 | 93.33 | 1536/1536 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | restricted_mean_delay | +5.727 | [+4.994, +6.395] | 13.727 | 8.000 | 13.727 | 8.000 | 1920/1920 | broadcast | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | h2_temporary_retention | -1.69 pp | [-2.35, -1.03] | 96.93 | 98.62 | 94.78 | 98.26 | 1536/1536 | broadcast | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | restricted_mean_delay | +1.782 | [+1.040, +2.464] | 13.727 | 11.945 | 13.727 | 11.945 | 1920/1920 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | h2_temporary_retention | -3.07 pp | [-3.70, -2.48] | 96.93 | 100.00 | 94.78 | 100.00 | 1536/1536 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | restricted_mean_delay | +4.727 | [+3.994, +5.395] | 13.727 | 9.000 | 13.727 | 9.000 | 1920/1920 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | h2_temporary_retention | -3.07 pp | [-3.70, -2.48] | 96.93 | 100.00 | 94.78 | 100.00 | 1536/1536 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | restricted_mean_delay | +4.727 | [+3.994, +5.395] | 13.727 | 9.000 | 13.727 | 9.000 | 1920/1920 | broadcast | 0 |

- Status: not_supported.

### Secondary: `sediment` against `dual_fixed__c=0.03`

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment | dual_fixed__c=0.03 | h2_temporary_retention | +5.48 pp | [+4.02, +6.81] | 93.39 | 87.92 | 89.63 | 75.35 | 1536/1536 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | restricted_mean_delay | +5.141 | [+4.212, +6.000] | 10.668 | 5.527 | 10.668 | 5.527 | 1920/1920 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | temporary_retention_D16 | +33.57 pp | [+27.08, +39.85] | 61.86 | 28.29 | 61.86 | 28.29 | 384/384 | broadcast | 0 |
| sediment | dual_instant | h2_temporary_retention | -0.17 pp | [-0.42, +0.05] | 93.39 | 93.56 | 89.63 | 89.95 | 1536/1536 | seed_matched | 0 |
| sediment | dual_instant | restricted_mean_delay | -0.358 | [-0.579, -0.144] | 10.668 | 11.026 | 10.668 | 11.026 | 1920/1920 | seed_matched | 0 |
| sediment | table_threshold__h=8 | h2_temporary_retention | -3.48 pp | [-4.93, -2.13] | 93.39 | 96.88 | 89.63 | 93.33 | 1536/1536 | broadcast | 0 |
| sediment | table_threshold__h=8 | restricted_mean_delay | +2.668 | [+1.737, +3.528] | 10.668 | 8.000 | 10.668 | 8.000 | 1920/1920 | broadcast | 0 |
| sediment | dual_twopath_rule__h=9 | h2_temporary_retention | -5.22 pp | [-6.67, -3.88] | 93.39 | 98.62 | 89.63 | 98.26 | 1536/1536 | broadcast | 0 |
| sediment | dual_twopath_rule__h=9 | restricted_mean_delay | -1.277 | [-2.213, -0.396] | 10.668 | 11.945 | 10.668 | 11.945 | 1920/1920 | broadcast | 0 |
| sediment | table_refute__h=9 | h2_temporary_retention | -6.61 pp | [-8.05, -5.25] | 93.39 | 100.00 | 89.63 | 100.00 | 1536/1536 | broadcast | 0 |
| sediment | table_refute__h=9 | restricted_mean_delay | +1.668 | [+0.737, +2.528] | 10.668 | 9.000 | 10.668 | 9.000 | 1920/1920 | broadcast | 0 |
| sediment | bayes_known_smoothed | h2_temporary_retention | -6.61 pp | [-8.05, -5.25] | 93.39 | 100.00 | 89.63 | 100.00 | 1536/1536 | broadcast | 0 |
| sediment | bayes_known_smoothed | restricted_mean_delay | +1.668 | [+0.737, +2.528] | 10.668 | 9.000 | 10.668 | 9.000 | 1920/1920 | broadcast | 0 |

- Status: not_supported.

### Secondary: `sediment` against `dual_novelty__g_hi=0.2__g_lo=0.03`

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | h2_temporary_retention | +35.86 pp | [+33.79, +37.80] | 93.39 | 57.54 | 89.63 | 41.35 | 1536/1536 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | restricted_mean_delay | +7.533 | [+6.604, +8.393] | 10.668 | 3.134 | 10.668 | 3.134 | 1920/1920 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | temporary_retention_D16 | +48.59 pp | [+42.10, +54.93] | 61.86 | 13.26 | 61.86 | 13.26 | 384/384 | broadcast | 0 |
| sediment | dual_instant | h2_temporary_retention | -0.17 pp | [-0.42, +0.05] | 93.39 | 93.56 | 89.63 | 89.95 | 1536/1536 | seed_matched | 0 |
| sediment | dual_instant | restricted_mean_delay | -0.358 | [-0.579, -0.144] | 10.668 | 11.026 | 10.668 | 11.026 | 1920/1920 | seed_matched | 0 |
| sediment | table_threshold__h=8 | h2_temporary_retention | -3.48 pp | [-4.93, -2.13] | 93.39 | 96.88 | 89.63 | 93.33 | 1536/1536 | broadcast | 0 |
| sediment | table_threshold__h=8 | restricted_mean_delay | +2.668 | [+1.737, +3.528] | 10.668 | 8.000 | 10.668 | 8.000 | 1920/1920 | broadcast | 0 |
| sediment | dual_twopath_rule__h=9 | h2_temporary_retention | -5.22 pp | [-6.67, -3.88] | 93.39 | 98.62 | 89.63 | 98.26 | 1536/1536 | broadcast | 0 |
| sediment | dual_twopath_rule__h=9 | restricted_mean_delay | -1.277 | [-2.213, -0.396] | 10.668 | 11.945 | 10.668 | 11.945 | 1920/1920 | broadcast | 0 |
| sediment | table_refute__h=9 | h2_temporary_retention | -6.61 pp | [-8.05, -5.25] | 93.39 | 100.00 | 89.63 | 100.00 | 1536/1536 | broadcast | 0 |
| sediment | table_refute__h=9 | restricted_mean_delay | +1.668 | [+0.737, +2.528] | 10.668 | 9.000 | 10.668 | 9.000 | 1920/1920 | broadcast | 0 |
| sediment | bayes_known_smoothed | h2_temporary_retention | -6.61 pp | [-8.05, -5.25] | 93.39 | 100.00 | 89.63 | 100.00 | 1536/1536 | broadcast | 0 |
| sediment | bayes_known_smoothed | restricted_mean_delay | +1.668 | [+0.737, +2.528] | 10.668 | 9.000 | 10.668 | 9.000 | 1920/1920 | broadcast | 0 |

- Status: not_supported.

Temporary retention uses the 12-cell rule (D in {1, 2, 4, 8} by distractor count in {0, 8, 32}; unweighted mean of cell means; episodes resampled within cells). D = 16 is reported separately. The delay is the restricted mean over a 16-observation window (censored cases count as 16), pooled over all permanent branches.
The causal Bayesian reference has a restricted mean delay of about 9 observations. Thus the delay rule of H2 can fail for an optimal causal policy. Measured restricted mean delay of `bayes_known_smoothed` in this run: 9.000.

| config | H2 retention (%) | restricted mean delay | censoring fraction |
|---|---|---|---|
| bayes_known_smoothed | 100.00 | 9.000 | 0.000 |
| delta_single | 0.00 | 1.000 | 0.000 |
| delta_wide | 0.00 | 1.000 | 0.000 |
| dual_evidence__a=1__h=1.5 | 43.85 | 1.936 | 0.000 |
| dual_evidence__a=1__h=2.5 | 60.90 | 2.639 | 0.000 |
| dual_evidence__a=1__h=4.5 | 76.89 | 4.224 | 0.000 |
| dual_evidence__a=1__h=8.5 | 69.04 | 6.826 | 0.010 |
| dual_evidence__a=4__h=1.5 | 47.10 | 2.071 | 0.000 |
| dual_evidence__a=4__h=2.5 | 66.75 | 3.212 | 0.000 |
| dual_evidence__a=4__h=4.5 | 69.37 | 5.622 | 0.002 |
| dual_evidence__a=4__h=8.5 | 52.17 | 8.572 | 0.087 |
| dual_fixed__c=0.03 | 87.92 | 5.527 | 0.000 |
| dual_fixed__c=0.05 | 85.42 | 4.931 | 0.000 |
| dual_fixed__c=0.07 | 82.58 | 4.542 | 0.000 |
| dual_fixed__c=0.1 | 77.34 | 3.931 | 0.000 |
| dual_fixed__c=0.25 | 58.08 | 2.510 | 0.000 |
| dual_fixed__c=0.5 | 1.89 | 1.044 | 0.000 |
| dual_fixed__c=1 | 0.00 | 1.000 | 0.000 |
| dual_instant | 93.56 | 11.026 | 0.225 |
| dual_novelty__g_hi=0.15__g_lo=0.01 | 50.15 | 4.081 | 0.019 |
| dual_novelty__g_hi=0.15__g_lo=0.02 | 66.01 | 3.988 | 0.002 |
| dual_novelty__g_hi=0.15__g_lo=0.03 | 72.44 | 4.008 | 0.000 |
| dual_novelty__g_hi=0.15__g_lo=0.05 | 75.81 | 3.928 | 0.000 |
| dual_novelty__g_hi=0.15__g_lo=0.08 | 75.16 | 3.748 | 0.000 |
| dual_novelty__g_hi=0.1__g_lo=0.01 | 70.54 | 5.204 | 0.013 |
| dual_novelty__g_hi=0.1__g_lo=0.02 | 79.46 | 4.892 | 0.001 |
| dual_novelty__g_hi=0.1__g_lo=0.03 | 81.73 | 4.727 | 0.000 |
| dual_novelty__g_hi=0.1__g_lo=0.05 | 81.37 | 4.495 | 0.000 |
| dual_novelty__g_hi=0.1__g_lo=0.08 | 78.52 | 4.099 | 0.000 |
| dual_novelty__g_hi=0.25__g_lo=0.01 | 18.36 | 2.295 | 0.012 |
| dual_novelty__g_hi=0.25__g_lo=0.02 | 25.65 | 2.135 | 0.001 |
| dual_novelty__g_hi=0.25__g_lo=0.03 | 35.09 | 2.221 | 0.000 |
| dual_novelty__g_hi=0.25__g_lo=0.05 | 51.79 | 2.540 | 0.000 |
| dual_novelty__g_hi=0.25__g_lo=0.08 | 60.55 | 2.740 | 0.000 |
| dual_novelty__g_hi=0.2__g_lo=0.01 | 31.48 | 3.103 | 0.020 |
| dual_novelty__g_hi=0.2__g_lo=0.02 | 46.19 | 2.972 | 0.002 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | 57.54 | 3.134 | 0.000 |
| dual_novelty__g_hi=0.2__g_lo=0.05 | 66.66 | 3.272 | 0.000 |
| dual_novelty__g_hi=0.2__g_lo=0.08 | 69.34 | 3.247 | 0.000 |
| dual_novelty__g_hi=0.35__g_lo=0.01 | 3.94 | 1.282 | 0.005 |
| dual_novelty__g_hi=0.35__g_lo=0.02 | 4.41 | 1.210 | 0.001 |
| dual_novelty__g_hi=0.35__g_lo=0.03 | 5.08 | 1.192 | 0.001 |
| dual_novelty__g_hi=0.35__g_lo=0.05 | 9.93 | 1.257 | 0.000 |
| dual_novelty__g_hi=0.35__g_lo=0.08 | 23.77 | 1.535 | 0.000 |
| dual_novelty__g_hi=0.5__g_lo=0.01 | 0.25 | 1.014 | 0.000 |
| dual_novelty__g_hi=0.5__g_lo=0.02 | 0.14 | 1.010 | 0.000 |
| dual_novelty__g_hi=0.5__g_lo=0.03 | 0.11 | 1.006 | 0.000 |
| dual_novelty__g_hi=0.5__g_lo=0.05 | 0.11 | 1.006 | 0.000 |
| dual_novelty__g_hi=0.5__g_lo=0.08 | 0.03 | 1.004 | 0.000 |
| dual_surprise__b=-2__c0=0.1 | 85.74 | 5.021 | 0.000 |
| dual_surprise__b=-2__c0=0.25 | 75.85 | 3.777 | 0.000 |
| dual_surprise__b=-2__c0=0.5 | 47.80 | 2.049 | 0.000 |
| dual_surprise__b=-8__c0=0.1 | 90.36 | 6.453 | 0.002 |
| dual_surprise__b=-8__c0=0.25 | 89.28 | 6.130 | 0.004 |
| dual_surprise__b=-8__c0=0.5 | 88.51 | 5.989 | 0.003 |
| dual_surprise__b=2__c0=0.1 | 65.38 | 2.848 | 0.000 |
| dual_surprise__b=2__c0=0.25 | 24.22 | 1.512 | 0.000 |
| dual_surprise__b=2__c0=0.5 | 0.00 | 1.000 | 0.000 |
| dual_surprise__b=8__c0=0.1 | 0.00 | 1.000 | 0.000 |
| dual_surprise__b=8__c0=0.25 | 0.00 | 1.000 | 0.000 |
| dual_surprise__b=8__c0=0.5 | 0.00 | 1.000 | 0.000 |
| dual_threshold__h=1 | 0.00 | 1.000 | 0.000 |
| dual_threshold__h=2 | 54.28 | 2.518 | 0.000 |
| dual_threshold__h=4 | 63.18 | 5.111 | 0.002 |
| dual_threshold__h=8 | 7.10 | 10.204 | 0.105 |
| dual_trainable_constant | 60.54 | 2.625 | 0.000 |
| dual_twopath_rule__h=9 | 98.62 | 11.945 | 0.189 |
| gated_delta_single | 2.71 | 1.054 | 0.000 |
| oracle | 100.00 | 1.000 | 0.000 |
| sediment | 93.39 | 10.668 | 0.184 |
| sediment_mean_write_matched | 58.64 | 2.537 | 0.000 |
| sediment_no_slow_features | 91.32 | 8.989 | 0.017 |
| sediment_reset_trace | 93.55 | 11.036 | 0.226 |
| sediment_twopath | 96.93 | 13.727 | 0.573 |
| sediment_twopath_noevid | 96.81 | 14.091 | 0.678 |
| sediment_twopath_nofeat | 96.04 | 12.169 | 0.313 |
| sediment_twopath_nomix | 93.79 | 12.033 | 0.367 |
| table_refute__h=9 | 100.00 | 9.000 | 0.000 |
| table_threshold__h=1 | 0.00 | 1.000 | 0.000 |
| table_threshold__h=8 | 96.88 | 8.000 | 0.000 |

## H3: evidence mechanism

H3: `sediment_twopath` minus `sediment_twopath_noevid`. H3-mix: `sediment_twopath` minus `sediment_twopath_nomix`. H3-orig: `sediment` minus `dual_instant`. Each needs a 95% CI above 0 and an estimate of at least 1.0 pp; a positive CI with a smaller estimate is practically inconclusive.

- H3: not_supported (+0.18 pp [-0.02, 0.40]).
- H3-mix: supported (+5.75 pp [5.28, 6.24]).
- H3-orig: practically_inconclusive (+0.13 pp [0.03, 0.23]).

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | sediment_twopath_noevid | primary | +0.18 pp | [-0.02, +0.40] | 79.91 | 79.73 | 79.90 | 79.72 | 64/64 | seed_matched | 0 |
| sediment_twopath | sediment_twopath_nomix | primary | +5.75 pp | [+5.28, +6.24] | 79.91 | 74.16 | 79.90 | 74.16 | 64/64 | seed_matched | 0 |
| sediment_twopath | sediment_twopath_nofeat | primary | -0.25 pp | [-0.64, +0.17] | 79.91 | 80.16 | 79.90 | 80.16 | 64/64 | seed_matched | 0 |
| sediment | dual_instant | primary | +0.13 pp | [+0.03, +0.23] | 74.79 | 74.66 | 74.79 | 74.66 | 64/64 | seed_matched | 0 |
| sediment | sediment_no_slow_features | primary | +2.10 pp | [+1.55, +2.65] | 74.79 | 72.68 | 74.79 | 72.69 | 64/64 | seed_matched | 0 |
| sediment | sediment_reset_trace | primary | +0.14 pp | [+0.05, +0.23] | 74.79 | 74.65 | 74.79 | 74.65 | 64/64 | seed_matched | 0 |
| sediment | sediment_shuffle_evidence | primary | +0.33 pp | [+0.17, +0.51] | 74.79 | 74.46 | 74.79 | 74.46 | 64/64 | seed_matched | 0 |
| sediment | sediment_mean_write_matched | primary | +8.01 pp | [+7.32, +8.68] | 74.79 | 66.78 | 74.79 | 66.78 | 64/64 | seed_matched | 0 |
| sediment | dual_trainable_constant | primary | +7.91 pp | [+7.23, +8.61] | 74.79 | 66.88 | 74.79 | 66.88 | 64/64 | seed_matched | 0 |

- Test minus validation mean gate of the frozen sediment checkpoint: -0.0901 (per seed: {'11': {'validation_mean_gate': 0.23055919298099822, 'test_mean_gate': 0.14061566413337698, 'gap': -0.08994352884762125}, '23': {'validation_mean_gate': 0.24003208015836947, 'test_mean_gate': 0.15004521216469072, 'gap': -0.08998686799367875}, '37': {'validation_mean_gate': 0.27401368924207997, 'test_mean_gate': 0.18588612240101943, 'gap': -0.08812756684106055}, '41': {'validation_mean_gate': 0.24460018655197704, 'test_mean_gate': 0.15246984242744618, 'gap': -0.09213034412453086}, '53': {'validation_mean_gate': 0.23688140748402506, 'test_mean_gate': 0.14671487320854928, 'gap': -0.09016653427547577}}).
- If only the shuffle intervention reduces accuracy, the mechanism evidence is insufficient (research.md 9).

### Two-path mix diagnostics

Mean source mix `a` on the ID test streams at the maximum horizon (`a = 0`: write the observed value; `a = 1`: write the previous fast read). Classes use private transition labels after inference.

| method | all observations | per seed | initial | ordinary | permanent_continue | temp_start | temp_continue | temp_end | permanent |
|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | 0.2084 | 11: 0.2478, 23: 0.2465, 37: 0.1419, 41: 0.2377, 53: 0.1682 | 0.0745 | 0.0759 | 0.1987 | 0.5647 | 0.2514 | 0.2322 | 0.5648 |
| sediment_twopath_nomix | 0.0000 | 11: 0.0000, 23: 0.0000, 37: 0.0000, 41: 0.0000, 53: 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| sediment_twopath_nofeat | 0.1595 | 11: 0.2029, 23: 0.1572, 37: 0.1807, 41: 0.1279, 53: 0.1289 | 0.0540 | 0.0476 | 0.1347 | 0.5306 | 0.1666 | 0.2262 | 0.5304 |
| sediment_twopath_noevid | 0.2250 | 11: 0.2974, 23: 0.1856, 37: 0.2152, 41: 0.2480, 53: 0.1790 | 0.0737 | 0.0793 | 0.2303 | 0.5621 | 0.2867 | 0.2369 | 0.5622 |
| dual_twopath_rule__h=9 | 0.0478 | deterministic | 0.1013 | 0.0012 | 0.0127 | 0.2892 | 0.0224 | 0.1078 | 0.2919 |

## H4: horizon extrapolation

### Primary: `sediment_twopath` against `dual_novelty__g_hi=0.2__g_lo=0.03`

- Status: supported.

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | Q1_stable/accuracy@16384 | +3.83 pp | [+3.27, +4.39] | 80.89 | 77.06 | 80.90 | 77.07 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | Q2_stable/accuracy@16384 | +2.45 pp | [+1.87, +3.00] | 79.00 | 76.55 | 79.00 | 76.54 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | Q3_stable/accuracy@16384 | +2.47 pp | [+1.88, +3.05] | 79.48 | 77.01 | 79.48 | 77.01 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | Q4_stable/accuracy@16384 | +2.75 pp | [+2.15, +3.36] | 79.91 | 77.16 | 79.90 | 77.15 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | horizon_drop/horizon_drop@16384 | -8.95 pp | [-12.17, -5.71] | -3.63 | 5.33 | -3.63 | 5.33 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | final_quarter_stable/accuracy@512 | +11.70 pp | [+8.58, +14.80] | 83.53 | 71.83 | 83.35 | 71.40 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | final_quarter_stable/accuracy@1024 | +5.02 pp | [+3.00, +7.01] | 80.39 | 75.37 | 80.56 | 75.58 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | final_quarter_stable/accuracy@4096 | +2.29 pp | [+1.33, +3.23] | 79.84 | 77.55 | 79.82 | 77.52 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | primary | +2.75 pp | [+2.15, +3.36] | 79.91 | 77.16 | 79.90 | 77.15 | 64/64 | broadcast | 0 |

- horizon_drop of `sediment_twopath`: -3.63 pp [-6.32, -0.91] (negative values mean degradation).
- horizon_drop of `dual_novelty__g_hi=0.2__g_lo=0.03`: +5.33 pp [+2.23, +8.40] (negative values mean degradation).

### Secondary: `sediment` against `dual_fixed__c=0.03`

- Status: supported.

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment | dual_fixed__c=0.03 | Q1_stable/accuracy@16384 | +6.25 pp | [+5.54, +6.98] | 76.17 | 69.92 | 76.18 | 69.94 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | Q2_stable/accuracy@16384 | +8.32 pp | [+7.67, +8.96] | 73.97 | 65.65 | 73.96 | 65.63 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | Q3_stable/accuracy@16384 | +8.85 pp | [+8.22, +9.46] | 74.40 | 65.55 | 74.41 | 65.55 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | Q4_stable/accuracy@16384 | +8.60 pp | [+7.81, +9.34] | 74.79 | 66.19 | 74.79 | 66.18 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | horizon_drop/horizon_drop@16384 | -0.14 pp | [-3.36, +3.14] | -4.36 | -4.22 | -4.36 | -4.22 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | final_quarter_stable/accuracy@512 | +8.74 pp | [+5.47, +11.90] | 79.15 | 70.41 | 79.03 | 70.29 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | final_quarter_stable/accuracy@1024 | +6.97 pp | [+4.48, +9.41] | 76.21 | 69.25 | 76.34 | 69.29 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | final_quarter_stable/accuracy@4096 | +7.02 pp | [+5.84, +8.22] | 74.58 | 67.56 | 74.54 | 67.58 | 64/64 | broadcast | 0 |
| sediment | dual_fixed__c=0.03 | primary | +8.60 pp | [+7.81, +9.34] | 74.79 | 66.19 | 74.79 | 66.18 | 64/64 | broadcast | 0 |

- horizon_drop of `sediment`: -4.36 pp [-7.22, -1.54] (negative values mean degradation).
- horizon_drop of `dual_fixed__c=0.03`: -4.22 pp [-7.35, -1.08] (negative values mean degradation).

### Secondary: `sediment` against `dual_novelty__g_hi=0.2__g_lo=0.03`

- Status: not_evaluated_h1_not_supported.

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | Q1_stable/accuracy@16384 | -0.88 pp | [-1.36, -0.40] | 76.17 | 77.06 | 76.18 | 77.07 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | Q2_stable/accuracy@16384 | -2.59 pp | [-3.04, -2.17] | 73.97 | 76.55 | 73.96 | 76.54 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | Q3_stable/accuracy@16384 | -2.61 pp | [-3.06, -2.16] | 74.40 | 77.01 | 74.41 | 77.01 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | Q4_stable/accuracy@16384 | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | horizon_drop/horizon_drop@16384 | -9.69 pp | [-12.64, -6.61] | -4.36 | 5.33 | -4.36 | 5.33 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | final_quarter_stable/accuracy@512 | +7.32 pp | [+4.19, +10.27] | 79.15 | 71.83 | 79.03 | 71.40 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | final_quarter_stable/accuracy@1024 | +0.84 pp | [-1.07, +2.83] | 76.21 | 75.37 | 76.34 | 75.58 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | final_quarter_stable/accuracy@4096 | -2.97 pp | [-3.71, -2.26] | 74.58 | 77.55 | 74.54 | 77.52 | 64/64 | broadcast | 0 |
| sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | primary | -2.37 pp | [-2.83, -1.92] | 74.79 | 77.16 | 74.79 | 77.15 | 64/64 | broadcast | 0 |

- horizon_drop of `sediment`: -4.36 pp [-7.22, -1.54] (negative values mean degradation).
- horizon_drop of `dual_novelty__g_hi=0.2__g_lo=0.03`: +5.33 pp [+2.23, +8.40] (negative values mean degradation).

Idle-gap diagnostic (pooled over write counts; persistent-value accuracy after the gap; G = 0 is the no-gap control):

| method | key mode | override | gap | accuracy (%) | conditional retention (%) | persistence (%) |
|---|---|---|---|---|---|---|
| sediment_twopath | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| sediment_twopath | random_unit | 0 | 512 | 97.97 | 97.97 | 97.97 |
| sediment_twopath | random_unit | 0 | 2048 | 84.38 | 84.38 | 84.38 |
| sediment_twopath | random_unit | 0 | 8192 | 77.97 | 77.97 | 77.97 |
| sediment_twopath | random_unit | 1 | 0 | 99.53 | 100.00 | 100.00 |
| sediment_twopath | random_unit | 1 | 32 | 99.22 | 99.22 | 98.75 |
| sediment_twopath | random_unit | 1 | 128 | 97.03 | 97.02 | 96.56 |
| sediment_twopath | random_unit | 1 | 512 | 91.56 | 91.52 | 91.09 |
| sediment_twopath | random_unit | 1 | 2048 | 76.09 | 75.98 | 75.62 |
| sediment_twopath | random_unit | 1 | 8192 | 58.59 | 58.71 | 58.75 |
| sediment | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| sediment | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| sediment | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| sediment | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| sediment | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| sediment | random_unit | 0 | 512 | 100.00 | 100.00 | 100.00 |
| sediment | random_unit | 0 | 2048 | 92.97 | 92.97 | 92.97 |
| sediment | random_unit | 0 | 8192 | 84.38 | 84.38 | 84.38 |
| sediment | random_unit | 1 | 0 | 93.12 | 100.00 | 100.00 |
| sediment | random_unit | 1 | 32 | 92.66 | 98.15 | 97.03 |
| sediment | random_unit | 1 | 128 | 91.88 | 94.13 | 90.31 |
| sediment | random_unit | 1 | 512 | 90.16 | 92.62 | 88.44 |
| sediment | random_unit | 1 | 2048 | 77.97 | 78.86 | 74.22 |
| sediment | random_unit | 1 | 8192 | 60.16 | 59.56 | 56.25 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 1 | 0 | 0.00 | n/a | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 1 | 32 | 0.00 | n/a | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 1 | 128 | 0.00 | n/a | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 1 | 512 | 0.00 | n/a | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 1 | 2048 | 0.00 | n/a | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | orthogonal_qr | 1 | 8192 | 0.00 | n/a | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 0 | 512 | 89.84 | 89.84 | 89.84 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 0 | 2048 | 53.91 | 53.91 | 53.91 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 0 | 8192 | 39.84 | 39.84 | 39.84 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 1 | 0 | 21.09 | 100.00 | 100.00 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 1 | 32 | 25.78 | 96.30 | 93.75 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 1 | 128 | 30.47 | 88.89 | 85.94 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 1 | 512 | 42.19 | 74.07 | 62.50 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 1 | 2048 | 28.91 | 33.33 | 29.69 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | random_unit | 1 | 8192 | 22.66 | 33.33 | 32.03 |
| dual_fixed__c=0.03 | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 1 | 0 | 50.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 1 | 32 | 50.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 1 | 128 | 50.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 1 | 512 | 50.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 1 | 2048 | 50.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | orthogonal_qr | 1 | 8192 | 50.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | random_unit | 0 | 128 | 99.22 | 99.22 | 99.22 |
| dual_fixed__c=0.03 | random_unit | 0 | 512 | 72.66 | 72.66 | 72.66 |
| dual_fixed__c=0.03 | random_unit | 0 | 2048 | 42.19 | 42.19 | 42.19 |
| dual_fixed__c=0.03 | random_unit | 0 | 8192 | 19.53 | 19.53 | 19.53 |
| dual_fixed__c=0.03 | random_unit | 1 | 0 | 57.03 | 100.00 | 100.00 |
| dual_fixed__c=0.03 | random_unit | 1 | 32 | 60.94 | 100.00 | 96.09 |
| dual_fixed__c=0.03 | random_unit | 1 | 128 | 64.06 | 94.52 | 85.94 |
| dual_fixed__c=0.03 | random_unit | 1 | 512 | 51.56 | 71.23 | 56.25 |
| dual_fixed__c=0.03 | random_unit | 1 | 2048 | 29.69 | 38.36 | 28.91 |
| dual_fixed__c=0.03 | random_unit | 1 | 8192 | 21.88 | 30.14 | 25.78 |
| dual_twopath_rule__h=9 | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | random_unit | 0 | 0 | 90.62 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | random_unit | 0 | 32 | 91.41 | 100.00 | 99.22 |
| dual_twopath_rule__h=9 | random_unit | 0 | 128 | 89.06 | 98.28 | 98.44 |
| dual_twopath_rule__h=9 | random_unit | 0 | 512 | 86.72 | 95.69 | 93.75 |
| dual_twopath_rule__h=9 | random_unit | 0 | 2048 | 77.34 | 85.34 | 77.34 |
| dual_twopath_rule__h=9 | random_unit | 0 | 8192 | 68.75 | 75.86 | 68.75 |
| dual_twopath_rule__h=9 | random_unit | 1 | 0 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | random_unit | 1 | 32 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | random_unit | 1 | 128 | 100.00 | 100.00 | 100.00 |
| dual_twopath_rule__h=9 | random_unit | 1 | 512 | 98.44 | 98.44 | 98.44 |
| dual_twopath_rule__h=9 | random_unit | 1 | 2048 | 87.50 | 87.50 | 87.50 |
| dual_twopath_rule__h=9 | random_unit | 1 | 8192 | 81.25 | 81.25 | 81.25 |
| table_refute__h=9 | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 0 | 512 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 1 | 0 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 1 | 32 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 1 | 128 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 1 | 512 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| table_refute__h=9 | random_unit | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_instant | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_instant | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_instant | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_instant | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_instant | random_unit | 0 | 512 | 100.00 | 100.00 | 100.00 |
| dual_instant | random_unit | 0 | 2048 | 92.97 | 92.97 | 92.97 |
| dual_instant | random_unit | 0 | 8192 | 84.38 | 84.38 | 84.38 |
| dual_instant | random_unit | 1 | 0 | 92.97 | 100.00 | 100.00 |
| dual_instant | random_unit | 1 | 32 | 92.97 | 98.49 | 97.19 |
| dual_instant | random_unit | 1 | 128 | 92.50 | 94.62 | 90.47 |
| dual_instant | random_unit | 1 | 512 | 90.31 | 92.77 | 88.44 |
| dual_instant | random_unit | 1 | 2048 | 78.28 | 79.16 | 74.38 |
| dual_instant | random_unit | 1 | 8192 | 60.31 | 59.66 | 56.25 |
| dual_trainable_constant | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | orthogonal_qr | 1 | 0 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | orthogonal_qr | 1 | 32 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | orthogonal_qr | 1 | 128 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | orthogonal_qr | 1 | 512 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | orthogonal_qr | 1 | 2048 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | orthogonal_qr | 1 | 8192 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| dual_trainable_constant | random_unit | 0 | 128 | 99.22 | 99.22 | 99.22 |
| dual_trainable_constant | random_unit | 0 | 512 | 89.06 | 89.06 | 89.06 |
| dual_trainable_constant | random_unit | 0 | 2048 | 76.56 | 76.56 | 76.56 |
| dual_trainable_constant | random_unit | 0 | 8192 | 70.31 | 70.31 | 70.31 |
| dual_trainable_constant | random_unit | 1 | 0 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | random_unit | 1 | 32 | 0.00 | n/a | 100.00 |
| dual_trainable_constant | random_unit | 1 | 128 | 2.34 | n/a | 97.66 |
| dual_trainable_constant | random_unit | 1 | 512 | 10.16 | n/a | 77.34 |
| dual_trainable_constant | random_unit | 1 | 2048 | 14.84 | n/a | 56.25 |
| dual_trainable_constant | random_unit | 1 | 8192 | 12.50 | n/a | 60.94 |
| gated_delta_single | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | orthogonal_qr | 1 | 0 | 0.00 | n/a | 100.00 |
| gated_delta_single | orthogonal_qr | 1 | 32 | 0.00 | n/a | 100.00 |
| gated_delta_single | orthogonal_qr | 1 | 128 | 0.00 | n/a | 100.00 |
| gated_delta_single | orthogonal_qr | 1 | 512 | 0.00 | n/a | 100.00 |
| gated_delta_single | orthogonal_qr | 1 | 2048 | 0.00 | n/a | 100.00 |
| gated_delta_single | orthogonal_qr | 1 | 8192 | 0.00 | n/a | 100.00 |
| gated_delta_single | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| gated_delta_single | random_unit | 0 | 512 | 98.44 | 98.44 | 98.44 |
| gated_delta_single | random_unit | 0 | 2048 | 89.84 | 89.84 | 89.84 |
| gated_delta_single | random_unit | 0 | 8192 | 85.62 | 85.62 | 85.62 |
| gated_delta_single | random_unit | 1 | 0 | 0.00 | n/a | 100.00 |
| gated_delta_single | random_unit | 1 | 32 | 1.88 | n/a | 98.12 |
| gated_delta_single | random_unit | 1 | 128 | 4.84 | n/a | 95.16 |
| gated_delta_single | random_unit | 1 | 512 | 31.87 | n/a | 62.34 |
| gated_delta_single | random_unit | 1 | 2048 | 37.03 | n/a | 43.75 |
| gated_delta_single | random_unit | 1 | 8192 | 27.66 | n/a | 50.47 |
| delta_single | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| delta_single | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| delta_single | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| delta_single | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| delta_single | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| delta_single | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| delta_single | orthogonal_qr | 1 | 0 | 0.00 | n/a | 100.00 |
| delta_single | orthogonal_qr | 1 | 32 | 0.00 | n/a | 100.00 |
| delta_single | orthogonal_qr | 1 | 128 | 0.00 | n/a | 100.00 |
| delta_single | orthogonal_qr | 1 | 512 | 0.00 | n/a | 100.00 |
| delta_single | orthogonal_qr | 1 | 2048 | 0.00 | n/a | 100.00 |
| delta_single | orthogonal_qr | 1 | 8192 | 0.00 | n/a | 100.00 |
| delta_single | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| delta_single | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| delta_single | random_unit | 0 | 128 | 99.22 | 99.22 | 99.22 |
| delta_single | random_unit | 0 | 512 | 92.97 | 92.97 | 92.97 |
| delta_single | random_unit | 0 | 2048 | 86.72 | 86.72 | 86.72 |
| delta_single | random_unit | 0 | 8192 | 82.81 | 82.81 | 82.81 |
| delta_single | random_unit | 1 | 0 | 0.00 | n/a | 100.00 |
| delta_single | random_unit | 1 | 32 | 0.78 | n/a | 99.22 |
| delta_single | random_unit | 1 | 128 | 1.56 | n/a | 94.53 |
| delta_single | random_unit | 1 | 512 | 7.03 | n/a | 79.69 |
| delta_single | random_unit | 1 | 2048 | 7.81 | n/a | 67.19 |
| delta_single | random_unit | 1 | 8192 | 7.81 | n/a | 72.66 |
| table_threshold__h=8 | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 0 | 512 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 1 | 0 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 1 | 32 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 1 | 128 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 1 | 512 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | random_unit | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 0 | 512 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 1 | 0 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 1 | 32 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 1 | 128 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 1 | 512 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| bayes_known_smoothed | random_unit | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 0 | 0 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 0 | 32 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 0 | 128 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 0 | 512 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 1 | 0 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 1 | 32 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 1 | 128 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 1 | 512 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| oracle | orthogonal_qr | 1 | 8192 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 0 | 0 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 0 | 32 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 0 | 128 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 0 | 512 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 0 | 2048 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 0 | 8192 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 1 | 0 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 1 | 32 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 1 | 128 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 1 | 512 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 1 | 2048 | 100.00 | 100.00 | 100.00 |
| oracle | random_unit | 1 | 8192 | 100.00 | 100.00 | 100.00 |

- Largest gap, orthogonal_qr/G8192: sediment_twopath minus `dual_novelty__g_hi=0.2__g_lo=0.03` = 0.00 pp [0.00, 0.00].
- Largest gap, random_unit/G8192: sediment_twopath minus `dual_novelty__g_hi=0.2__g_lo=0.03` = 38.12 pp [29.38, 46.88].
- Largest gap, orthogonal_qr/G8192: sediment minus `dual_fixed__c=0.03` = 0.00 pp [0.00, 0.00].
- Largest gap, random_unit/G8192: sediment minus `dual_fixed__c=0.03` = 64.84 pp [56.72, 72.81].
- Largest gap, orthogonal_qr/G8192: sediment minus `dual_novelty__g_hi=0.2__g_lo=0.03` = 0.00 pp [0.00, 0.00].
- Largest gap, random_unit/G8192: sediment minus `dual_novelty__g_hi=0.2__g_lo=0.03` = 44.53 pp [35.94, 53.12].

## Conditional strata, calibration and state diagnostics

ID test streams at horizon 16384: episode macro means (proportions in %), and the paired difference sediment_twopath minus `dual_novelty__g_hi=0.2__g_lo=0.03`. Strata overlap by design (research.md 8.2). These rows are descriptive.

### Conditional strata (research.md 8.2)

| row | metric | sediment_twopath | sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | dual_fixed__c=0.03 | dual_twopath_rule__h=9 | table_refute__h=9 | dual_instant | dual_trainable_constant | gated_delta_single | delta_single | table_threshold__h=8 | bayes_known_smoothed | bayes_known_exact | oracle | chance | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stable_regime | accuracy | 79.03 | 83.96 | 85.38 | 68.38 | 70.18 | 80.73 | 83.78 | 87.07 | 99.40 | 99.73 | 56.97 | 81.02 | 81.02 | 100.00 | 6.25 | -6.35 pp | [-6.84, -5.86] |
| stable_regime | nll | 0.501 | 0.435 | 0.710 | 1.311 | 1.838 | n/a | 0.441 | 0.392 | 0.266 | 0.026 | n/a | 0.259 | 0.259 | 0.000 | 2.773 | -0.209 | [-0.229, -0.190] |
| ordinary_stable | accuracy | 97.56 | 98.36 | 99.50 | 92.51 | 90.84 | 99.86 | 98.21 | 92.09 | 99.69 | 99.82 | 74.96 | 99.94 | 99.94 | 100.00 | 6.25 | -1.94 pp | [-2.25, -1.65] |
| ordinary_stable | nll | 0.105 | 0.127 | 0.398 | 0.780 | 0.437 | n/a | 0.132 | 0.240 | 0.233 | 0.021 | n/a | 0.009 | 0.009 | 0.000 | 2.773 | -0.293 | [-0.306, -0.279] |
| recent_permanent | accuracy | 44.73 | 57.31 | 59.24 | 23.73 | 31.96 | 45.36 | 57.06 | 77.78 | 98.87 | 99.57 | 23.66 | 46.05 | 46.05 | 100.00 | 6.25 | -14.51 pp | [-15.47, -13.50] |
| recent_permanent | nll | 1.234 | 1.005 | 1.288 | 2.295 | 4.430 | n/a | 1.011 | 0.673 | 0.327 | 0.034 | n/a | 0.722 | 0.722 | 0.000 | 2.773 | -0.054 | [-0.093, -0.017] |
| recent_permanent | wrong_old_value_rate | 52.31 | 35.37 | 34.85 | 52.30 | 57.26 | 54.64 | 35.55 | 15.36 | 0.88 | 0.20 | 43.17 | 53.95 | 53.95 | 0.00 | 6.25 | +17.47 pp | [+16.49, +18.38] |
| active_temporary | accuracy | 81.29 | 57.96 | 61.37 | 63.89 | 91.18 | 98.84 | 57.91 | 29.16 | 1.58 | 0.31 | 55.76 | 98.47 | 98.47 | 100.00 | 6.25 | +19.92 pp | [+19.15, +20.66] |
| active_temporary | nll | 0.784 | 1.335 | 1.305 | 1.474 | 0.454 | n/a | 1.340 | 2.402 | 2.558 | 7.193 | n/a | 0.352 | 0.352 | 0.000 | 2.773 | -0.521 | [-0.537, -0.502] |
| rapid_tracking | accuracy | 99.41 | 99.41 | 99.41 | 99.41 | 99.41 | 100.00 | 99.41 | 99.41 | 98.32 | 99.41 | 100.00 | 100.00 | 100.00 | 100.00 | 6.25 | +0.00 pp | [+0.00, +0.00] |
| rapid_tracking | nll | 0.041 | 0.041 | 0.041 | 0.041 | 0.041 | n/a | 0.041 | 0.041 | 0.370 | 0.041 | n/a | 0.000 | 0.000 | 0.000 | 2.773 | +0.000 | [+0.000, +0.000] |
| post_reversion/0 | accuracy | 95.20 | 95.36 | 95.60 | 66.19 | 84.33 | 98.82 | 95.30 | 45.42 | 98.05 | 99.27 | 50.46 | 99.02 | 99.02 | 100.00 | 6.25 | -0.40 pp | [-0.98, +0.20] |
| post_reversion/0 | nll | 0.154 | 0.247 | 0.625 | 1.389 | 0.998 | n/a | 0.249 | 1.200 | 0.555 | 0.055 | n/a | 0.023 | 0.023 | 0.000 | 2.773 | -0.471 | [-0.485, -0.454] |
| post_reversion/1 | accuracy | 96.70 | 96.65 | 97.13 | 70.12 | 85.21 | 99.01 | 96.56 | 93.37 | 99.61 | 99.69 | 49.37 | 99.26 | 99.26 | 100.00 | 6.25 | -0.42 pp | [-0.87, +0.01] |
| post_reversion/1 | nll | 0.123 | 0.212 | 0.570 | 1.283 | 0.809 | n/a | 0.213 | 0.411 | 0.354 | 0.032 | n/a | 0.022 | 0.022 | 0.000 | 2.773 | -0.447 | [-0.456, -0.438] |
| post_reversion/2 | accuracy | 97.23 | 97.37 | 98.23 | 75.34 | 85.40 | 98.70 | 97.30 | 99.73 | 99.87 | 99.91 | 49.87 | 98.93 | 98.93 | 100.00 | 6.25 | -1.00 pp | [-1.39, -0.63] |
| post_reversion/2 | nll | 0.109 | 0.188 | 0.522 | 1.161 | 0.730 | n/a | 0.189 | 0.170 | 0.270 | 0.020 | n/a | 0.025 | 0.025 | 0.000 | 2.773 | -0.413 | [-0.422, -0.405] |
| post_reversion/3-4 | accuracy | 97.55 | 97.76 | 98.88 | 81.45 | 86.31 | 98.80 | 97.72 | 99.94 | 99.91 | 99.93 | 50.40 | 99.04 | 99.04 | 100.00 | 6.25 | -1.33 pp | [-1.62, -1.05] |
| post_reversion/3-4 | nll | 0.104 | 0.174 | 0.467 | 1.009 | 0.620 | n/a | 0.175 | 0.075 | 0.210 | 0.016 | n/a | 0.023 | 0.023 | 0.000 | 2.773 | -0.363 | [-0.371, -0.356] |
| post_reversion/5+ | accuracy | 98.35 | 98.58 | 99.72 | 94.50 | 90.98 | 99.52 | 98.47 | 100.00 | 99.98 | 99.94 | 84.86 | 99.81 | 99.81 | 100.00 | 6.25 | -1.37 pp | [-1.66, -1.11] |
| post_reversion/5+ | nll | 0.085 | 0.128 | 0.321 | 0.607 | 0.384 | n/a | 0.133 | 0.024 | 0.127 | 0.012 | n/a | 0.007 | 0.007 | 0.000 | 2.773 | -0.236 | [-0.249, -0.222] |
| post_permanent_all/1 | accuracy | 7.01 | 21.08 | 10.74 | 3.15 | 2.28 | 1.22 | 21.31 | 4.26 | 94.24 | 98.37 | 2.74 | 1.44 | 1.44 | 100.00 | 6.25 | -3.73 pp | [-4.76, -2.70] |
| post_permanent_all/1 | nll | 1.931 | 1.639 | 2.086 | 3.315 | 7.264 | n/a | 1.639 | 2.704 | 0.632 | 0.083 | n/a | 1.352 | 1.352 | 0.000 | 2.773 | -0.155 | [-0.250, -0.025] |
| post_permanent_all/1 | wrong_old_value_rate | 92.76 | 69.87 | 76.79 | 67.09 | 96.82 | 98.78 | 69.58 | 83.46 | 5.76 | 1.02 | 56.11 | 98.56 | 98.56 | 0.00 | 6.25 | +15.97 pp | [+14.66, +17.30] |
| post_permanent_all/2 | accuracy | 20.25 | 27.12 | 17.34 | 3.93 | 14.74 | 12.45 | 27.30 | 45.16 | 87.14 | 87.41 | 3.17 | 12.68 | 12.68 | 100.00 | 6.25 | +2.91 pp | [+1.39, +4.49] |
| post_permanent_all/2 | nll | 1.684 | 1.558 | 1.921 | 3.073 | 5.926 | n/a | 1.557 | 1.312 | 0.693 | 0.883 | n/a | 1.274 | 1.274 | 0.000 | 2.773 | -0.237 | [-0.302, -0.167] |
| post_permanent_all/2 | wrong_old_value_rate | 76.01 | 58.61 | 69.88 | 65.59 | 82.89 | 87.55 | 58.37 | 49.79 | 1.59 | 1.13 | 55.92 | 87.32 | 87.32 | 0.00 | 6.25 | +6.13 pp | [+4.60, +7.65] |
| post_permanent_all/3-4 | accuracy | 32.92 | 30.55 | 26.28 | 5.88 | 26.87 | 27.64 | 30.72 | 76.90 | 74.41 | 74.48 | 3.06 | 27.82 | 27.82 | 100.00 | 6.25 | +6.64 pp | [+5.08, +8.11] |
| post_permanent_all/3-4 | nll | 1.535 | 1.598 | 1.790 | 2.815 | 4.784 | n/a | 1.599 | 0.919 | 0.941 | 1.816 | n/a | 1.125 | 1.125 | 0.000 | 2.773 | -0.255 | [-0.289, -0.223] |
| post_permanent_all/3-4 | wrong_old_value_rate | 59.15 | 50.24 | 59.12 | 64.49 | 68.43 | 72.36 | 49.97 | 9.02 | 1.68 | 1.57 | 55.93 | 72.18 | 72.18 | 0.00 | 6.25 | +0.03 pp | [-1.45, +1.52] |
| post_permanent_all/5-8 | accuracy | 48.98 | 40.17 | 45.74 | 13.96 | 44.74 | 50.87 | 40.04 | 67.21 | 61.85 | 61.90 | 11.61 | 51.47 | 51.47 | 100.00 | 6.25 | +3.24 pp | [+2.04, +4.47] |
| post_permanent_all/5-8 | nll | 1.350 | 1.560 | 1.570 | 2.410 | 3.368 | n/a | 1.564 | 1.221 | 1.256 | 2.767 | n/a | 0.752 | 0.752 | 0.000 | 2.773 | -0.220 | [-0.244, -0.197] |
| post_permanent_all/5-8 | wrong_old_value_rate | 37.81 | 34.30 | 34.39 | 58.67 | 45.82 | 49.13 | 34.35 | 2.68 | 2.33 | 2.25 | 51.76 | 48.53 | 48.53 | 0.00 | 6.25 | +3.42 pp | [+2.06, +4.73] |
| post_permanent_all/9-16 | accuracy | 71.68 | 62.98 | 71.15 | 37.20 | 70.99 | 97.23 | 62.49 | 65.16 | 62.12 | 61.97 | 42.08 | 97.76 | 97.77 | 100.00 | 6.25 | +0.52 pp | [-0.48, +1.53] |
| post_permanent_all/9-16 | nll | 0.876 | 1.156 | 1.174 | 1.876 | 1.661 | n/a | 1.165 | 1.212 | 1.204 | 2.759 | n/a | 0.176 | 0.176 | 0.000 | 2.773 | -0.298 | [-0.324, -0.272] |
| post_permanent_all/9-16 | wrong_old_value_rate | 16.26 | 14.53 | 10.34 | 40.21 | 14.58 | 2.77 | 14.91 | 2.77 | 2.72 | 2.68 | 30.53 | 2.19 | 2.19 | 0.00 | 6.25 | +5.92 pp | [+4.87, +6.97] |
| post_permanent_all/17+ | accuracy | 93.48 | 87.87 | 91.13 | 88.97 | 91.83 | 99.88 | 87.72 | 69.38 | 63.28 | 62.81 | 70.62 | 99.74 | 99.74 | 100.00 | 6.25 | +2.35 pp | [+1.96, +2.75] |
| post_permanent_all/17+ | nll | 0.298 | 0.465 | 0.613 | 0.847 | 0.395 | n/a | 0.471 | 1.000 | 1.071 | 2.690 | n/a | 0.122 | 0.122 | 0.000 | 2.773 | -0.315 | [-0.325, -0.302] |
| post_permanent_all/17+ | wrong_old_value_rate | 1.62 | 1.91 | 1.19 | 5.62 | 1.06 | 0.12 | 2.00 | 2.11 | 2.48 | 2.49 | 7.64 | 0.07 | 0.07 | 0.00 | 6.25 | +0.44 pp | [+0.22, +0.67] |
| post_permanent_clean/1 | accuracy | 7.01 | 21.08 | 10.74 | 3.15 | 2.28 | 1.22 | 21.31 | 4.26 | 94.24 | 98.37 | 2.74 | 1.44 | 1.44 | 100.00 | 6.25 | -3.73 pp | [-4.76, -2.70] |
| post_permanent_clean/1 | nll | 1.931 | 1.639 | 2.086 | 3.315 | 7.264 | n/a | 1.639 | 2.704 | 0.632 | 0.083 | n/a | 1.352 | 1.352 | 0.000 | 2.773 | -0.155 | [-0.250, -0.025] |
| post_permanent_clean/1 | wrong_old_value_rate | 92.76 | 69.87 | 76.79 | 67.09 | 96.82 | 98.78 | 69.58 | 83.46 | 5.76 | 1.02 | 56.11 | 98.56 | 98.56 | 0.00 | 6.25 | +15.97 pp | [+14.66, +17.30] |
| post_permanent_clean/2 | accuracy | 14.13 | 30.01 | 18.85 | 3.89 | 4.65 | 1.32 | 30.21 | 50.99 | 99.01 | 99.30 | 3.18 | 1.58 | 1.58 | 100.00 | 6.25 | -4.72 pp | [-6.12, -3.37] |
| post_permanent_clean/2 | nll | 1.746 | 1.421 | 1.868 | 3.044 | 6.625 | n/a | 1.419 | 1.114 | 0.390 | 0.050 | n/a | 1.381 | 1.381 | 0.000 | 2.773 | -0.123 | [-0.195, -0.039] |
| post_permanent_clean/2 | wrong_old_value_rate | 85.07 | 61.52 | 70.17 | 66.15 | 92.96 | 98.68 | 61.31 | 46.24 | 0.97 | 0.41 | 56.60 | 98.42 | 98.42 | 0.00 | 6.25 | +14.90 pp | [+13.46, +16.32] |
| post_permanent_clean/3-4 | accuracy | 19.75 | 36.00 | 29.78 | 6.95 | 5.04 | 1.14 | 36.19 | 96.30 | 99.61 | 99.69 | 3.11 | 1.39 | 1.39 | 100.00 | 6.25 | -10.03 pp | [-11.56, -8.47] |
| post_permanent_clean/3-4 | nll | 1.668 | 1.302 | 1.648 | 2.704 | 6.280 | n/a | 1.302 | 0.364 | 0.297 | 0.029 | n/a | 1.397 | 1.397 | 0.000 | 2.773 | +0.020 | [-0.028, +0.066] |
| post_permanent_clean/3-4 | wrong_old_value_rate | 79.24 | 56.62 | 61.92 | 64.24 | 91.22 | 98.86 | 56.40 | 3.51 | 0.34 | 0.17 | 55.82 | 98.61 | 98.61 | 0.00 | 6.25 | +17.33 pp | [+15.77, +18.80] |
| post_permanent_clean/5-8 | accuracy | 26.13 | 45.27 | 54.82 | 20.42 | 7.60 | 1.18 | 45.00 | 99.83 | 99.82 | 99.92 | 21.33 | 2.37 | 2.37 | 100.00 | 6.25 | -28.68 pp | [-30.85, -26.26] |
| post_permanent_clean/5-8 | nll | 1.665 | 1.169 | 1.296 | 2.105 | 5.830 | n/a | 1.177 | 0.095 | 0.219 | 0.017 | n/a | 1.179 | 1.179 | 0.000 | 2.773 | +0.370 | [+0.320, +0.413] |
| post_permanent_clean/5-8 | wrong_old_value_rate | 71.30 | 46.41 | 40.07 | 57.05 | 86.11 | 98.82 | 46.66 | 0.17 | 0.16 | 0.04 | 46.31 | 97.63 | 97.63 | 0.00 | 6.25 | +31.23 pp | [+29.05, +33.20] |
| post_permanent_clean/9-16 | accuracy | 34.96 | 61.65 | 86.17 | 64.62 | 41.46 | 100.00 | 59.70 | 100.00 | 99.98 | 99.96 | 100.00 | 100.00 | 100.00 | 100.00 | 6.25 | -51.22 pp | [-56.03, -46.53] |
| post_permanent_clean/9-16 | nll | 1.648 | 0.984 | 0.859 | 1.301 | 3.597 | n/a | 1.017 | 0.029 | 0.147 | 0.011 | n/a | 0.000 | 0.000 | 0.000 | 2.773 | +0.789 | [+0.682, +0.903] |
| post_permanent_clean/9-16 | wrong_old_value_rate | 60.41 | 30.28 | 12.87 | 27.27 | 51.67 | 0.00 | 31.98 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 6.25 | +47.54 pp | [+43.29, +51.94] |
| post_permanent_clean/17+ | accuracy | 50.46 | 82.46 | 99.08 | 98.26 | 90.34 | 100.00 | 79.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 6.25 | -48.62 pp | [-59.10, -38.45] |
| post_permanent_clean/17+ | nll | 1.433 | 0.646 | 0.444 | 0.542 | 0.570 | n/a | 0.723 | 0.014 | 0.100 | 0.010 | n/a | 0.000 | 0.000 | 0.000 | 2.773 | +0.989 | [+0.732, +1.264] |
| post_permanent_clean/17+ | wrong_old_value_rate | 42.08 | 10.41 | 0.78 | 1.42 | 7.75 | 0.00 | 12.86 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 6.25 | +41.29 pp | [+32.62, +50.22] |
| global_event_age/0-15 | accuracy | 79.94 | 74.91 | 77.13 | 66.95 | 77.67 | 87.15 | 74.78 | 66.45 | 64.81 | 64.75 | 56.52 | 87.24 | 87.24 | 100.00 | 6.25 | +2.81 pp | [+2.41, +3.21] |
| global_event_age/0-15 | nll | 0.588 | 0.742 | 0.908 | 1.361 | 1.372 | n/a | 0.747 | 1.119 | 1.086 | 2.788 | n/a | 0.291 | 0.291 | 0.000 | 2.773 | -0.320 | [-0.331, -0.310] |
| global_event_age/16-63 | accuracy | 79.68 | 74.89 | 76.81 | 66.88 | 77.57 | 86.92 | 74.77 | 67.13 | 65.72 | 65.51 | 56.65 | 86.91 | 86.91 | 100.00 | 6.25 | +2.87 pp | [+2.37, +3.35] |
| global_event_age/16-63 | nll | 0.606 | 0.751 | 0.924 | 1.373 | 1.324 | n/a | 0.757 | 1.065 | 1.042 | 2.183 | n/a | 0.291 | 0.291 | 0.000 | 2.773 | -0.318 | [-0.330, -0.305] |
| global_event_age/64-255 | accuracy | 79.47 | 74.26 | 76.16 | 66.00 | 76.94 | 87.06 | 74.10 | 67.36 | 65.17 | 64.00 | 56.49 | 87.12 | 87.12 | 100.00 | 6.25 | +3.30 pp | [+2.69, +3.90] |
| global_event_age/64-255 | nll | 0.653 | 0.797 | 0.965 | 1.394 | 1.303 | n/a | 0.802 | 1.052 | 1.048 | 1.934 | n/a | 0.294 | 0.294 | 0.000 | 2.773 | -0.312 | [-0.326, -0.297] |
| global_event_age/256+ | accuracy | 76.93 | 73.82 | 77.72 | 63.35 | 74.54 | 84.20 | 73.63 | 73.71 | 70.67 | 70.73 | 54.77 | 84.20 | 84.20 | 100.00 | 6.25 | -0.79 pp | [-4.79, +3.08] |
| global_event_age/256+ | nll | 0.705 | 0.798 | 0.976 | 1.397 | 1.315 | n/a | 0.802 | 0.913 | 0.951 | 1.583 | n/a | 0.310 | 0.310 | 0.000 | 2.773 | -0.271 | [-0.351, -0.188] |

### Calibration on the primary window (research.md 8.4)

ECE uses 10 equal-width confidence bins per episode. Probability metrics are not applicable to methods without probabilistic outputs (n/a).

| row | metric | sediment_twopath | sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | dual_fixed__c=0.03 | dual_twopath_rule__h=9 | table_refute__h=9 | dual_instant | dual_trainable_constant | gated_delta_single | delta_single | table_threshold__h=8 | bayes_known_smoothed | bayes_known_exact | oracle | chance | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final_quarter_stable | accuracy | 79.91 | 74.79 | 77.16 | 66.19 | 78.16 | 87.10 | 74.66 | 66.88 | 65.01 | 64.83 | 54.96 | 87.21 | 87.21 | 100.00 | 6.25 | +2.75 pp | [+2.15, +3.36] |
| final_quarter_stable | nll | 0.597 | 0.756 | 0.900 | 1.342 | 1.327 | n/a | 0.761 | 1.086 | 1.072 | 2.551 | n/a | 0.292 | 0.292 | 0.000 | 2.773 | -0.302 | [-0.317, -0.288] |
| final_quarter_stable | brier | 0.291 | 0.349 | 0.386 | 0.539 | 0.388 | n/a | 0.351 | 0.502 | 0.521 | 0.685 | n/a | 0.189 | 0.189 | 0.000 | 0.938 | -0.095 | [-0.102, -0.088] |
| final_quarter_stable | ece | 0.051 | 0.059 | 0.225 | 0.189 | 0.164 | n/a | 0.060 | 0.158 | 0.129 | 0.332 | n/a | 0.020 | 0.020 | 0.000 | 0.000 | -0.174 | [-0.180, -0.167] |
| final_quarter_stable | tie_frequency | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | +0.00 pp | [+0.00, +0.00] |

### Gate saturation and write mass (research.md 8.3)

| row | metric | sediment_twopath | sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | dual_fixed__c=0.03 | dual_twopath_rule__h=9 | table_refute__h=9 | dual_instant | dual_trainable_constant | gated_delta_single | delta_single | table_threshold__h=8 | bayes_known_smoothed | bayes_known_exact | oracle | chance | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| observe/all | gate_mean | 24.10 | 15.51 | 6.33 | 3.00 | 51.16 | n/a | 15.06 | 24.14 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | +17.78 pp | [+16.32, +19.15] |
| observe/all | gate_low_fraction | 14.11 | 2.86 | 0.00 | 0.00 | 48.84 | n/a | 3.23 | 0.00 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | +14.11 pp | [+10.69, +18.39] |
| observe/all | gate_high_fraction | 0.17 | 0.11 | 0.00 | 0.00 | 51.16 | n/a | 0.11 | 0.00 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | +0.17 pp | [+0.15, +0.18] |
| observe/all | write_mass_per_1000_obs | 241.025 | 155.146 | 63.263 | 30.000 | 511.566 | n/a | 150.614 | 241.380 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | +177.761 | [+163.153, +191.514] |

### Slow-state norm and read residuals (research.md 8.3)

| row | metric | sediment_twopath | sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | dual_fixed__c=0.03 | dual_twopath_rule__h=9 | table_refute__h=9 | dual_instant | dual_trainable_constant | gated_delta_single | delta_single | table_threshold__h=8 | bayes_known_smoothed | bayes_known_exact | oracle | chance | sediment_twopath - dual_novelty__g_hi=0.2__g_lo=0.03 | 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| slow_state/t128 | frobenius_norm | 4.676 | 4.725 | 1.476 | 0.524 | 5.623 | n/a | 4.731 | 2.902 | 4.396 | 6.167 | n/a | n/a | n/a | n/a | n/a | +3.200 | [+3.159, +3.241] |
| slow_state/t128 | read_residual_p50 | 0.416 | 0.401 | 0.787 | 0.921 | 0.249 | n/a | 0.400 | 0.603 | 0.509 | 0.374 | n/a | n/a | n/a | n/a | n/a | -0.371 | [-0.380, -0.363] |
| slow_state/t128 | read_residual_p90 | 0.668 | 0.681 | 0.858 | 0.955 | 1.073 | n/a | 0.681 | 0.827 | 0.763 | 1.026 | n/a | n/a | n/a | n/a | n/a | -0.190 | [-0.206, -0.173] |
| slow_state/t128 | read_residual_p99 | 0.837 | 0.846 | 0.901 | 0.973 | 1.372 | n/a | 0.846 | 0.956 | 0.897 | 1.357 | n/a | n/a | n/a | n/a | n/a | -0.064 | [-0.086, -0.042] |
| slow_state/t256 | frobenius_norm | 4.669 | 4.626 | 1.758 | 0.818 | 5.976 | n/a | 4.631 | 3.625 | 4.224 | 6.561 | n/a | n/a | n/a | n/a | n/a | +2.911 | [+2.862, +2.958] |
| slow_state/t256 | read_residual_p50 | 0.481 | 0.460 | 0.780 | 0.888 | 0.253 | n/a | 0.459 | 0.594 | 0.583 | 0.470 | n/a | n/a | n/a | n/a | n/a | -0.299 | [-0.312, -0.285] |
| slow_state/t256 | read_residual_p90 | 0.789 | 0.807 | 0.891 | 0.957 | 1.143 | n/a | 0.807 | 0.983 | 0.911 | 1.342 | n/a | n/a | n/a | n/a | n/a | -0.102 | [-0.120, -0.085] |
| slow_state/t256 | read_residual_p99 | 0.922 | 0.934 | 0.937 | 0.988 | 1.415 | n/a | 0.934 | 1.122 | 1.013 | 1.438 | n/a | n/a | n/a | n/a | n/a | -0.015 | [-0.033, +0.004] |
| slow_state/t512 | frobenius_norm | 4.817 | 4.625 | 2.179 | 1.238 | 6.372 | n/a | 4.625 | 4.294 | 4.145 | 6.863 | n/a | n/a | n/a | n/a | n/a | +2.638 | [+2.571, +2.703] |
| slow_state/t512 | read_residual_p50 | 0.543 | 0.552 | 0.752 | 0.848 | 0.296 | n/a | 0.551 | 0.616 | 0.647 | 0.568 | n/a | n/a | n/a | n/a | n/a | -0.210 | [-0.226, -0.194] |
| slow_state/t512 | read_residual_p90 | 0.842 | 0.860 | 0.894 | 0.956 | 1.214 | n/a | 0.860 | 1.049 | 0.976 | 1.393 | n/a | n/a | n/a | n/a | n/a | -0.052 | [-0.067, -0.037] |
| slow_state/t512 | read_residual_p99 | 0.980 | 1.002 | 0.959 | 1.002 | 1.453 | n/a | 1.001 | 1.188 | 1.069 | 1.495 | n/a | n/a | n/a | n/a | n/a | +0.021 | [+0.003, +0.040] |
| slow_state/t1024 | frobenius_norm | 5.103 | 4.714 | 2.668 | 1.756 | 6.750 | n/a | 4.709 | 4.770 | 4.223 | 6.983 | n/a | n/a | n/a | n/a | n/a | +2.435 | [+2.353, +2.516] |
| slow_state/t1024 | read_residual_p50 | 0.544 | 0.588 | 0.717 | 0.806 | 0.335 | n/a | 0.588 | 0.599 | 0.649 | 0.577 | n/a | n/a | n/a | n/a | n/a | -0.172 | [-0.191, -0.154] |
| slow_state/t1024 | read_residual_p90 | 0.866 | 0.882 | 0.873 | 0.954 | 1.253 | n/a | 0.882 | 1.014 | 0.978 | 1.390 | n/a | n/a | n/a | n/a | n/a | -0.007 | [-0.023, +0.009] |
| slow_state/t1024 | read_residual_p99 | 1.032 | 1.022 | 0.948 | 1.026 | 1.473 | n/a | 1.022 | 1.163 | 1.081 | 1.511 | n/a | n/a | n/a | n/a | n/a | +0.084 | [+0.064, +0.105] |
| slow_state/t2048 | frobenius_norm | 5.376 | 4.831 | 3.156 | 2.317 | 6.995 | n/a | 4.816 | 5.148 | 4.407 | 6.994 | n/a | n/a | n/a | n/a | n/a | +2.220 | [+2.132, +2.306] |
| slow_state/t2048 | read_residual_p50 | 0.551 | 0.617 | 0.691 | 0.762 | 0.331 | n/a | 0.619 | 0.595 | 0.647 | 0.554 | n/a | n/a | n/a | n/a | n/a | -0.140 | [-0.158, -0.122] |
| slow_state/t2048 | read_residual_p90 | 0.878 | 0.891 | 0.874 | 0.966 | 1.260 | n/a | 0.892 | 1.023 | 0.985 | 1.385 | n/a | n/a | n/a | n/a | n/a | +0.004 | [-0.008, +0.016] |
| slow_state/t2048 | read_residual_p99 | 1.030 | 1.036 | 0.962 | 1.055 | 1.487 | n/a | 1.036 | 1.157 | 1.083 | 1.506 | n/a | n/a | n/a | n/a | n/a | +0.068 | [+0.047, +0.089] |
| slow_state/t4096 | frobenius_norm | 5.497 | 4.906 | 3.518 | 2.788 | 7.134 | n/a | 4.886 | 5.259 | 4.523 | 6.967 | n/a | n/a | n/a | n/a | n/a | +1.979 | [+1.897, +2.060] |
| slow_state/t4096 | read_residual_p50 | 0.581 | 0.638 | 0.695 | 0.753 | 0.346 | n/a | 0.639 | 0.619 | 0.664 | 0.617 | n/a | n/a | n/a | n/a | n/a | -0.114 | [-0.128, -0.101] |
| slow_state/t4096 | read_residual_p90 | 0.882 | 0.898 | 0.883 | 0.981 | 1.265 | n/a | 0.899 | 1.027 | 0.987 | 1.389 | n/a | n/a | n/a | n/a | n/a | -0.001 | [-0.018, +0.015] |
| slow_state/t4096 | read_residual_p99 | 1.038 | 1.039 | 0.967 | 1.074 | 1.511 | n/a | 1.040 | 1.162 | 1.079 | 1.501 | n/a | n/a | n/a | n/a | n/a | +0.071 | [+0.049, +0.094] |
| slow_state/t8192 | frobenius_norm | 5.529 | 4.948 | 3.719 | 3.112 | 7.101 | n/a | 4.926 | 5.304 | 4.575 | 6.993 | n/a | n/a | n/a | n/a | n/a | +1.811 | [+1.733, +1.890] |
| slow_state/t8192 | read_residual_p50 | 0.562 | 0.624 | 0.691 | 0.761 | 0.347 | n/a | 0.626 | 0.606 | 0.646 | 0.565 | n/a | n/a | n/a | n/a | n/a | -0.129 | [-0.147, -0.112] |
| slow_state/t8192 | read_residual_p90 | 0.895 | 0.906 | 0.887 | 0.986 | 1.274 | n/a | 0.906 | 1.021 | 0.980 | 1.391 | n/a | n/a | n/a | n/a | n/a | +0.008 | [-0.004, +0.022] |
| slow_state/t8192 | read_residual_p99 | 1.045 | 1.054 | 0.963 | 1.078 | 1.495 | n/a | 1.055 | 1.162 | 1.078 | 1.494 | n/a | n/a | n/a | n/a | n/a | +0.082 | [+0.062, +0.103] |
| slow_state/t16384 | frobenius_norm | 5.560 | 4.992 | 3.810 | 3.304 | 7.167 | n/a | 4.969 | 5.339 | 4.605 | 7.011 | n/a | n/a | n/a | n/a | n/a | +1.750 | [+1.669, +1.832] |
| slow_state/t16384 | read_residual_p50 | 0.559 | 0.624 | 0.687 | 0.751 | 0.321 | n/a | 0.626 | 0.579 | 0.635 | 0.536 | n/a | n/a | n/a | n/a | n/a | -0.128 | [-0.148, -0.109] |
| slow_state/t16384 | read_residual_p90 | 0.878 | 0.894 | 0.876 | 0.992 | 1.288 | n/a | 0.894 | 1.018 | 0.982 | 1.391 | n/a | n/a | n/a | n/a | n/a | +0.001 | [-0.011, +0.014] |
| slow_state/t16384 | read_residual_p99 | 1.041 | 1.037 | 0.965 | 1.078 | 1.507 | n/a | 1.038 | 1.169 | 1.081 | 1.496 | n/a | n/a | n/a | n/a | n/a | +0.075 | [+0.057, +0.094] |

### Paired-prefix mixture metrics and recovery after reversion

Pre-divergence rows score the shared prefix against the old/new value mixture; post-divergence accuracy pools both branches. Recovery accuracy is the stable accuracy after a temporary burst of length D, pooled over distractor counts.

| row | metric | sediment_twopath | sediment | dual_novelty__g_hi=0.2__g_lo=0.03 | dual_fixed__c=0.03 | dual_twopath_rule__h=9 | table_refute__h=9 | dual_instant | dual_trainable_constant | gated_delta_single | delta_single | table_threshold__h=8 | bayes_known_smoothed | bayes_known_exact | oracle | chance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paired_prefix/m1/pre_divergence | nll_mix | 1.090 | 1.129 | 1.515 | 2.178 | 3.951 | n/a | 1.128 | 1.577 | 0.932 | 4.005 | n/a | 0.837 | n/a | n/a | n/a |
| paired_prefix/m1/pre_divergence | acc_mix | 50.00 | 49.61 | 50.00 | 50.00 | 50.00 | 50.00 | 49.61 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m1/pre_divergence | confidence | 0.738 | 0.702 | 0.278 | 0.193 | 0.994 | n/a | 0.701 | 0.839 | 0.497 | 0.995 | n/a | 0.750 | n/a | n/a | n/a |
| paired_prefix/m1/pre_divergence | entropy | 1.005 | 1.142 | 2.407 | 2.670 | 0.051 | n/a | 1.145 | 0.826 | 1.481 | 0.045 | n/a | 0.562 | n/a | n/a | n/a |
| paired_prefix/m2/pre_divergence | nll_mix | 1.090 | 1.084 | 1.476 | 2.141 | 3.957 | n/a | 1.084 | 1.229 | 1.013 | 4.005 | n/a | 0.842 | n/a | n/a | n/a |
| paired_prefix/m2/pre_divergence | acc_mix | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m2/pre_divergence | confidence | 0.735 | 0.687 | 0.279 | 0.185 | 0.994 | n/a | 0.686 | 0.641 | 0.599 | 0.995 | n/a | 0.754 | n/a | n/a | n/a |
| paired_prefix/m2/pre_divergence | entropy | 1.010 | 1.172 | 2.383 | 2.677 | 0.053 | n/a | 1.174 | 1.187 | 1.335 | 0.045 | n/a | 0.558 | n/a | n/a | n/a |
| paired_prefix/m4/pre_divergence | nll_mix | 1.066 | 1.065 | 1.436 | 2.059 | 3.826 | n/a | 1.065 | 1.348 | 1.167 | 4.005 | n/a | 0.847 | n/a | n/a | n/a |
| paired_prefix/m4/pre_divergence | acc_mix | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m4/pre_divergence | confidence | 0.713 | 0.658 | 0.288 | 0.178 | 0.987 | n/a | 0.658 | 0.734 | 0.698 | 0.995 | n/a | 0.757 | n/a | n/a | n/a |
| paired_prefix/m4/pre_divergence | entropy | 1.054 | 1.226 | 2.346 | 2.674 | 0.081 | n/a | 1.227 | 0.998 | 1.125 | 0.045 | n/a | 0.554 | n/a | n/a | n/a |
| paired_prefix/m8/pre_divergence | nll_mix | 1.017 | 1.004 | 1.425 | 1.934 | 3.752 | n/a | 1.005 | 2.042 | 1.420 | 4.005 | n/a | 0.813 | n/a | n/a | n/a |
| paired_prefix/m8/pre_divergence | acc_mix | 50.00 | 50.00 | 50.00 | 50.00 | 49.90 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m8/pre_divergence | confidence | 0.668 | 0.590 | 0.338 | 0.189 | 0.988 | n/a | 0.591 | 0.852 | 0.790 | 0.995 | n/a | 0.719 | n/a | n/a | n/a |
| paired_prefix/m8/pre_divergence | entropy | 1.143 | 1.338 | 2.270 | 2.642 | 0.085 | n/a | 1.339 | 0.601 | 0.878 | 0.045 | n/a | 0.584 | n/a | n/a | n/a |
| paired_prefix/m1/post_divergence | accuracy | 51.07 | 51.97 | 83.89 | 55.37 | 50.00 | 50.00 | 51.89 | 89.79 | 100.00 | 100.00 | 50.00 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m2/post_divergence | accuracy | 50.62 | 52.71 | 92.29 | 68.46 | 50.00 | 50.00 | 52.62 | 100.00 | 100.00 | 100.00 | 50.00 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m4/post_divergence | accuracy | 52.32 | 57.64 | 99.02 | 92.38 | 49.61 | 50.00 | 57.21 | 87.60 | 100.00 | 100.00 | 62.50 | 50.00 | n/a | n/a | n/a |
| paired_prefix/m8/post_divergence | accuracy | 59.51 | 76.68 | 100.00 | 71.68 | 65.82 | 100.00 | 73.75 | 77.58 | 100.00 | 100.00 | 50.00 | 100.00 | n/a | n/a | n/a |

Recovery accuracy after reversion, by burst length D:

| method | D = 1 (%) | D = 2 (%) | D = 4 (%) | D = 8 (%) | D = 16 (%) |
|---|---|---|---|---|---|
| sediment_twopath | 100.00 | 100.00 | 99.92 | 99.96 | 98.83 |
| sediment | 100.00 | 100.00 | 99.99 | 100.00 | 99.71 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | 100.00 | 100.00 | 99.99 | 99.66 | 85.61 |
| dual_fixed__c=0.03 | 99.97 | 100.00 | 99.84 | 90.40 | 52.98 |
| dual_twopath_rule__h=9 | 99.59 | 99.48 | 98.24 | 98.34 | 50.23 |
| table_refute__h=9 | 100.00 | 100.00 | 100.00 | 100.00 | 50.00 |
| dual_instant | 100.00 | 100.00 | 99.99 | 100.00 | 99.76 |
| dual_trainable_constant | 100.00 | 100.00 | 97.06 | 93.41 | 87.85 |
| gated_delta_single | 100.00 | 100.00 | 100.00 | 100.00 | 99.99 |
| delta_single | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| table_threshold__h=8 | 100.00 | 100.00 | 100.00 | 70.83 | 56.25 |
| bayes_known_smoothed | 100.00 | 100.00 | 100.00 | 100.00 | 50.00 |
| oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

## OOD environments and orthogonal-key diagnostic

### ood/long_bursts (environment `long_bursts`, split `confirm_ood_long_bursts`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | ood/long_bursts | +15.52 pp | [+13.97, +17.01] | 74.27 | 58.75 | 74.28 | 58.76 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | ood/long_bursts | +25.79 pp | [+24.14, +27.47] | 74.27 | 48.49 | 74.28 | 48.50 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | ood/long_bursts | +12.88 pp | [+10.97, +14.74] | 74.27 | 61.39 | 74.28 | 61.40 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | ood/long_bursts | +12.57 pp | [+10.65, +14.40] | 74.27 | 61.70 | 74.28 | 61.70 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | ood/long_bursts | +10.44 pp | [+8.88, +12.00] | 74.27 | 63.83 | 74.28 | 63.84 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | ood/long_bursts | +14.43 pp | [+12.78, +16.08] | 74.27 | 59.84 | 74.28 | 59.84 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | ood/long_bursts | +44.85 pp | [+43.17, +46.48] | 74.27 | 29.43 | 74.28 | 29.42 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | ood/long_bursts | +14.36 pp | [+12.73, +16.01] | 74.27 | 59.91 | 74.28 | 59.92 | 64/64 | broadcast | 0 |

### ood/high_drift (environment `high_drift`, split `confirm_ood_high_drift`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | ood/high_drift | +7.84 pp | [+7.07, +8.61] | 70.94 | 63.11 | 70.95 | 63.12 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | ood/high_drift | +25.42 pp | [+24.49, +26.33] | 70.94 | 45.53 | 70.95 | 45.54 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | ood/high_drift | +8.69 pp | [+7.90, +9.46] | 70.94 | 62.25 | 70.95 | 62.26 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | ood/high_drift | +8.72 pp | [+7.95, +9.46] | 70.94 | 62.22 | 70.95 | 62.24 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | ood/high_drift | +1.07 pp | [+0.29, +1.81] | 70.94 | 69.88 | 70.95 | 69.89 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | ood/high_drift | -11.00 pp | [-11.84, -10.20] | 70.94 | 81.94 | 70.95 | 81.95 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | ood/high_drift | +50.74 pp | [+49.67, +51.86] | 70.94 | 20.20 | 70.95 | 20.20 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | ood/high_drift | -11.13 pp | [-11.99, -10.33] | 70.94 | 82.07 | 70.95 | 82.09 | 64/64 | broadcast | 0 |

### ood/low_drift (environment `low_drift`, split `confirm_ood_low_drift`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | ood/low_drift | -4.41 pp | [-5.48, -3.41] | 86.25 | 90.65 | 86.23 | 90.65 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | ood/low_drift | +1.37 pp | [+0.27, +2.40] | 86.25 | 84.88 | 86.23 | 84.87 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | ood/low_drift | -1.82 pp | [-2.84, -0.92] | 86.25 | 88.06 | 86.23 | 88.05 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | ood/low_drift | -1.26 pp | [-2.47, -0.16] | 86.25 | 87.51 | 86.23 | 87.50 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | ood/low_drift | -3.60 pp | [-4.74, -2.51] | 86.25 | 89.85 | 86.23 | 89.83 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | ood/low_drift | -8.11 pp | [-9.20, -7.08] | 86.25 | 94.36 | 86.23 | 94.35 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | ood/low_drift | -1.94 pp | [-3.18, -0.75] | 86.25 | 88.19 | 86.23 | 88.18 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | ood/low_drift | -8.12 pp | [-9.20, -7.09] | 86.25 | 94.37 | 86.23 | 94.36 | 64/64 | broadcast | 0 |

### ood/sparse_visitation (environment `sparse_visitation`, split `confirm_ood_sparse_visitation`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | ood/sparse_visitation | -3.19 pp | [-3.81, -2.62] | 68.15 | 71.34 | 68.14 | 71.33 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | ood/sparse_visitation | +3.08 pp | [+2.24, +3.94] | 68.15 | 65.07 | 68.14 | 65.04 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | ood/sparse_visitation | +1.25 pp | [+0.80, +1.71] | 68.15 | 66.90 | 68.14 | 66.89 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | ood/sparse_visitation | +1.37 pp | [+0.93, +1.82] | 68.15 | 66.78 | 68.14 | 66.77 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | ood/sparse_visitation | +12.53 pp | [+11.62, +13.44] | 68.15 | 55.61 | 68.14 | 55.61 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | ood/sparse_visitation | -18.54 pp | [-19.41, -17.66] | 68.15 | 86.69 | 68.14 | 86.69 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | ood/sparse_visitation | +13.84 pp | [+12.91, +14.77] | 68.15 | 54.31 | 68.14 | 54.28 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | ood/sparse_visitation | -18.62 pp | [-19.50, -17.73] | 68.15 | 86.76 | 68.14 | 86.77 | 64/64 | broadcast | 0 |

### ood/capacity_pressure (environment `capacity_pressure`, split `confirm_ood_capacity_pressure`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | ood/capacity_pressure | -6.70 pp | [-7.14, -6.26] | 55.64 | 62.34 | 55.62 | 62.33 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | ood/capacity_pressure | -5.05 pp | [-5.96, -4.16] | 55.64 | 60.69 | 55.62 | 60.70 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | ood/capacity_pressure | +0.67 pp | [+0.35, +1.04] | 55.64 | 54.97 | 55.62 | 54.96 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | ood/capacity_pressure | +0.71 pp | [+0.40, +1.06] | 55.64 | 54.93 | 55.62 | 54.92 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | ood/capacity_pressure | +19.02 pp | [+18.40, +19.68] | 55.64 | 36.62 | 55.62 | 36.60 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | ood/capacity_pressure | -31.28 pp | [-32.11, -30.45] | 55.64 | 86.91 | 55.62 | 86.92 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | ood/capacity_pressure | +0.68 pp | [-0.37, +1.76] | 55.64 | 54.96 | 55.62 | 54.98 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | ood/capacity_pressure | -31.30 pp | [-32.14, -30.47] | 55.64 | 86.94 | 55.62 | 86.95 | 64/64 | broadcast | 0 |

### ood/skewed_visitation (environment `skewed_visitation`, split `confirm_ood_skewed_visitation`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | ood/skewed_visitation | +2.56 pp | [+1.88, +3.19] | 80.50 | 77.94 | 80.50 | 77.95 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | ood/skewed_visitation | +14.63 pp | [+13.76, +15.48] | 80.50 | 65.87 | 80.50 | 65.88 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | ood/skewed_visitation | +4.42 pp | [+3.79, +4.99] | 80.50 | 76.08 | 80.50 | 76.09 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | ood/skewed_visitation | +4.57 pp | [+3.91, +5.19] | 80.50 | 75.93 | 80.50 | 75.94 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | ood/skewed_visitation | +0.55 pp | [-0.02, +1.12] | 80.50 | 79.95 | 80.50 | 79.95 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | ood/skewed_visitation | -6.11 pp | [-6.70, -5.51] | 80.50 | 86.61 | 80.50 | 86.62 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | ood/skewed_visitation | +25.60 pp | [+24.45, +26.72] | 80.50 | 54.90 | 80.50 | 54.87 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | ood/skewed_visitation | -6.13 pp | [-6.73, -5.53] | 80.50 | 86.63 | 80.50 | 86.64 | 64/64 | broadcast | 0 |

### id_orthogonal (environment `id_orthogonal`, split `diagnostic_confirm`, horizon 16384)

| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sediment_twopath | dual_novelty__g_hi=0.2__g_lo=0.03 | id_orthogonal | +3.56 pp | [+2.66, +4.42] | 83.92 | 80.36 | 83.93 | 80.37 | 64/64 | broadcast | 0 |
| sediment_twopath | dual_fixed__c=0.03 | id_orthogonal | +18.26 pp | [+17.21, +19.33] | 83.92 | 65.66 | 83.93 | 65.67 | 64/64 | broadcast | 0 |
| sediment_twopath | sediment | id_orthogonal | +4.66 pp | [+3.75, +5.51] | 83.92 | 79.26 | 83.93 | 79.27 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_instant | id_orthogonal | +5.01 pp | [+4.00, +5.99] | 83.92 | 78.91 | 83.93 | 78.92 | 64/64 | seed_matched | 0 |
| sediment_twopath | dual_twopath_rule__h=9 | id_orthogonal | -3.23 pp | [-3.93, -2.53] | 83.92 | 87.15 | 83.93 | 87.16 | 64/64 | broadcast | 0 |
| sediment_twopath | table_refute__h=9 | id_orthogonal | -3.23 pp | [-3.93, -2.53] | 83.92 | 87.15 | 83.93 | 87.16 | 64/64 | broadcast | 0 |
| sediment_twopath | table_threshold__h=8 | id_orthogonal | +28.66 pp | [+27.29, +30.01] | 83.92 | 55.26 | 83.93 | 55.28 | 64/64 | broadcast | 0 |
| sediment_twopath | bayes_known_smoothed | id_orthogonal | -3.35 pp | [-4.06, -2.62] | 83.92 | 87.27 | 83.93 | 87.27 | 64/64 | broadcast | 0 |

## Leak and sanity checks

| check | method | seed | value | detail | warning |
|---|---|---|---|---|---|
| temp_start_vs_permanent_gate_gap | sediment | 11 | -0.0001 | z = -0.14 | False |
| temp_start_vs_permanent_gate_gap | sediment | 23 | -0.0000 | z = -0.07 | False |
| temp_start_vs_permanent_gate_gap | sediment | 37 | 0.0001 | z = 0.16 | False |
| temp_start_vs_permanent_gate_gap | sediment | 41 | -0.0000 | z = -0.02 | False |
| temp_start_vs_permanent_gate_gap | sediment | 53 | -0.0000 | z = -0.06 | False |
| temp_start_vs_permanent_gate_gap | dual_instant | 11 | -0.0001 | z = -0.15 | False |
| temp_start_vs_permanent_gate_gap | dual_instant | 23 | -0.0001 | z = -0.09 | False |
| temp_start_vs_permanent_gate_gap | dual_instant | 37 | 0.0000 | z = 0.05 | False |
| temp_start_vs_permanent_gate_gap | dual_instant | 41 | -0.0000 | z = -0.07 | False |
| temp_start_vs_permanent_gate_gap | dual_instant | 53 | -0.0001 | z = -0.10 | False |
| temp_start_vs_permanent_gate_gap | sediment_no_slow_features | 11 | 0.0004 | z = 0.93 | False |
| temp_start_vs_permanent_gate_gap | sediment_no_slow_features | 23 | 0.0004 | z = 0.92 | False |
| temp_start_vs_permanent_gate_gap | sediment_no_slow_features | 37 | 0.0004 | z = 1.08 | False |
| temp_start_vs_permanent_gate_gap | sediment_no_slow_features | 41 | 0.0005 | z = 1.03 | False |
| temp_start_vs_permanent_gate_gap | sediment_no_slow_features | 53 | 0.0004 | z = 0.99 | False |
| temp_start_vs_permanent_gate_gap | sediment_reset_trace | 11 | -0.0001 | z = -0.15 | False |
| temp_start_vs_permanent_gate_gap | sediment_reset_trace | 23 | -0.0001 | z = -0.09 | False |
| temp_start_vs_permanent_gate_gap | sediment_reset_trace | 37 | 0.0000 | z = 0.04 | False |
| temp_start_vs_permanent_gate_gap | sediment_reset_trace | 41 | -0.0000 | z = -0.07 | False |
| temp_start_vs_permanent_gate_gap | sediment_reset_trace | 53 | -0.0001 | z = -0.10 | False |
| temp_start_vs_permanent_gate_gap | dual_trainable_constant | 11 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | dual_trainable_constant | 23 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | dual_trainable_constant | 37 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | dual_trainable_constant | 41 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | dual_trainable_constant | 53 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath | 11 | -0.0001 | z = -0.17 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath | 23 | -0.0003 | z = -0.34 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath | 37 | -0.0004 | z = -0.48 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath | 41 | -0.0000 | z = -0.05 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath | 53 | -0.0002 | z = -0.24 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nomix | 11 | 0.0000 | z = 0.02 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nomix | 23 | 0.0001 | z = 0.10 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nomix | 37 | 0.0002 | z = 0.25 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nomix | 41 | -0.0001 | z = -0.10 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nomix | 53 | -0.0001 | z = -0.12 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nofeat | 11 | -0.0006 | z = -0.82 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nofeat | 23 | -0.0007 | z = -0.75 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nofeat | 37 | -0.0008 | z = -0.79 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nofeat | 41 | -0.0007 | z = -0.71 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_nofeat | 53 | -0.0007 | z = -0.74 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_noevid | 11 | -0.0002 | z = -0.29 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_noevid | 23 | -0.0003 | z = -0.35 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_noevid | 37 | -0.0003 | z = -0.29 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_noevid | 41 | -0.0001 | z = -0.07 | False |
| temp_start_vs_permanent_gate_gap | sediment_twopath_noevid | 53 | -0.0001 | z = -0.17 | False |
| temp_start_vs_permanent_gate_gap | sediment_shuffle_evidence | 11 | -0.0001 | z = -0.18 | False |
| temp_start_vs_permanent_gate_gap | sediment_shuffle_evidence | 23 | -0.0001 | z = -0.16 | False |
| temp_start_vs_permanent_gate_gap | sediment_shuffle_evidence | 37 | -0.0001 | z = -0.16 | False |
| temp_start_vs_permanent_gate_gap | sediment_shuffle_evidence | 41 | 0.0001 | z = 0.13 | False |
| temp_start_vs_permanent_gate_gap | sediment_shuffle_evidence | 53 | -0.0000 | z = -0.05 | False |
| temp_start_vs_permanent_gate_gap | sediment_mean_write_matched | 11 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | sediment_mean_write_matched | 23 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | sediment_mean_write_matched | 37 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | sediment_mean_write_matched | 41 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | sediment_mean_write_matched | 53 | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | dual_fixed__c=0.03 | None | 0.0000 | z = 0.00 | False |
| temp_start_vs_permanent_gate_gap | dual_novelty__g_hi=0.2__g_lo=0.03 | None | 0.0001 | z = 1.68 | False |
| temp_start_vs_permanent_gate_gap | dual_twopath_rule__h=9 | None | -0.0035 | z = -0.89 | False |
| neural_vs_bayes_ceiling_check | delta_single | all | -0.2238 | CI [-0.2316, -0.2157] | False |
| neural_vs_bayes_ceiling_check | delta_wide | all | -0.2234 | CI [-0.2312, -0.2153] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=1__h=1.5 | all | -0.2279 | CI [-0.2351, -0.2205] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=1__h=2.5 | all | -0.2387 | CI [-0.2459, -0.2312] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=1__h=4.5 | all | -0.2638 | CI [-0.2715, -0.2561] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=1__h=8.5 | all | -0.3495 | CI [-0.3607, -0.3380] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=4__h=1.5 | all | -0.2421 | CI [-0.2498, -0.2346] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=4__h=2.5 | all | -0.2645 | CI [-0.2720, -0.2568] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=4__h=4.5 | all | -0.3097 | CI [-0.3184, -0.3009] | False |
| neural_vs_bayes_ceiling_check | dual_evidence__a=4__h=8.5 | all | -0.4439 | CI [-0.4577, -0.4305] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=0.03 | all | -0.2102 | CI [-0.2179, -0.2021] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=0.05 | all | -0.1568 | CI [-0.1638, -0.1501] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=0.07 | all | -0.1460 | CI [-0.1529, -0.1391] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=0.1 | all | -0.1553 | CI [-0.1619, -0.1485] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=0.25 | all | -0.2047 | CI [-0.2116, -0.1977] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=0.5 | all | -0.2181 | CI [-0.2256, -0.2105] | False |
| neural_vs_bayes_ceiling_check | dual_fixed__c=1 | all | -0.2238 | CI [-0.2316, -0.2157] | False |
| neural_vs_bayes_ceiling_check | dual_instant | all | -0.1255 | CI [-0.1319, -0.1193] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.15__g_lo=0.01 | all | -0.1421 | CI [-0.1477, -0.1365] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.15__g_lo=0.02 | all | -0.1190 | CI [-0.1242, -0.1138] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.15__g_lo=0.03 | all | -0.1082 | CI [-0.1133, -0.1030] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.15__g_lo=0.05 | all | -0.1090 | CI [-0.1149, -0.1032] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.15__g_lo=0.08 | all | -0.1293 | CI [-0.1357, -0.1228] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.1__g_lo=0.01 | all | -0.1858 | CI [-0.1917, -0.1797] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.1__g_lo=0.02 | all | -0.1535 | CI [-0.1595, -0.1474] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.1__g_lo=0.03 | all | -0.1349 | CI [-0.1407, -0.1290] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.1__g_lo=0.05 | all | -0.1264 | CI [-0.1327, -0.1201] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.1__g_lo=0.08 | all | -0.1409 | CI [-0.1473, -0.1344] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.25__g_lo=0.01 | all | -0.1254 | CI [-0.1325, -0.1186] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.25__g_lo=0.02 | all | -0.1132 | CI [-0.1193, -0.1072] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.25__g_lo=0.03 | all | -0.1093 | CI [-0.1153, -0.1036] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.25__g_lo=0.05 | all | -0.1152 | CI [-0.1215, -0.1090] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.25__g_lo=0.08 | all | -0.1325 | CI [-0.1391, -0.1258] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.2__g_lo=0.01 | all | -0.1249 | CI [-0.1314, -0.1187] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.2__g_lo=0.02 | all | -0.1074 | CI [-0.1132, -0.1017] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.2__g_lo=0.03 | all | -0.1005 | CI [-0.1060, -0.0950] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.2__g_lo=0.05 | all | -0.1066 | CI [-0.1124, -0.1009] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.2__g_lo=0.08 | all | -0.1268 | CI [-0.1330, -0.1205] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.35__g_lo=0.01 | all | -0.1679 | CI [-0.1747, -0.1611] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.35__g_lo=0.02 | all | -0.1617 | CI [-0.1682, -0.1551] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.35__g_lo=0.03 | all | -0.1606 | CI [-0.1675, -0.1536] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.35__g_lo=0.05 | all | -0.1626 | CI [-0.1695, -0.1556] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.35__g_lo=0.08 | all | -0.1668 | CI [-0.1735, -0.1599] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.5__g_lo=0.01 | all | -0.2237 | CI [-0.2316, -0.2155] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.5__g_lo=0.02 | all | -0.2205 | CI [-0.2284, -0.2125] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.5__g_lo=0.03 | all | -0.2194 | CI [-0.2272, -0.2115] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.5__g_lo=0.05 | all | -0.2191 | CI [-0.2271, -0.2111] | False |
| neural_vs_bayes_ceiling_check | dual_novelty__g_hi=0.5__g_lo=0.08 | all | -0.2191 | CI [-0.2272, -0.2110] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=-2__c0=0.1 | all | -0.1671 | CI [-0.1746, -0.1600] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=-2__c0=0.25 | all | -0.1695 | CI [-0.1760, -0.1627] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=-2__c0=0.5 | all | -0.2145 | CI [-0.2216, -0.2073] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=-8__c0=0.1 | all | -0.5576 | CI [-0.5697, -0.5452] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=-8__c0=0.25 | all | -0.4468 | CI [-0.4581, -0.4348] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=-8__c0=0.5 | all | -0.2697 | CI [-0.2783, -0.2610] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=2__c0=0.1 | all | -0.1966 | CI [-0.2035, -0.1895] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=2__c0=0.25 | all | -0.2125 | CI [-0.2200, -0.2050] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=2__c0=0.5 | all | -0.2226 | CI [-0.2305, -0.2145] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=8__c0=0.1 | all | -0.2235 | CI [-0.2314, -0.2154] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=8__c0=0.25 | all | -0.2235 | CI [-0.2314, -0.2154] | False |
| neural_vs_bayes_ceiling_check | dual_surprise__b=8__c0=0.5 | all | -0.2236 | CI [-0.2314, -0.2155] | False |
| neural_vs_bayes_ceiling_check | dual_threshold__h=1 | all | -0.2238 | CI [-0.2316, -0.2157] | False |
| neural_vs_bayes_ceiling_check | dual_threshold__h=2 | all | -0.2578 | CI [-0.2654, -0.2499] | False |
| neural_vs_bayes_ceiling_check | dual_threshold__h=4 | all | -0.3108 | CI [-0.3192, -0.3025] | False |
| neural_vs_bayes_ceiling_check | dual_threshold__h=8 | all | -0.4224 | CI [-0.4348, -0.4101] | False |
| neural_vs_bayes_ceiling_check | dual_trainable_constant | all | -0.2033 | CI [-0.2105, -0.1964] | False |
| neural_vs_bayes_ceiling_check | dual_twopath_rule__h=10 | all | -0.0964 | CI [-0.1032, -0.0897] | False |
| neural_vs_bayes_ceiling_check | dual_twopath_rule__h=7 | all | -0.1074 | CI [-0.1129, -0.1019] | False |
| neural_vs_bayes_ceiling_check | dual_twopath_rule__h=8 | all | -0.0928 | CI [-0.0986, -0.0870] | False |
| neural_vs_bayes_ceiling_check | dual_twopath_rule__h=9 | all | -0.0905 | CI [-0.0973, -0.0838] | False |
| neural_vs_bayes_ceiling_check | gated_delta_single | all | -0.2220 | CI [-0.2300, -0.2140] | False |
| neural_vs_bayes_ceiling_check | sediment | all | -0.1242 | CI [-0.1303, -0.1183] | False |
| neural_vs_bayes_ceiling_check | sediment_mean_write_matched | all | -0.2043 | CI [-0.2119, -0.1969] | False |
| neural_vs_bayes_ceiling_check | sediment_no_slow_features | all | -0.1452 | CI [-0.1530, -0.1376] | False |
| neural_vs_bayes_ceiling_check | sediment_reset_trace | all | -0.1256 | CI [-0.1319, -0.1195] | False |
| neural_vs_bayes_ceiling_check | sediment_shuffle_evidence | all | -0.1275 | CI [-0.1341, -0.1210] | False |
| neural_vs_bayes_ceiling_check | sediment_twopath | all | -0.0730 | CI [-0.0789, -0.0674] | False |
| neural_vs_bayes_ceiling_check | sediment_twopath_noevid | all | -0.0748 | CI [-0.0806, -0.0692] | False |
| neural_vs_bayes_ceiling_check | sediment_twopath_nofeat | all | -0.0705 | CI [-0.0767, -0.0645] | False |
| neural_vs_bayes_ceiling_check | sediment_twopath_nomix | all | -0.1305 | CI [-0.1368, -0.1247] | False |

The gate-gap check uses ID test streams. The ceiling check uses ID natural streams only, at the maximum horizon.
Stream hashes: 3262144 per-episode records agree across methods; 2665152 also match manifest.json.

## Amendment 1.1.0 statements

Sources: `amendments/1.1.0.md` (the registered amendment; SHA-256 `a6baf963b8f317e3aee92fb137c5fa3daf76056f9e8a7fc64f1e256395be2944` frozen in protocol.json) and `amendments/1.1.0-variants.md` (every development variant and both reviewer ledgers).

- Pilot seeds 11 and 23 are the first two confirmatory seeds. These seeds use the same training streams in the pilot and in the confirmatory run.
- Reviewer development runs also trained on the training namespaces of seeds 37 and 41. Only seed 53 is new to the confirmatory run.
- The pilot validation episodes are the first episodes of the confirmatory validation set. They use the same split namespace and the same master seed.
- The 1.0.0 pilot ran on commit `58ea904`. At that time, two non-code files had changes: `README.md` and `scripts/della_run.slurm`.
- Learned checkpoints are selected by minimum stable NLL on the 512-event validation streams. Deterministic baselines are selected by stable accuracy (then NLL, then config id).
- No larger key dimension was registered. The research.md 11.1 condition for a larger key dimension (all associative methods fail with nonorthogonal keys but work with orthogonal keys) is not met.
- An exact Bayesian filter for the noise-free ID environment fits in about 352 bytes per stream (amendments/1.1.0-variants.md, compact filter result). This limits any claim about memory efficiency.
- Development gate (amendment section 7; values recomputed by `freeze` from the records of pilot `pilot_20261204T082635Z_58ea904_b8d5068c` and frozen in protocol.json): `sediment_twopath` minus `dual_novelty__g_hi=0.2__g_lo=0.03` +2.32 pp, 95% CI [1.68, 2.95] (seed 11 2.23 pp; seed 23 2.41 pp); `sediment_twopath` minus `sediment_twopath_nomix` +5.72 pp, 95% CI [5.04, 6.42]. Result: the gate passes; designation `sediment_twopath`.
- On the 512-event validation streams, 85.52% of stable queries are on keys that never changed permanently. The Selection section shows each 512-event selection result next to its 16384-event result.
- Orthogonal-key result (`id_orthogonal`, horizon 16384, final-quarter stable accuracy):
  - `sediment_twopath`: 83.92%
  - `sediment`: 79.26%
  - `dual_novelty__g_hi=0.2__g_lo=0.03`: 80.36%
  - `dual_fixed__c=0.03`: 65.66%
  - `dual_twopath_rule__h=9`: 87.15%
  - `table_refute__h=9`: 87.15%
  - `dual_instant`: 78.91%
  - `dual_trainable_constant`: 65.22%
  - `gated_delta_single`: 64.98%
  - `delta_single`: 64.98%
  - `table_threshold__h=8`: 55.26%
  - `bayes_known_smoothed`: 87.27%
  - `bayes_known_exact`: 87.27%
  - `oracle`: 100.00%
  - `chance`: 6.25%

Validation stable NLL of the learned methods at the last two checkpoint evaluations:

| method | seed | evaluations | last step | last NLL | previous NLL | best step | still falls at the last checkpoint |
|---|---|---|---|---|---|---|---|
| sediment | 11 | 16 | 4096 | 0.4371 | 0.4353 | 3840 | no |
| sediment | 23 | 16 | 4096 | 0.4368 | 0.4397 | 3584 | yes |
| sediment | 37 | 16 | 4096 | 0.4351 | 0.4380 | 4096 | yes |
| sediment | 41 | 16 | 4096 | 0.4380 | 0.4369 | 3840 | no |
| sediment | 53 | 16 | 4096 | 0.4372 | 0.4383 | 4096 | yes |
| dual_instant | 11 | 16 | 4096 | 0.4368 | 0.4350 | 3840 | no |
| dual_instant | 23 | 16 | 4096 | 0.4369 | 0.4397 | 3584 | yes |
| dual_instant | 37 | 16 | 4096 | 0.4346 | 0.4377 | 4096 | yes |
| dual_instant | 41 | 16 | 4096 | 0.4380 | 0.4366 | 3840 | no |
| dual_instant | 53 | 16 | 4096 | 0.4361 | 0.4373 | 4096 | yes |
| sediment_no_slow_features | 11 | 16 | 4096 | 0.4866 | 0.4864 | 3840 | no |
| sediment_no_slow_features | 23 | 16 | 4096 | 0.4882 | 0.4911 | 4096 | yes |
| sediment_no_slow_features | 37 | 16 | 4096 | 0.4824 | 0.4841 | 4096 | yes |
| sediment_no_slow_features | 41 | 16 | 4096 | 0.4871 | 0.4880 | 4096 | yes |
| sediment_no_slow_features | 53 | 16 | 4096 | 0.4809 | 0.4846 | 4096 | yes |
| sediment_reset_trace | 11 | 16 | 4096 | 0.4367 | 0.4349 | 3840 | no |
| sediment_reset_trace | 23 | 16 | 4096 | 0.4365 | 0.4390 | 3584 | yes |
| sediment_reset_trace | 37 | 16 | 4096 | 0.4346 | 0.4376 | 4096 | yes |
| sediment_reset_trace | 41 | 16 | 4096 | 0.4381 | 0.4367 | 3840 | no |
| sediment_reset_trace | 53 | 16 | 4096 | 0.4362 | 0.4374 | 4096 | yes |
| dual_trainable_constant | 11 | 16 | 4096 | 0.8726 | 0.8721 | 2560 | no |
| dual_trainable_constant | 23 | 16 | 4096 | 0.8714 | 0.8707 | 3584 | no |
| dual_trainable_constant | 37 | 16 | 4096 | 0.8721 | 0.8721 | 512 | no |
| dual_trainable_constant | 41 | 16 | 4096 | 0.8689 | 0.8717 | 4096 | yes |
| dual_trainable_constant | 53 | 16 | 4096 | 0.8705 | 0.8706 | 4096 | yes |
| sediment_twopath | 11 | 16 | 4096 | 0.4033 | 0.3986 | 3328 | no |
| sediment_twopath | 23 | 16 | 4096 | 0.3946 | 0.3986 | 4096 | yes |
| sediment_twopath | 37 | 16 | 4096 | 0.3929 | 0.3986 | 4096 | yes |
| sediment_twopath | 41 | 16 | 4096 | 0.3931 | 0.3901 | 3840 | no |
| sediment_twopath | 53 | 16 | 4096 | 0.3894 | 0.3943 | 4096 | yes |
| sediment_twopath_nomix | 11 | 16 | 4096 | 0.4402 | 0.4412 | 4096 | yes |
| sediment_twopath_nomix | 23 | 16 | 4096 | 0.4381 | 0.4402 | 3584 | yes |
| sediment_twopath_nomix | 37 | 16 | 4096 | 0.4354 | 0.4400 | 4096 | yes |
| sediment_twopath_nomix | 41 | 16 | 4096 | 0.4416 | 0.4382 | 3840 | no |
| sediment_twopath_nomix | 53 | 16 | 4096 | 0.4385 | 0.4411 | 4096 | yes |
| sediment_twopath_nofeat | 11 | 16 | 4096 | 0.4079 | 0.4044 | 3840 | no |
| sediment_twopath_nofeat | 23 | 16 | 4096 | 0.3909 | 0.3933 | 4096 | yes |
| sediment_twopath_nofeat | 37 | 16 | 4096 | 0.3926 | 0.3967 | 4096 | yes |
| sediment_twopath_nofeat | 41 | 16 | 4096 | 0.3915 | 0.3907 | 3840 | no |
| sediment_twopath_nofeat | 53 | 16 | 4096 | 0.3865 | 0.3900 | 4096 | yes |
| sediment_twopath_noevid | 11 | 16 | 4096 | 0.4028 | 0.3997 | 3328 | no |
| sediment_twopath_noevid | 23 | 16 | 4096 | 0.3941 | 0.3970 | 4096 | yes |
| sediment_twopath_noevid | 37 | 16 | 4096 | 0.3921 | 0.3977 | 4096 | yes |
| sediment_twopath_noevid | 41 | 16 | 4096 | 0.3928 | 0.3899 | 3840 | no |
| sediment_twopath_noevid | 53 | 16 | 4096 | 0.3895 | 0.3945 | 4096 | yes |
| gated_delta_single | 11 | 16 | 4096 | 0.7322 | 0.7541 | 4096 | yes |
| gated_delta_single | 23 | 16 | 4096 | 0.7338 | 0.7742 | 4096 | yes |
| gated_delta_single | 37 | 16 | 4096 | 0.7356 | 0.7469 | 3328 | yes |
| gated_delta_single | 41 | 16 | 4096 | 0.7247 | 0.7203 | 3840 | no |
| gated_delta_single | 53 | 16 | 4096 | 0.7312 | 0.7243 | 3840 | no |

Validation NLL still falls at the last checkpoint for 31 of 50 learned (method, seed) units with at least two evaluations.

## Failure cases and unexecuted conditions

- `table_refute__h=9` beats sediment_twopath on the primary endpoint (CI below 0).
- `bayes_known_exact` beats sediment_twopath on the primary endpoint (CI below 0).
- `bayes_known_smoothed` beats sediment_twopath on the primary endpoint (CI below 0).
- `sediment_twopath_nofeat` has a higher primary point estimate than sediment_twopath (CI includes 0).
- sediment_twopath adaptation delay is censored in 57.3% of permanent cases.
- sediment adaptation delay is censored in 18.4% of permanent cases.

## Limitations

- Synthetic supervision and explicit current/stable query types.
- Fixed key/value representations.
- Known stationary training hazards.
- Approximate associative interference.
- Bounded evidence trace.
- Truncated BPTT.
- No empirical validation on natural-language foundation models or full-weight continual learning.
- Results come from one controlled synthetic environment family; they do not show general superiority over online memory algorithms (research.md 9).

## Figures

- [fig1_horizon_curves](figures/fig1_horizon_curves.png)
- [fig2_primary_terminal_quarter](figures/fig2_primary_terminal_quarter.png)
- [fig3_stability_plasticity](figures/fig3_stability_plasticity.png)
- [fig4_idle_gap_retention](figures/fig4_idle_gap_retention.png)
- [fig5_gate_mechanism_paired_prefix](figures/fig5_gate_mechanism_paired_prefix.png)
- [fig6_ablations_matched_write](figures/fig6_ablations_matched_write.png)
- [fig7_accuracy_vs_cost](figures/fig7_accuracy_vs_cost.png)
- [fig8_ood_and_stress](figures/fig8_ood_and_stress.png)
