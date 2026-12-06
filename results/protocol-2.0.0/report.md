# Protocol 2.0.0 report: confirm2

## Status

Run id: `confirm2_a11145b2c8af`.
Confirmatory: yes.
Freeze: git dirty False, --allow-dirty False.
Protocol problems: none.
selection_sha256: `9c8c3f37e5b12c071e68ed8908224fd7f776460649a0efca49e8e411cb937b14`.
Missing evaluation units: 0.
Training units failed numerically: 0.
Incomplete roles: none.
Runs with --override-cap: none.
Endpoint: final-quarter episode-macro stable-query accuracy at the protocol horizon, random keys.
Rule configurations searched: 860 per load environment.

## H1 (intersection-union)

Decision: **not_supported**.

| part | environment | R*(L) | M minus R*(L) (pp, 95% CI) | criterion | result | label |
|---|---|---|---|---|---|---|
| a | load_k64_d64 | `dual_novelty__g_hi=0.15__g_lo=0.03` | +1.38 [+0.91, +1.84] | estimate >= 2 pp and CI lower > 0 | fail | above zero, practically equivalent (CI inside [-2, 2] pp) |
| b | id | `dual_soft_challenger__b=0.01__c=1__h=9.5` | +1.58 [+1.27, +1.89] | CI lower > -1 pp | pass | above zero, practically equivalent (CI inside [-2, 2] pp) |

## Per-load table (random keys, test streams)

| environment | role | K | d_k | K/d_k | M (%) | R* (%) | R*(L) | Delta (pp) | label | M minus load-blind (pp) | validation headroom (pp, descriptive) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| id | natural (H1 b) | 32 | 64 | 0.5 | 84.11 | 82.53 | `dual_soft_challenger__b=0.01__c=1__h=9.5` | +1.58 [+1.27, +1.89] | above zero, practically equivalent (CI inside [-2, 2] pp) | +1.34 [+1.08, +1.61] | 3.83 |
| load_k16_d64 | load sweep | 16 | 64 | 0.25 | 85.81 | 85.16 | `dual_challenger_rule__h=9` | +0.65 [+0.40, +0.90] | above zero, practically equivalent (CI inside [-2, 2] pp) | +0.92 [+0.66, +1.19] | 1.97 |
| load_k32_d64 | load sweep | 32 | 64 | 0.5 | 84.32 | 83.07 | `dual_soft_challenger__b=0.1__c=1__h=10.5` | +1.25 [+0.90, +1.61] | above zero, practically equivalent (CI inside [-2, 2] pp) | +1.25 [+0.90, +1.61] | 3.65 |
| load_k64_d64 | H1 a | 64 | 64 | 1 | 74.52 | 73.14 | `dual_novelty__g_hi=0.15__g_lo=0.03` | +1.38 [+0.91, +1.84] | above zero, practically equivalent (CI inside [-2, 2] pp) | +6.83 [+6.38, +7.31] | 10.82 |
| load_k128_d64 | scope limit | 128 | 64 | 2 | 49.31 | 63.91 | `dual_novelty__g_hi=0.1__g_lo=0.005` | -14.61 [-15.50, -13.75] | below zero (CI below -2 pp at its lower bound) | +9.45 [+8.63, +10.20] | -1.01 |
| load_k32_d128 | load sweep | 32 | 128 | 0.25 | 85.54 | 84.84 | `dual_challenger_rule__cold=0.45__h=9` | +0.70 [+0.45, +0.96] | above zero, practically equivalent (CI inside [-2, 2] pp) | +1.19 [+0.92, +1.46] | 2.11 |
| load_k64_d128 | load sweep | 64 | 128 | 0.5 | 84.44 | 83.48 | `dual_soft_challenger__b=0.1__c=1__h=10` | +0.96 [+0.67, +1.24] | above zero, practically equivalent (CI inside [-2, 2] pp) | +0.93 [+0.64, +1.22] | 3.15 |
| load_k128_d128 | replication | 128 | 128 | 1 | 74.82 | 73.03 | `dual_novelty__g_hi=0.1__g_lo=0.03` | +1.79 [+1.17, +2.38] | above zero, estimate < 2 pp (practically inconclusive) | +6.10 [+5.52, +6.69] | 10.59 |
| load_k256_d128 | scope limit | 256 | 128 | 2 | 50.42 | 64.21 | `dual_novelty__g_hi=0.05__g_lo=0.01` | -13.79 [-14.82, -12.73] | below zero (CI below -2 pp at its lower bound) | +9.28 [+8.35, +10.12] | -1.54 |

Validation headroom is oracle_prev_or_current minus R*(L) on the rule-validation streams; it is descriptive and changes no decision or label.
Any headline statement of this result must also report the K/d_k = 2 loss: load_k128_d64 -14.61 [-15.50, -13.75]; load_k256_d128 -13.79 [-14.82, -12.73].

## M minus the best family best on test (post hoc)

Post hoc and descriptive: the comparator is the family best of L (chosen on validation within its family) with the highest mean on the test streams, so it is chosen on test data; no label, no decision.

| environment | best family on test | config | its test mean (%) | R*(L) family | M minus it (pp, 95% CI) |
|---|---|---|---|---|---|
| id | dual_soft_challenger | `dual_soft_challenger__b=0.01__c=1__h=9.5` | 82.53 | dual_soft_challenger | +1.58 [+1.27, +1.89] |
| load_k16_d64 | dual_challenger_rule | `dual_challenger_rule__h=9` | 85.16 | dual_challenger_rule | +0.65 [+0.40, +0.90] |
| load_k32_d64 | dual_soft_challenger | `dual_soft_challenger__b=0.1__c=1__h=10.5` | 83.07 | dual_soft_challenger | +1.25 [+0.90, +1.61] |
| load_k64_d64 | dual_novelty | `dual_novelty__g_hi=0.15__g_lo=0.03` | 73.14 | dual_novelty | +1.38 [+0.91, +1.84] |
| load_k128_d64 | dual_novelty | `dual_novelty__g_hi=0.1__g_lo=0.005` | 63.91 | dual_novelty | -14.61 [-15.50, -13.75] |
| load_k32_d128 | dual_challenger_rule | `dual_challenger_rule__cold=0.45__h=9` | 84.84 | dual_challenger_rule | +0.70 [+0.45, +0.96] |
| load_k64_d128 | dual_soft_challenger | `dual_soft_challenger__b=0.1__c=1__h=10` | 83.48 | dual_soft_challenger | +0.96 [+0.67, +1.24] |
| load_k128_d128 | dual_novelty | `dual_novelty__g_hi=0.1__g_lo=0.03` | 73.03 | dual_novelty | +1.79 [+1.17, +2.38] |
| load_k256_d128 | dual_novelty | `dual_novelty__g_hi=0.05__g_lo=0.01` | 64.21 | dual_novelty | -13.79 [-14.82, -12.73] |

## Secondary contrasts

Replication (load_k128_d128): +1.79 [+1.17, +2.38], fails the criteria of (a).
Natural superiority: +1.58 [+1.27, +1.89], CI above zero: True.
Load-blind rule: `dual_soft_challenger__b=0.1__c=1__h=10.5`.

| scope-limit cell | Delta (pp) | prediction Delta < 0 holds |
|---|---|---|
| load_k128_d64 | -14.61 [-15.50, -13.75] | True |
| load_k256_d128 | -13.79 [-14.82, -12.73] | True |

| orthogonal cell | Delta on orthogonal keys (pp) | interaction: orthogonal minus random (pp) | label |
|---|---|---|---|
| id | +0.54 [+0.42, +0.65] | -1.04 [-1.35, -0.75] | below zero, practically equivalent (CI inside [-2, 2] pp) |
| load_k64_d64 | +8.28 [+7.87, +8.67] | +6.90 [+6.37, +7.41] | above zero, estimate >= 2 pp |
| load_k128_d128 | +12.22 [+11.62, +12.80] | +10.43 [+9.68, +11.17] | above zero, estimate >= 2 pp |

## Controls (M minus control, pp)

| control | id (random) | load_k64_d64 (random) | load_k128_d128 (random) | id (orthogonal) |
|---|---|---|---|---|
| sediment_twopath | +0.79 [+0.60, +0.99] | +0.26 [-0.14, +0.68] | +0.36 [-0.08, +0.80] | +0.24 [+0.09, +0.40] |
| sediment_denoised | +0.07 [-0.07, +0.23] | +0.49 [+0.28, +0.70] | +0.38 [+0.12, +0.63] | +0.19 [+0.09, +0.30] |
| sediment_denoised_nofeat | +0.69 [+0.50, +0.89] | +0.08 [-0.23, +0.39] | +0.05 [-0.32, +0.43] | +0.75 [+0.50, +1.01] |
| sediment_denoised_nocleanup | +0.61 [+0.41, +0.82] | -0.08 [-0.46, +0.29] | +0.07 [-0.36, +0.50] | +0.40 [+0.19, +0.64] |
| sediment_twopath_nomix | +6.53 [+6.17, +6.89] | +1.93 [+1.45, +2.40] | +2.35 [+1.75, +2.95] | +5.59 [+5.25, +5.92] |
| sediment_twopath_fixmix | +2.50 [+2.17, +2.85] | +2.39 [+1.94, +2.83] | +2.56 [+2.05, +3.07] | +1.90 [+0.98, +2.95] |
| generic_twobank | +7.55 [+7.13, +7.99] | +2.79 [+2.24, +3.31] | +3.89 [+3.19, +4.58] | +6.53 [+6.15, +6.90] |
| dual_trainable_constant | +13.46 [+12.88, +14.05] | +4.86 [+4.29, +5.39] | +6.04 [+5.38, +6.70] | +16.46 [+15.89, +17.04] |
| loadmix | +0.36 [+0.17, +0.55] | -1.64 [-2.00, -1.30] | -1.40 [-1.85, -0.99] | +0.16 [+0.04, +0.29] |
| tbptt | +4.38 [+4.03, +4.75] | +4.78 [+4.28, +5.28] | +5.80 [+5.14, +6.46] | +3.82 [+3.25, +4.29] |

Mechanism pairs (a minus b, pp):

| a | b | environment | keys | estimate [95% CI] |
|---|---|---|---|---|
| sediment_twopath | sediment_twopath_nomix | id | random | +5.74 [+5.43, +6.05] |
| sediment_twopath | sediment_twopath_nomix | load_k64_d64 | random | +1.67 [+1.34, +2.00] |
| sediment_twopath | sediment_twopath_nomix | id | orthogonal | +5.35 [+4.98, +5.70] |
| sediment_twopath | sediment_twopath_fixmix | id | random | +1.71 [+1.39, +2.04] |
| sediment_twopath | sediment_twopath_fixmix | load_k64_d64 | random | +2.13 [+1.62, +2.64] |
| sediment_twopath | sediment_twopath_fixmix | id | orthogonal | +1.66 [+0.70, +2.72] |
| sediment_denoised | sediment_denoised_nofeat | id | random | +0.62 [+0.44, +0.80] |
| sediment_denoised | sediment_denoised_nofeat | load_k64_d64 | random | -0.41 [-0.75, -0.07] |
| sediment_denoised | sediment_denoised_nofeat | id | orthogonal | +0.56 [+0.27, +0.87] |
| sediment_denoised | sediment_denoised_nocleanup | id | random | +0.53 [+0.36, +0.72] |
| sediment_denoised | sediment_denoised_nocleanup | load_k64_d64 | random | -0.57 [-0.97, -0.20] |
| sediment_denoised | sediment_denoised_nocleanup | id | orthogonal | +0.21 [+0.03, +0.41] |
| sediment_denoised | M | id | random | -0.07 [-0.23, +0.07] |
| sediment_denoised | M | load_k64_d64 | random | -0.49 [-0.70, -0.28] |
| sediment_denoised | M | id | orthogonal | -0.19 [-0.30, -0.09] |
| loadmix | M | id | random | -0.36 [-0.55, -0.17] |
| loadmix | M | load_k64_d64 | random | +1.64 [+1.30, +2.00] |
| loadmix | M | id | orthogonal | -0.16 [-0.29, -0.04] |
| sediment_twopath | tbptt | id | random | +3.59 [+3.24, +3.95] |
| sediment_twopath | tbptt | load_k64_d64 | random | +4.52 [+4.14, +4.91] |
| sediment_twopath | tbptt | id | orthogonal | +3.58 [+3.03, +4.07] |
| M | sediment_twopath | id | random | +0.79 [+0.60, +0.99] |
| M | sediment_twopath | load_k64_d64 | random | +0.26 [-0.14, +0.68] |
| M | sediment_twopath | id | orthogonal | +0.24 [+0.09, +0.40] |

Learned choices (validation, before test access):

| role | chosen | excluded (failed numerically) | rule |
|---|---|---|---|
| generic_twobank | `burnin_steps/generic_twobank__lr=0.01` | none | seed-mean of the mean over the pooled load environments (K/d_k <= 1, equal weight) of best.pt final-quarter stable accuracy on the rule-validation streams; ties: lower mean NLL, then arm name |
| sediment_twopath_fixmix | `burnin_steps/sediment_twopath_fixmix__mix=1` | none | seed-mean of the mean over the pooled load environments (K/d_k <= 1, equal weight) of best.pt final-quarter stable accuracy on the rule-validation streams; ties: lower mean NLL, then arm name |

## Targeted suite (id)

| controller | temporary retention (%) | restricted mean delay | censored (%) | D16 retention (%) |
|---|---|---|---|---|
| M | 88.37 | 7.57 | 0.23 | 40.58 |
| sediment_twopath | 85.11 | 6.69 | 0.05 | 35.32 |
| sediment_denoised | 89.41 | 7.52 | 0.85 | 39.99 |
| sediment_denoised_nofeat | 86.55 | 6.73 | 0.55 | 35.67 |
| sediment_denoised_nocleanup | 90.37 | 7.28 | 1.08 | 38.42 |
| sediment_twopath_nomix | 15.66 | 1.60 | 0.00 | 3.72 |
| sediment_twopath_fixmix | 93.53 | 7.45 | 0.27 | 39.64 |
| generic_twobank | 45.69 | 2.86 | 0.00 | 12.03 |
| dual_trainable_constant | 76.64 | 3.85 | 0.00 | 17.69 |
| loadmix | 88.26 | 7.20 | 0.14 | 38.45 |
| tbptt | 96.85 | 14.41 | 75.47 | 89.34 |
| dual_soft_challenger__b=0.01__c=1__h=9.5 | 99.29 | 12.18 | 12.40 | 70.17 |
| dual_soft_challenger__b=0.1__c=1__h=10.5 | 95.33 | 7.99 | 0.26 | 42.99 |
| dual_challenger_nocount__cold=0.25 | 98.29 | 15.73 | 97.86 | 97.64 |
| dual_challenger_rule__cold=0.25__h=9.5 | 98.27 | 11.93 | 11.88 | 67.97 |
| dual_evidence__a=1__h=1.5 | 44.56 | 1.94 | 0.00 | 5.91 |
| dual_fixed__c=0.07 | 82.53 | 4.52 | 0.00 | 21.89 |
| dual_novelty__g_hi=0.2__g_lo=0.03 | 59.07 | 3.13 | 0.00 | 13.22 |
| dual_surprise__b=-2__c0=0.1 | 85.75 | 5.00 | 0.00 | 24.79 |
| dual_threshold__h=1 | 0.00 | 1.00 | 0.00 | 0.00 |
| dual_twopath_rule__h=8.5 | 98.67 | 11.50 | 13.28 | 65.89 |
| table_refute__h=9 | 100.00 | 9.00 | 0.00 | 50.00 |
| bayes_known_smoothed | 100.00 | 9.00 | 0.00 | 50.00 |
| oracle_prev_or_current | 100.00 | 9.00 | 0.00 | 50.00 |
| oracle_persistence | 92.85 | 1.01 | 0.05 | 91.76 |

## References and state size

| controller | allocated bytes/stream | logical bytes/stream | id | load_k16_d64 | load_k32_d64 | load_k64_d64 | load_k128_d64 | load_k32_d128 | load_k64_d128 | load_k128_d128 | load_k256_d128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M | 8448 | 8448 | 84.11 | 85.81 | 84.32 | 74.52 | 49.31 | 85.54 | 84.44 | 74.82 | 50.42 |
| R* | 8448 | 8448 | 82.53 | 85.16 | 83.07 | 73.14 | 63.91 | 84.84 | 83.48 | 73.03 | 64.21 |
| load_blind | 8448 | 8448 | 82.77 | 84.89 | 83.07 | 67.69 | 39.85 | 84.35 | 83.51 | 68.72 | 41.14 |
| table_refute__h=9 | 416 | 416 | 86.84 | 87.14 | 87.43 | 86.58 | 86.89 | 86.80 | 87.21 | 87.01 | 87.13 |
| bayes_known_smoothed | 528384 | 528384 | 86.92 | 87.16 | 87.51 | 86.67 | 86.92 | 86.83 | 87.15 | 87.07 | 87.16 |
| oracle_prev_or_current | 536832 | 536576 | 86.51 | 87.14 | 87.21 | 82.58 | 62.72 | 86.83 | 86.88 | 83.39 | 63.75 |
| oracle_persistence | 8448 | 8192 | 98.36 | 99.89 | 98.11 | 82.16 | 50.67 | 100.00 | 98.70 | 83.27 | 50.81 |

## Training

M (burnin_steps/sediment_denoised_notrace): best step at the last check for 0 of 8 complete seeds (8 registered).

| arm | seed | steps | best step | best at last check | validation accuracy (%) |
|---|---|---|---|---|---|
| burnin_steps/sediment_denoised_notrace | 211 | 2048 | 768 | False | 85.22 |
| burnin_steps/sediment_denoised_notrace | 223 | 2048 | 1280 | False | 85.09 |
| burnin_steps/sediment_denoised_notrace | 227 | 2048 | 1280 | False | 85.26 |
| burnin_steps/sediment_denoised_notrace | 229 | 2048 | 1536 | False | 85.19 |
| burnin_steps/sediment_denoised_notrace | 233 | 2048 | 1792 | False | 85.09 |
| burnin_steps/sediment_denoised_notrace | 239 | 2048 | 1024 | False | 85.37 |
| burnin_steps/sediment_denoised_notrace | 241 | 2048 | 1792 | False | 85.14 |
| burnin_steps/sediment_denoised_notrace | 251 | 2048 | 1280 | False | 85.34 |
| burnin_steps/sediment_twopath | 211 | 2048 | 2048 | True | 84.13 |
| burnin_steps/sediment_twopath | 223 | 2048 | 2048 | True | 84.28 |
| burnin_steps/sediment_twopath | 227 | 2048 | 1792 | False | 84.30 |
| burnin_steps/sediment_twopath | 229 | 2048 | 1536 | False | 84.55 |
| burnin_steps/sediment_twopath | 233 | 2048 | 1792 | False | 84.24 |
| burnin_steps/sediment_twopath | 239 | 2048 | 1024 | False | 84.27 |
| burnin_steps/sediment_twopath | 241 | 2048 | 1792 | False | 83.73 |
| burnin_steps/sediment_twopath | 251 | 2048 | 1280 | False | 84.54 |
| burnin_steps/sediment_denoised | 211 | 2048 | 768 | False | 84.99 |
| burnin_steps/sediment_denoised | 223 | 2048 | 1536 | False | 84.85 |
| burnin_steps/sediment_denoised | 227 | 2048 | 1280 | False | 85.10 |
| burnin_steps/sediment_denoised | 229 | 2048 | 1536 | False | 84.95 |
| burnin_steps/sediment_denoised | 233 | 2048 | 1792 | False | 84.83 |
| burnin_steps/sediment_denoised | 239 | 2048 | 1024 | False | 85.20 |
| burnin_steps/sediment_denoised | 241 | 2048 | 1792 | False | 84.94 |
| burnin_steps/sediment_denoised | 251 | 2048 | 1792 | False | 85.11 |
| burnin_steps/sediment_denoised_nofeat | 211 | 2048 | 2048 | True | 84.07 |
| burnin_steps/sediment_denoised_nofeat | 223 | 2048 | 1536 | False | 84.10 |
| burnin_steps/sediment_denoised_nofeat | 227 | 2048 | 1280 | False | 84.36 |
| burnin_steps/sediment_denoised_nofeat | 229 | 2048 | 1536 | False | 84.24 |
| burnin_steps/sediment_denoised_nofeat | 233 | 2048 | 1024 | False | 84.08 |
| burnin_steps/sediment_denoised_nofeat | 239 | 2048 | 1024 | False | 84.65 |
| burnin_steps/sediment_denoised_nofeat | 241 | 2048 | 1792 | False | 83.91 |
| burnin_steps/sediment_denoised_nofeat | 251 | 2048 | 1280 | False | 84.55 |
| burnin_steps/sediment_denoised_nocleanup | 211 | 2048 | 2048 | True | 84.31 |
| burnin_steps/sediment_denoised_nocleanup | 223 | 2048 | 2048 | True | 84.34 |
| burnin_steps/sediment_denoised_nocleanup | 227 | 2048 | 1792 | False | 84.15 |
| burnin_steps/sediment_denoised_nocleanup | 229 | 2048 | 1280 | False | 84.33 |
| burnin_steps/sediment_denoised_nocleanup | 233 | 2048 | 1792 | False | 84.45 |
| burnin_steps/sediment_denoised_nocleanup | 239 | 2048 | 1024 | False | 84.57 |
| burnin_steps/sediment_denoised_nocleanup | 241 | 2048 | 1792 | False | 84.40 |
| burnin_steps/sediment_denoised_nocleanup | 251 | 2048 | 1280 | False | 84.57 |
| burnin_steps/sediment_twopath_nomix | 211 | 2048 | 1792 | False | 78.21 |
| burnin_steps/sediment_twopath_nomix | 223 | 2048 | 2048 | True | 78.52 |
| burnin_steps/sediment_twopath_nomix | 227 | 2048 | 1792 | False | 78.41 |
| burnin_steps/sediment_twopath_nomix | 229 | 2048 | 1792 | False | 78.54 |
| burnin_steps/sediment_twopath_nomix | 233 | 2048 | 1792 | False | 78.38 |
| burnin_steps/sediment_twopath_nomix | 239 | 2048 | 1536 | False | 78.50 |
| burnin_steps/sediment_twopath_nomix | 241 | 2048 | 1792 | False | 78.32 |
| burnin_steps/sediment_twopath_nomix | 251 | 2048 | 2048 | True | 78.24 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 211 | 2048 | 768 | False | 82.17 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 223 | 2048 | 1792 | False | 82.34 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 227 | 2048 | 2048 | True | 82.18 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 229 | 2048 | 1792 | False | 82.27 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 233 | 2048 | 768 | False | 82.03 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 239 | 2048 | 768 | False | 82.15 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 241 | 2048 | 1280 | False | 82.14 |
| burnin_steps/sediment_twopath_fixmix__mix=0.75 | 251 | 2048 | 1792 | False | 82.18 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 211 | 2048 | 768 | False | 82.76 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 223 | 2048 | 1792 | False | 82.91 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 227 | 2048 | 2048 | True | 82.93 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 229 | 2048 | 1792 | False | 82.81 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 233 | 2048 | 2048 | True | 83.02 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 239 | 2048 | 1536 | False | 82.85 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 241 | 2048 | 1024 | False | 82.72 |
| burnin_steps/sediment_twopath_fixmix__mix=1 | 251 | 2048 | 1536 | False | 82.56 |
| burnin_steps/generic_twobank__lr=0.001 | 211 | 2048 | 2048 | True | 73.85 |
| burnin_steps/generic_twobank__lr=0.001 | 223 | 2048 | 2048 | True | 74.56 |
| burnin_steps/generic_twobank__lr=0.001 | 227 | 2048 | 2048 | True | 74.38 |
| burnin_steps/generic_twobank__lr=0.001 | 229 | 2048 | 2048 | True | 74.09 |
| burnin_steps/generic_twobank__lr=0.001 | 233 | 2048 | 2048 | True | 74.37 |
| burnin_steps/generic_twobank__lr=0.001 | 239 | 2048 | 2048 | True | 74.73 |
| burnin_steps/generic_twobank__lr=0.001 | 241 | 2048 | 2048 | True | 74.00 |
| burnin_steps/generic_twobank__lr=0.001 | 251 | 2048 | 2048 | True | 74.36 |
| burnin_steps/generic_twobank | 211 | 2048 | 1792 | False | 77.12 |
| burnin_steps/generic_twobank | 223 | 2048 | 2048 | True | 77.68 |
| burnin_steps/generic_twobank | 227 | 2048 | 2048 | True | 77.52 |
| burnin_steps/generic_twobank | 229 | 2048 | 1792 | False | 77.71 |
| burnin_steps/generic_twobank | 233 | 2048 | 1792 | False | 77.00 |
| burnin_steps/generic_twobank | 239 | 2048 | 1536 | False | 77.44 |
| burnin_steps/generic_twobank | 241 | 2048 | 2048 | True | 77.48 |
| burnin_steps/generic_twobank | 251 | 2048 | 1792 | False | 77.45 |
| burnin_steps/generic_twobank__lr=0.01 | 211 | 2048 | 768 | False | 77.69 |
| burnin_steps/generic_twobank__lr=0.01 | 223 | 2048 | 1792 | False | 77.74 |
| burnin_steps/generic_twobank__lr=0.01 | 227 | 2048 | 2048 | True | 77.68 |
| burnin_steps/generic_twobank__lr=0.01 | 229 | 2048 | 1792 | False | 77.92 |
| burnin_steps/generic_twobank__lr=0.01 | 233 | 2048 | 1024 | False | 77.52 |
| burnin_steps/generic_twobank__lr=0.01 | 239 | 2048 | 1280 | False | 77.60 |
| burnin_steps/generic_twobank__lr=0.01 | 241 | 2048 | 2048 | True | 77.53 |
| burnin_steps/generic_twobank__lr=0.01 | 251 | 2048 | 2048 | True | 77.42 |
| burnin_steps/dual_trainable_constant | 211 | 2048 | 1280 | False | 71.63 |
| burnin_steps/dual_trainable_constant | 223 | 2048 | 1792 | False | 71.76 |
| burnin_steps/dual_trainable_constant | 227 | 2048 | 2048 | True | 71.71 |
| burnin_steps/dual_trainable_constant | 229 | 2048 | 1536 | False | 71.65 |
| burnin_steps/dual_trainable_constant | 233 | 2048 | 1024 | False | 71.65 |
| burnin_steps/dual_trainable_constant | 239 | 2048 | 2048 | True | 71.74 |
| burnin_steps/dual_trainable_constant | 241 | 2048 | 2048 | True | 71.77 |
| burnin_steps/dual_trainable_constant | 251 | 2048 | 1792 | False | 71.74 |
| loadmix_steps/sediment_denoised_notrace | 211 | 2048 | 1792 | False | 85.14 |
| loadmix_steps/sediment_denoised_notrace | 223 | 2048 | 2048 | True | 84.95 |
| loadmix_steps/sediment_denoised_notrace | 227 | 2048 | 1536 | False | 84.82 |
| loadmix_steps/sediment_denoised_notrace | 229 | 2048 | 1280 | False | 84.78 |
| loadmix_steps/sediment_denoised_notrace | 233 | 2048 | 1792 | False | 84.43 |
| loadmix_steps/sediment_denoised_notrace | 239 | 2048 | 2048 | True | 84.98 |
| loadmix_steps/sediment_denoised_notrace | 241 | 2048 | 1536 | False | 84.87 |
| loadmix_steps/sediment_denoised_notrace | 251 | 2048 | 1536 | False | 84.91 |
| tbptt/sediment_twopath | 211 | 4096 | 2048 | False | 80.38 |
| tbptt/sediment_twopath | 223 | 4096 | 2048 | False | 79.98 |
| tbptt/sediment_twopath | 227 | 4096 | 4096 | True | 80.35 |
| tbptt/sediment_twopath | 229 | 4096 | 4096 | True | 80.08 |
| tbptt/sediment_twopath | 233 | 4096 | 3072 | False | 80.32 |
| tbptt/sediment_twopath | 239 | 4096 | 4096 | True | 79.99 |
| tbptt/sediment_twopath | 241 | 4096 | 2560 | False | 80.80 |
| tbptt/sediment_twopath | 251 | 4096 | 2048 | False | 80.54 |

## Cost (CPU core-hours)

Measured: 142.83 of the cap 237.00 (projected 157.61).
Failed or interrupted unit invocations (counted): 0.

| stage | measured |
|---|---|
| tune | 21.833 |
| train | 112.146 |
| select | 0.012 |
| eval-rules | 1.225 |
| eval-learned | 7.613 |

## Disclosures

- Protocol 1.1.0 (amendment 2.0.0, section 2): H1 supported, sediment_twopath minus principal (long) dual_novelty +2.75 pp [2.15, 3.36]; H1-rule +1.75 pp against dual_twopath_rule and -7.19 pp against table_refute; H2 not supported (restricted mean delay +10.6 events, 57.3% censored); H3 not supported (+0.18 pp); H3-mix supported. Caveats: training seeds 11 and 23 and the validation episodes were shared with the pilot; validation NLL still fell at the last check for 31 of 50 learned units; on development streams the D1 challenger hand rule scored 82.85% against 79.91% for sediment_twopath.
- Development origin (9.1): the primary load (K/d_k = 1 at d_k = 64), the method M (sediment_denoised_notrace) and its recipe burnin_steps were chosen in development stages D1 to D3 on development streams (master seed 20261203, dev_ namespaces, pilot_eval, diagnostic_dev). Ledger artifacts/dev-2.0.0/variants.json (757bee2bd2b72b8feb490638fb4737ceeb8bdf958942bc6ab80a6f7f5d5e7e94); D3 plan artifacts/dev-2.0.0/d3/plan.json (ce6edcc6c9abaf4525df24a6f007f4735d4ea8efedc3ded1d06a638618dd106f); D3 rule selection d3/rule_selection.json (9086ccb56c5898a762d6ba39e3f8746682d2a85ecc5440d985f5b0c932cd0dc0); D3 results d3/results.json (9e8c2766838c39796846dd57fcce7a3d4fe14158220ac12fb4c9844299aa7d4d).
- D3 dry run (9.2; development streams, seeds 101 and 103, 32 episodes per environment): (a) dev_load_k64_d64 +2.46 pp [1.65, 3.25] against dual_novelty__g_hi=0.15__g_lo=0.03; (b) id +1.00 pp [0.40, 1.60] against dual_soft_challenger__b=0.03__c=1__h=9.5; replication dev_load_k128_d128 +2.56 pp [1.81, 3.33]; scope cells -14.06 and -14.11 pp; orthogonal-key interaction id -0.36 pp, dev_load_k64_d64 +6.74 pp, dev_load_k128_d128 +9.23 pp; sediment_denoised minus M -0.31 pp [-0.55, -0.07], so M has no trace; M's best step was the last check for both seeds (M may still improve after 2,048 updates); measured cost 41.4 CPU core-hours on Della genoa.
- Shared validation streams in D3 (9.3): D3 chose checkpoints on the 1.1.0 validation_long streams, which the 1.1.0 confirmatory run also used; protocol 2.0.0 uses a new master seed, new training seeds and new v2_ namespaces.
- Grid edges (9.4): D3 selected rules at an edge of their grid; a wider check past these edges on the D3 validation streams (1,092 scores, development Mac) did not raise R*(L): best extended configuration dual_challenger_rule__cold=0.55__h=8 at 82.63% against R*(id) 83.04%, and 68.53% and 68.08% against R*(L) 72.58% and 72.43% at the two unit-load cells. Records artifacts/dev-2.0.0/d3_edge/validation.jsonl (47d69e16a7cf831dea306288fddc61554106fd0751679a2312c47d7fc83ac3a0) and artifacts/dev-2.0.0/d3_edge/d3_edge_check.py (31e87cf26a5edc32ddccb1ba33aefa037dbdf12b67490a35a8b51bf42752e52d). The 2.0.0 pool adds the edge values b in {0.2, 0.3, 0.5, 1} and cold in {0.55, 0.65, 0.75}.
- Scope limit (9.5): table_refute and bayes_known_smoothed (references, never comparators) scored about 86.4% to 87.3% at every load in D3, above M at every load; the claim is about the registered pool of in-memory rules that read only the public view and the shared state.
- Sensitivity of part (a) (6.3): the D3 estimate 2.46 pp was only 0.46 pp above the 2 pp threshold; with 8 seeds and 96 episodes the expected 95% CI half-width is about 0.23 to 0.46 pp, so part (a) can fail on new data when the true effect is near the D3 value.

## Figures

![fig1_load_sweep.png](figures/fig1_load_sweep.png)
![fig2_delta_per_load.png](figures/fig2_delta_per_load.png)
![fig3_orthogonal_keys.png](figures/fig3_orthogonal_keys.png)
![fig4_controls.png](figures/fig4_controls.png)
![fig5_stability_plasticity.png](figures/fig5_stability_plasticity.png)
