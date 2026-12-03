# Related work

This file records the work that research.md section 1.2 names as context.
It keeps two kinds of statement apart:

- **Published context**: what each reference is and why it is relevant, as stated in research.md 1.2.
- **Tested here**: the hypotheses H1 to H4, which this repository tests and does not take from any reference.

None of the references establishes the novelty of the exact experimental question.
The implementation is a reduced experimental model.
It does not reproduce the full language-model architectures of these works.

## Published context

### Gated recurrent associative memory with error-correcting writes

Yang, Kautz, and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025.
[arXiv:2412.06464](https://arxiv.org/abs/2412.06464); [official implementation](https://github.com/NVlabs/GatedDeltaNet).

- Relevance: motivates gated recurrent associative memory and error-correcting (delta-rule) writes.
- Use here: the delta primitive (`sediment/models/delta.py`) and the `gated_delta_single` context baseline, a single bank with learned decay and write strength.
- Not used here: the full Gated DeltaNet layer, chunked parallel training, and language modeling.

### Learned test-time memory and surprise

Behrouz et al., *Titans: Learning to Memorize at Test Time*, NeurIPS 2025.
[arXiv:2501.00663](https://arxiv.org/abs/2501.00663).

- Relevance: motivates learned test-time memory and surprise-based adaptation.
- Use here: the `dual_surprise` baseline, a consolidation rate that depends on the instantaneous prediction error, and the `dual_instant` control.
- Not used here: test-time gradient descent. Gate parameters are frozen during evaluation.

### Different update frequencies and learned memory rules

Behrouz et al., *Nested Learning: The Illusion of Deep Learning Architectures*, NeurIPS 2025.
[Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html); [Google Research explanation](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/).

- Relevance: motivates memories that update at different frequencies and learned memory rules.
- Use here: the fast bank `F` and the slow bank `S`, which differ only in how often and how strongly they are written.
- Not used here: multi-level optimization of a full network.

### Decoupled erase and write

*Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*, 2026 preprint.
[arXiv:2605.22791](https://arxiv.org/abs/2605.22791).

- Relevance: distinguishes erasure from writing in delta-rule memories.
- Use here: none. research.md 1.2 marks it as not implemented in the core experiment.

### Change detection in Bayesian online learning

*Detecting and Adapting to Irregular Distribution Shifts in Bayesian Online Learning*, NeurIPS 2021.
[Proceedings](https://papers.nips.cc/paper_files/paper/2021/hash/362387494f6be6613daea643a7706a42-Abstract.html).

- Relevance: motivates a strong causal probabilistic change-detection comparator.
- Use here: `bayes_known_exact` and `bayes_known_smoothed`, causal Bayesian filters that know the in-distribution transition law (`sediment/models/bayes.py`).
- Not used here: the method of the paper itself. The filter here is exact for the synthetic generator, not a general online learner.

### Selective consolidation

*Selective consolidation of learning and memory via recall-gated plasticity*, 2024.
[PMC11257680](https://pmc.ncbi.nlm.nih.gov/articles/PMC11257680/).

- Relevance: prior work on selective consolidation and protection from spurious updates.
- Use here: the evidence-dependent baselines (`dual_evidence`, `dual_threshold`) and the exact `table_threshold` comparator, which consolidate only after repeated agreeing observations.

## Tested here

The hypotheses below are questions of this study (research.md 1.1).
The references above motivate them; they do not show them.
Results and verdicts are only in the report that `python -m sediment.cli report` writes from measured artifacts.

- H1: a learned history-dependent consolidation policy improves persistent-value recall over fixed-rate, surprise-dependent and evidence-threshold policies at a matched recurrent state budget.
- H2: the improvement does not come only from fewer slow-memory writes; permanent changes are incorporated with comparable or lower delay.
- H3: the improvement depends on evidence accumulated across observations, not only on the instantaneous prediction error.
- H4: a gate trained on streams of at most 512 events keeps a measurable advantage at 4,096 and 16,384 events.

A dual-timescale memory with delta-rule writes is an established idea.
This repository does not present the two-memory architecture as a contribution.
