# InductionHeadFormation

**Training a 2-layer transformer on synthetic sequences to catch the moment induction heads form — and finding that in-context learning ability and the canonical induction circuit are not the same thing.**

---

## The Question

Olsson et al. (2022) showed that in-context learning (ICL) ability in transformers is closely linked to the formation of **induction heads**: a 2-layer circuit where a "previous-token head" in L0 copies token identity into the residual stream, and an "induction head" in L1 uses Q-K composition to find where the previous token appeared earlier and predict what followed it.

The transition is described as **discrete** — a sharp phase transition during training where ICL ability jumps suddenly. This experiment tries to catch that moment in a small 2-layer model trained from scratch on synthetic sequences.

---

## Setup

- **Model:** 2 layers, 2 heads, d_model=64, d_ff=256 — 111k parameters, CPU-only (~90 seconds)
- **Data:** Synthetic random sequences from vocab=64, mixed 50/50 with explicitly repeated sequences `[A₁..A₃₂ | A₁..A₃₂]`
- **Why mixed training?** Pure random sequences (vocab=200) provide too sparse a gradient signal — the model never learns. Repeated sequences give a clean, dense gradient reward for induction.
- **Probe every 100 steps:**
  1. **Induction score** — mean attention weight on the look-back diagonal (query at position t, second half, attends to key at t − 32)
  2. **ICL ratio** — CE(random sequences) / CE(repeated sequences); >1 means the model exploits repetition
  3. **Previous-token score** — mean attention on position t−1 for L0 heads

---

## Results

| Metric | Value |
|---|---|
| ICL ratio at step 1000 | **1.847** — model already exploits repetition |
| ICL ratio at final step | **2.025** — near-optimal (theoretical max ≈ 2.079) |
| Induction score (L1) | **≈ 0.000** throughout — canonical circuit does not form |
| Prev-token score (L0) | **≈ 0.05** — canonical prev-token head does not form either |
| Training loss (final) | **3.115** vs log(64)=4.158 random baseline |

---

## The Key Finding

**ICL ability and the canonical induction head circuit are separable.**

The model achieves near-optimal ICL performance (ratio = 2.025, close to the theoretical maximum of 2.079) without forming the canonical Q-K composition attention circuit described by Olsson et al. The look-back diagonal in L1 attention remains near zero throughout training.

This is consistent with an important nuance from the literature: the canonical induction head circuit (attention-only Q-K composition across layers) is one implementation of ICL, not the only one. In models with MLP layers, the feedforward networks can absorb some or all of the pattern-matching computation, leaving the attention patterns looking diffuse rather than showing a clean diagonal.

**Why the canonical circuit might not form at this scale:**
- The Q-K composition across layers requires the head dimension (32 here) to simultaneously represent token identity in the query and key spaces — tight for V=64
- Attention-only models (no MLP) show cleaner induction circuits because attention is the *only* tool; MLPs provide an alternative route
- Olsson et al. observe the sharp transition in models trained for much longer with more layers

**What does form:** the loss drops significantly below the random baseline (3.115 vs 4.158), the ICL ratio reaches 2.025, and loss on repeated sequences is close to the theoretical minimum — the model is genuinely learning to exploit in-context repetition, just not through the attention mechanism we expected.

---

## Plots

| Plot | What it shows |
|---|---|
| `plots/formation_curves.png` | Induction score (flat) and ICL ratio (rises to 2.025) over training |
| `plots/layer_ordering.png` | L0 and L1 scores together — neither forms a canonical pattern |
| `plots/attention_patterns.png` | Final attention heatmaps — diffuse, no diagonal structure |
| `plots/loss_with_transition.png` | Training loss with (absent) transition marker |

---

## Connection to Portfolio

| Project | Finding |
|---|---|
| **GPT2CircuitAnalysis** | GPT-2 Small *does* have induction heads (L5H1 score 0.7+) |
| **GrokkingMechanisms** | Phase transitions during training (modular arithmetic) |
| **InductionHeadFormation** | ICL ≠ induction heads — small model finds alternative circuit |

The contrast with GPT2CircuitAnalysis is the punchline: fully trained GPT-2 Small has clear induction heads, but a small model trained from scratch in a constrained budget finds a different route to the same ICL behaviour. This suggests the canonical attention circuit emerges later or at larger scale, consistent with Olsson et al.'s observation that the transition is scale-dependent.

---

## Limitations

- **Single model, single seed.** The result might differ with different random seeds or architectures.
- **Small training budget.** 8,000 steps is far less than the training run in Olsson et al. The transition might occur at step 50,000 or 200,000 at this scale.
- **MLP may be absorbing the circuit.** An attention-only version of this model might show cleaner induction head formation. Not tested here.
- **Look-back diagonal metric.** The induction score measures one specific attention pattern. If the circuit is implemented differently, this metric will miss it.

---

## Reference

Olsson et al. (2022). *In-context Learning and Induction Heads.* Transformer Circuits Thread. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
