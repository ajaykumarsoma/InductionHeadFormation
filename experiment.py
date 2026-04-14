"""
Induction Head Formation — Phase Transition During Training
===========================================================
Trains a tiny 2-layer transformer on SYNTHETIC RANDOM TOKEN SEQUENCES
and probes every 200 steps to catch the discrete moment induction heads
form — replicating the core experiment of Olsson et al. 2022.

Why synthetic random sequences (not natural language)?
  In natural language (e.g. Shakespeare), character repetition carries
  little predictive signal: seeing 'e' again doesn't tell you much about
  what follows, because 'e' appears everywhere. Induction heads are
  therefore NOT rewarded by natural-language training.

  With random sequences from a large vocab (200 tokens), exact token
  repetitions ARE strongly informative: if token 137 appeared at position
  5 and now appears again at position 37, then position 6 is a very good
  prediction for position 38. This gives a clean gradient signal that
  reliably produces induction heads, matching Olsson et al.'s setup.

Circuit (Olsson et al. 2022):
  Layer 0  Head *: previous-token head — attends to t-1, copies it into
           the residual stream.
  Layer 1  Head *: induction head — uses Q-K composition with L0 output
           to find the position whose previous token = current token, then
           attends there and predicts its successor.

Measurements (every PROBE_EVERY steps):
  1. Induction score — mean attention on the look-back diagonal in a
     repeated-sequence batch [A₁..A₃₂ | A₁..A₃₂].
     Query at t (second half) should attend to key at t-SEQ_HALF.
  2. ICL ratio — CE(random) / CE(repeated). >1 means the model exploits
     in-context pattern completion.
  3. Previous-token score — mean attention on position t-1 for L0 heads.

Hardware: CPU, synthetic data (no disk I/O per step). ~3 min for 20k steps.
Reference: Olsson et al. (2022). In-context Learning and Induction Heads.
           Transformer Circuits Thread.
"""
import os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE    = "cpu"
SEED      = 42
torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
VOCAB       = 64     # small vocab → dense repetition signal per sequence
D_MODEL     = 64
N_HEADS     = 2
N_LAYERS    = 2      # must be 2: L0 = prev-token, L1 = induction
D_FF        = 256
CONTEXT     = 64
BATCH       = 32
LR          = 1e-3
N_STEPS     = 8_000
PROBE_EVERY = 100
SEQ_HALF    = 32     # repeated sequence: [rand_32 | same_32]
N_PROBE     = 32     # batch size for probe measurements

# ── Synthetic data ────────────────────────────────────────────────────────────
# Mixed training: 50 % pure random + 50 % explicitly repeated sequences.
# The repeated-sequence half provides a strong, low-noise gradient signal
# for induction head formation; the random half prevents trivial copying.
def rand_batch():
    x = torch.randint(VOCAB, (BATCH, CONTEXT))
    return x[:, :-1], x[:, 1:]

def rep_batch(n=N_PROBE):
    """[rand_32 | same_32] — induction head should predict second half."""
    half = torch.randint(VOCAB, (n, SEQ_HALF))
    return torch.cat([half, half], dim=1)   # (n, 64)

def training_batch():
    """50 % random, 50 % repeated."""
    half_b = BATCH // 2
    rx = torch.randint(VOCAB, (half_b, CONTEXT))
    rh = torch.randint(VOCAB, (half_b, SEQ_HALF))
    rep = torch.cat([rh, rh], dim=1)
    x = torch.cat([rx, rep], dim=0)
    idx = torch.randperm(x.shape[0])
    x = x[idx]
    return x[:, :-1], x[:, 1:]

print("=" * 58)
print("Induction Head Formation — Phase Transition Study")
print("=" * 58)
print(f"  Data   : synthetic random  |  vocab={VOCAB}")
print(f"  Model  : {N_LAYERS}L {N_HEADS}H d{D_MODEL}  context={CONTEXT}")
print(f"  Device : {DEVICE}  |  steps={N_STEPS}  probe_every={PROBE_EVERY}")

# ── Model ─────────────────────────────────────────────────────────────────────
class CausalSelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv  = nn.Linear(D_MODEL, 3 * D_MODEL, bias=False)
        self.proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.n_heads = N_HEADS
        self.head_dim = D_MODEL // N_HEADS

    def forward(self, x, return_attn=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        def sh(t): return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
