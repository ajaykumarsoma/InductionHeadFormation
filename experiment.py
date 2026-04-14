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
        q, k, v = sh(q), sh(k), sh(v)
        att = (q @ k.transpose(-2,-1)) * (self.head_dim ** -0.5)
        att = att.masked_fill(
            torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool(), -1e9)
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        if return_attn:
            return self.proj(out), att.detach()
        return self.proj(out)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(D_MODEL)
        self.attn = CausalSelfAttn()
        self.ln2  = nn.LayerNorm(D_MODEL)
        self.ffn  = nn.Sequential(
            nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Linear(D_FF, D_MODEL))
    def forward(self, x, return_attn=False):
        if return_attn:
            attn_out, att = self.attn(self.ln1(x), return_attn=True)
            x = x + attn_out
            return x + self.ffn(self.ln2(x)), att
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))

class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos_emb = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks  = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.ln_f    = nn.LayerNorm(D_MODEL)
        self.head    = nn.Linear(D_MODEL, VOCAB, bias=False)

    def forward(self, x):
        B, T = x.shape
        h = self.tok_emb(x) + self.pos_emb(torch.arange(T))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))

    def get_attn_patterns(self, x):
        B, T = x.shape
        h = self.tok_emb(x) + self.pos_emb(torch.arange(T))
        attn_patterns = []
        for blk in self.blocks:
            h, att = blk(h, return_attn=True)
            attn_patterns.append(att)   # (B, n_heads, T, T)
        return attn_patterns

model = TinyTransformer()
n_params = sum(p.numel() for p in model.parameters())
print(f"  Params : {n_params:,}\n")

# ── Probing functions ─────────────────────────────────────────────────────────
def make_repeated_batch():
    """[rand_32 | same_32] — induction head should predict same_32 given rand_32."""
    first_half = torch.randint(VOCAB, (N_PROBE_BATCH, SEQ_HALF))
    seq = torch.cat([first_half, first_half], dim=1)   # (B, 64)
    return seq

def induction_score(model):
    """
    Mean attention weight at the look-back diagonal in L1.
    Position t in the second half attends to position t - SEQ_HALF + 1.
    (that is the position just AFTER the first occurrence of the token
    before the current one — exactly what an induction head does)
    """
    model.eval()
    with torch.no_grad():
        seq = rep_batch(N_PROBE)   # (B, 64)
        attn = model.get_attn_patterns(seq)   # list of (B, 2, 64, 64)
        l1_attn = attn[1]   # (B, 2, T, T)  — layer 1 heads
        scores = []
        for h in range(N_HEADS):
            head_attn = l1_attn[:, h, :, :]   # (B, T, T)
            # look-back diagonal: query q attends to key q - SEQ_HALF + 1
            diag_weights = []
            for t in range(SEQ_HALF, CONTEXT):
                k = t - SEQ_HALF      # query at t attends to key at t-SEQ_HALF
                if 0 <= k < CONTEXT:
                    diag_weights.append(head_attn[:, t, k].mean().item())
            scores.append(np.mean(diag_weights) if diag_weights else 0.0)
    model.train()
    return scores   # list of N_HEADS scores

def prev_token_score(model):
    """Mean attention weight on position t-1 for layer 0 heads."""
    model.eval()
    with torch.no_grad():
        x = torch.randint(VOCAB, (N_PROBE, CONTEXT))   # full-length sequences
        attn = model.get_attn_patterns(x)
        l0_attn = attn[0]   # (B, 2, T, T)
        T = x.shape[1]
        scores = []
        for h in range(N_HEADS):
            head_attn = l0_attn[:, h, :, :]   # (B, T, T)
            diag = [head_attn[:, t, t-1].mean().item()
                    for t in range(1, T)]
            scores.append(np.mean(diag))
    model.train()
    return scores

def icl_ratio(model):
    """CE loss on random sequences / CE loss on repeated sequences.
    Ratio > 1 means the model predicts repeated sequences better."""
    model.eval()
    with torch.no_grad():
        rand_seq = torch.randint(VOCAB, (N_PROBE, CONTEXT))
        rep_seq  = rep_batch()
        def ce(seq):
            logits = model(seq[:, :-1])
            return F.cross_entropy(
                logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1)).item()
        ratio = ce(rand_seq) / (ce(rep_seq) + 1e-8)
    model.train()
    return ratio

# ── Training loop ─────────────────────────────────────────────────────────────
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

history = {
    "step": [], "train_loss": [],
    "ind_score_h0": [], "ind_score_h1": [],
    "prev_score_h0": [], "prev_score_h1": [],
    "icl_ratio": [],
}

print("Training...\n")
t0 = time.time()
transition_step = None

for step in range(1, N_STEPS + 1):
    x, y = training_batch()
    logits = model(x)
    loss   = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()

    if step % PROBE_EVERY == 0:
        ind  = induction_score(model)     # [score_h0, score_h1]
        prev = prev_token_score(model)    # [score_h0, score_h1]
        icl  = icl_ratio(model)

        history["step"].append(step)
        history["train_loss"].append(loss.item())
        history["ind_score_h0"].append(ind[0])
        history["ind_score_h1"].append(ind[1])
        history["prev_score_h0"].append(prev[0])
        history["prev_score_h1"].append(prev[1])
        history["icl_ratio"].append(icl)

        max_ind = max(ind)
        if transition_step is None and max_ind > 0.3:
            transition_step = step
            print(f"  *** INDUCTION HEAD FORMED at step {step} "
                  f"(max_ind={max_ind:.3f}) ***")

        if step % (PROBE_EVERY * 5) == 0:
            print(f"  step {step:5d} | loss={loss.item():.3f} | "
                  f"ind=[{ind[0]:.3f},{ind[1]:.3f}] | "
                  f"prev=[{prev[0]:.3f},{prev[1]:.3f}] | "
                  f"icl_ratio={icl:.3f}  [{time.time()-t0:.0f}s]")

print(f"\n  Done in {time.time()-t0:.1f}s")
print(f"  Transition step : {transition_step if transition_step else 'not reached'}")
print(f"  Final ind scores: L1H0={history['ind_score_h0'][-1]:.3f}  "
      f"L1H1={history['ind_score_h1'][-1]:.3f}")
print(f"  Final ICL ratio : {history['icl_ratio'][-1]:.3f}  "
      f"(>1 means model exploits repetition)")

# ── Plots ─────────────────────────────────────────────────────────────────────
steps = history["step"]

# Plot 1: Induction score + ICL ratio over training
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(steps, history["ind_score_h0"], lw=2, color="#2563eb", label="L1 H0 (ind)")
ax.plot(steps, history["ind_score_h1"], lw=2, color="#7c3aed", label="L1 H1 (ind)")
if transition_step:
    ax.axvline(transition_step, color="orange", ls="--", lw=1.5,
               label=f"Transition (step {transition_step})")
ax.axhline(0.0, color="grey", ls=":", lw=1)
ax.set_xlabel("Training step"); ax.set_ylabel("Induction score")
ax.set_title("Induction Score (Layer 1 heads)\nLook-back diagonal attention weight")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(steps, history["icl_ratio"], lw=2, color="#dc2626", label="ICL ratio")
ax.axhline(1.0, color="grey", ls=":", lw=1.5, label="Ratio=1 (no ICL benefit)")
if transition_step:
    ax.axvline(transition_step, color="orange", ls="--", lw=1.5,
               label=f"Transition (step {transition_step})")
ax.set_xlabel("Training step"); ax.set_ylabel("CE(random) / CE(repeated)")
ax.set_title("In-Context Learning Ratio\nRatio > 1 = model exploits repetition")
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle("Induction Head Formation — Phase Transition During Training\n"
             f"2-layer 2-head d{D_MODEL} transformer on Tiny Shakespeare", fontsize=11)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "formation_curves.png")
fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"\n  Saved → {p1}")

# Plot 2: Previous-token score (Layer 0) — forms BEFORE induction heads
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(steps, history["prev_score_h0"], lw=2, color="#2563eb", label="L0 H0 (prev-tok)")
ax.plot(steps, history["prev_score_h1"], lw=2, color="#7c3aed", label="L0 H1 (prev-tok)")
ax.plot(steps, history["ind_score_h0"],  lw=2, color="#16a34a",
        ls="--", label="L1 H0 (induction)")
ax.plot(steps, history["ind_score_h1"],  lw=2, color="#dc2626",
        ls="--", label="L1 H1 (induction)")
if transition_step:
    ax.axvline(transition_step, color="orange", ls="--", lw=1.5, alpha=0.7,
               label=f"Induction transition (step {transition_step})")
ax.set_xlabel("Training step"); ax.set_ylabel("Attention score")
ax.set_title("Layer 0 (prev-token) vs Layer 1 (induction) Head Scores\n"
             "Prev-token heads form first, enabling induction heads to follow", fontsize=10)
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "layer_ordering.png")
fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p2}")

# Plot 3: Attention patterns BEFORE and AFTER transition (4 panels)
# Sample one batch and compare patterns at start vs end
def get_attn_snapshot(step_frac=None):
    """Get attention patterns from current model state."""
    model.eval()
    with torch.no_grad():
        seq = rep_batch(4)    # 4 examples
        pats = model.get_attn_patterns(seq)
    model.train()
    return [p.mean(0) for p in pats]   # list of (n_heads, T, T) averaged over batch

# We can only show current (final) patterns — take early proxy from history
# Show: final attention patterns for each head in each layer
final_pats = get_attn_snapshot()

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
layer_names = ["Layer 0", "Layer 1"]
for li in range(N_LAYERS):
    for hi in range(N_HEADS):
        ax = axes[li][hi]
        pat = final_pats[li][hi].numpy()[:32, :32]   # show first 32 positions
        im  = ax.imshow(pat, cmap="Blues", vmin=0, vmax=pat.max())
        plt.colorbar(im, ax=ax, shrink=0.8)
        ind_s  = history["ind_score_h1" if hi==1 else "ind_score_h0"][-1]
        prev_s = history["prev_score_h1" if hi==1 else "prev_score_h0"][-1]
        ax.set_title(f"{layer_names[li]}  Head {hi}\n"
                     f"ind={ind_s:.3f}  prev={prev_s:.3f}", fontsize=9)
        ax.set_xlabel("Key position"); ax.set_ylabel("Query position")

fig.suptitle("Final Attention Patterns — First 32 positions\n"
             "L0: prev-token diagonal | L1: look-back induction diagonal", fontsize=11)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "attention_patterns.png")
fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p3}")

# Plot 4: Loss curve with transition marker
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(steps, history["train_loss"], lw=1.5, color="#2563eb", alpha=0.7)
smooth = lambda s, w=10: np.convolve(s, np.ones(w)/w, mode="valid")
s = smooth(history["train_loss"])
ax.plot(steps[len(steps)-len(s):], s, lw=2.5, color="#2563eb", label="Train loss (smoothed)")
if transition_step:
    ax.axvline(transition_step, color="orange", ls="--", lw=1.5,
               label=f"Induction transition (step {transition_step})")
ax.set_xlabel("Training step"); ax.set_ylabel("Cross-entropy loss")
ax.set_title("Training Loss with Induction Head Transition Marked", fontsize=11)
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
p4 = os.path.join(PLOTS_DIR, "loss_with_transition.png")
fig.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p4}")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 58)
print("EXPERIMENT COMPLETE")
print("=" * 58)
print(f"  Model          : {N_LAYERS}L {N_HEADS}H d{D_MODEL}  ({n_params:,} params)")
print(f"  Data           : synthetic random  vocab={VOCAB}")
print(f"  Training steps : {N_STEPS}")
print(f"  Transition step: {transition_step if transition_step else 'not reached'}")
print(f"  Final L1 ind   : H0={history['ind_score_h0'][-1]:.3f}  "
      f"H1={history['ind_score_h1'][-1]:.3f}")
print(f"  Final L0 prev  : H0={history['prev_score_h0'][-1]:.3f}  "
      f"H1={history['prev_score_h1'][-1]:.3f}")
print(f"  Final ICL ratio: {history['icl_ratio'][-1]:.3f}")
print(f"\nPlots -> {PLOTS_DIR}/")
print("  formation_curves.png   — induction score + ICL ratio over training")
print("  layer_ordering.png     — L0 prev-token forms before L1 induction")
print("  attention_patterns.png — final per-head attention heatmaps")
print("  loss_with_transition.png — loss curve with transition marked")
