# Chapter 1 — A Transformer From Tensors to Memory

This chapter walks through the decoder-only transformer in this repo from
two angles:

1. **Tensor flow.** How a batch of `input_ids` becomes `logits`, and what
   shape every intermediate tensor has.
2. **Memory accounting.** How to compute the parameter count, the
   activation memory needed for backprop, and the full training-time
   memory budget (parameters + gradients + optimizer state + activations).

Everything is written in terms of seven configuration knobs, so the
formulas hold for *any* size of this architecture. A worked example using
the repo's default training config sits at the end of each section so you
can sanity-check the math.

## Contents

- [Notation](#notation)
- [1. Architecture](#1-architecture)
  - [High-level data flow](#high-level-data-flow)
  - [Inside one block (pre-norm)](#inside-one-block-pre-norm)
- [2. From `input_ids` to `logits`](#2-from-input_ids-to-logits)
  - [2.1 Embedding stage](#21-embedding-stage)
  - [2.2 One transformer block](#22-one-transformer-block)
  - [2.3 Output head](#23-output-head)
  - [2.4 Why each dimension is what it is](#24-why-each-dimension-is-what-it-is)
- [3. Parameter count](#3-parameter-count)
  - [3.1 Per-component formulas](#31-per-component-formulas)
  - [3.2 Total](#32-total)
- [4. Activation memory](#4-activation-memory)
  - [4.1 How autograd decides what to save](#41-how-autograd-decides-what-to-save)
  - [4.2 Per-block activation accounting](#42-per-block-activation-accounting)
  - [4.3 Embedding / final-norm activations](#43-embedding--final-norm-activations)
  - [4.4 Total activation memory](#44-total-activation-memory)
- [5. Total training memory](#5-total-training-memory)
  - [5.1 Memory for the static (per-parameter) buffers](#51-memory-for-the-static-per-parameter-buffers)
  - [5.2 Total memory formula](#52-total-memory-formula)
  - [5.3 Worked example](#53-worked-example)
  - [5.4 Knobs you can actually turn](#54-knobs-you-can-actually-turn)
- [TL;DR formulas](#tldr-formulas)
- [Appendix: Broadcasting](#appendix-broadcasting)
  - [The rules](#the-rules)
  - [The mental model](#the-mental-model)
  - [Worked example: pairwise distances for k-means](#worked-example-pairwise-distances-for-k-means)

## Notation

| Symbol | Meaning | Code field |
| --- | --- | --- |
| `B` | batch size | `--batch-size` |
| `S` | sequence length | `config.max_seq_len` / `--seq-len` |
| `V` | vocabulary size | `config.vocab_size` |
| `D` | hidden / model dimension | `config.d_model` |
| `H` | number of attention heads | `config.num_heads` |
| `Dh = D / H` | per-head dimension | `config.d_head` |
| `F` | MLP inner dimension | `config.d_ff` |
| `L` | number of transformer blocks | `config.num_layers` |
| `bp` | bytes per parameter element (2 for bf16/fp16, 4 for fp32) | — |

Throughout, the **worked example** uses the values currently in
[train/train.py](train/train.py): `B = 8`, `S = 256`, `D = 256`, `H = 4`,
`Dh = 64`, `F = 1024`, `L = 4`, `V = 50257` (GPT-2 tokenizer).

---

## 1. Architecture

### High-level data flow

```
input_ids                                 logits
(B, S)                                   (B, S, V)
   │                                          ▲
   ▼                                          │
┌─────────────────┐                  ┌─────────────────┐
│ Token Embedding │                  │ LM Head (tied)  │
│   (V, D)        │                  │   weight = E^T  │
└────────┬────────┘                  └────────▲────────┘
         │ (B, S, D)                          │ (B, S, D)
         ▼                                    │
       (+)  ◀── Positional Embedding   ┌──────┴───────┐
         │      (S_max, D), learned    │  LayerNorm   │
         │ (B, S, D)                   │   (final)    │
         ▼                             └──────▲───────┘
   ┌───────────┐                              │ (B, S, D)
   │  Dropout  │                              │
   └─────┬─────┘                ┌─────────────┴────────────┐
         │ (B, S, D)            │                          │
         ▼                      │                          │
   ┌────────────────────────────┴────┐                     │
   │  TransformerBlock  × L          │                     │
   │  (pre-norm: attn + MLP)         │ ────────────────────┘
   └─────────────────────────────────┘
```

Each box is one file:

| Component | File |
| --- | --- |
| Token embedding + assembly + LM head | [model/transformer.py](model/transformer.py) |
| Learned positional embedding | [model/positional_embedding.py](model/positional_embedding.py) |
| One transformer block (pre-norm) | [model/transformer_block.py](model/transformer_block.py) |
| Multi-head attention | [model/attention.py](model/attention.py) |
| MLP (feed-forward) | [model/mlp.py](model/mlp.py) |
| Hyperparameter dataclass | [model/config.py](model/config.py) |

### Inside one block (pre-norm)

```
        x  ── shape (B, S, D)
        │
        ├──────────────────────────┐
        │                          │
        ▼                          │ residual
   ┌─────────┐                     │
   │ LayerNorm                     │
   └────┬────┘                     │
        │                          │
        ▼                          │
   ┌────────────────────┐          │
   │ MultiHeadAttention │          │
   └────┬───────────────┘          │
        │                          │
        ▼                          │
       (+) ◀──────────────────────-┘
        │
        ├──────────────────────────┐
        │                          │
        ▼                          │ residual
   ┌─────────┐                     │
   │ LayerNorm                     │
   └────┬────┘                     │
        │                          │
        ▼                          │
   ┌─────────┐                     │
   │   MLP   │                     │
   └────┬────┘                     │
        │                          │
        ▼                          │
       (+) ◀──────────────────────-┘
        │
        ▼
        y  ── shape (B, S, D)
```

Pre-norm means the LayerNorm sits *inside* each residual branch
(`y = x + sublayer(LN(x))`), which is more stable than the original
post-norm formulation.

---

## 2. From `input_ids` to `logits`

We walk through the forward pass tensor by tensor. Every shape is given
symbolically; a column on the right uses the worked-example numbers.

### 2.1 Embedding stage

| Step | Operation | Output shape | Worked example |
| --- | --- | --- | --- |
| 0 | `input_ids` (int64) | `(B, S)` | `(8, 256)` |
| 1 | `token_embedding[input_ids]` — lookup row `id` from `(V, D)` | `(B, S, D)` | `(8, 256, 256)` |
| 2 | `+ positional_embedding[0:S]` — add `(S, D)` broadcast over batch | `(B, S, D)` | `(8, 256, 256)` |
| 3 | `Dropout(p)` | `(B, S, D)` | `(8, 256, 256)` |

After step 3 we have the residual stream `x ∈ (B, S, D)` that every block
receives and updates.

### 2.2 One transformer block

`x → LN1 → Attention → +x → LN2 → MLP → +`

**LayerNorm 1.** Normalizes the last axis, applies learnable scale and bias.

| Output shape | `(B, S, D)` |

**Multi-head attention** ([model/attention.py](model/attention.py)):

**Attention mask.** The `attn_mask` added in step (d) below is built once
per forward pass in [model/transformer.py](model/transformer.py) as an
*additive* mask: `0` for positions that may attend, `-inf` for positions
that must be blocked. After being added to `scores`, the `-inf` entries
become exactly `0` after `softmax`. The mask is the sum of two pieces:

1. **Causal mask** — a `(S, S)` matrix with `0` on and below the diagonal
   and `-inf` strictly above it, unsqueezed to `(1, 1, S, S)` so it
   broadcasts over batch and heads:

   ```python
   m = torch.full((S, S), float("-inf"), device=device)
   causal = torch.triu(m, diagonal=1).unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)
   ```

   This enforces autoregression: query `i` can only attend to keys
   `0..i`. Row `i` of `scores` ends up with `-inf` in every column
   `j > i`, so softmax assigns zero probability to future tokens.

2. **Padding mask** — only built when an `attention_mask` of shape
   `(B, S)` is passed in (`1` = real token, `0` = pad). It is inverted
   so pads become `-inf`, then unsqueezed over the head and *query*
   axes so each query sees the same per-batch column mask:

   ```python
   pad = (1.0 - attention_mask.float())          # (B, S),  1 at pad
   pad = pad.unsqueeze(1).unsqueeze(2)           # (B, 1, 1, S)
   pad = pad.masked_fill(pad.bool(), float("-inf"))
   ```

   Broadcasting on dims 1 and 2 (`H` and `S_query`) means: for every
   batch element, every head, every query position, any *key column* `j`
   that is a pad receives `-inf`. No real or pad query ever attends to
   a pad key.

3. **Combine** — `attn_mask = causal + pad`, final shape `(B, 1, S, S)`
   (or `(1, 1, S, S)` if no padding mask was given). Adding works
   because `0 + 0 = 0`, `0 + -inf = -inf`, `-inf + -inf = -inf` — a
   position is blocked if it is *either* in the future *or* a pad key.

   | Output shape | Worked example |
   | --- | --- |
   | `(B, 1, S, S)` (broadcasts over `H`) | `(8, 1, 256, 256)` |

   Note this code never builds a *query*-side padding mask: rows that
   correspond to pad queries still produce a valid softmax distribution,
   but those positions are excluded from the loss by `labels = -100`
   (or by the packed-dataset construction that has no padding at all —
   see [train/dataset.py](train/dataset.py)).

| Step | Operation | Output shape | Worked example |
| --- | --- | --- | --- |
| a | `q_proj(x)`, `k_proj(x)`, `v_proj(x)` — each `Linear(D, D)` | `(B, S, D)` × 3 | `(8, 256, 256)` × 3 |
| b | `_split_heads` — reshape `(B, S, D) → (B, S, H, Dh) → (B, H, S, Dh)` | `(B, H, S, Dh)` × 3 | `(8, 4, 256, 64)` × 3 |
| c | `scores = Q @ Kᵀ / √Dh` | `(B, H, S, S)` | `(8, 4, 256, 256)` |
| d | `scores += attn_mask` (causal + padding) | `(B, H, S, S)` | `(8, 4, 256, 256)` |
| e | `attn = softmax(scores, dim=-1)` | `(B, H, S, S)` | `(8, 4, 256, 256)` |
| f | `attn = Dropout(attn)` | `(B, H, S, S)` | `(8, 4, 256, 256)` |
| g | `context = attn @ V` | `(B, H, S, Dh)` | `(8, 4, 256, 64)` |
| h | `_merge_heads` — reshape back | `(B, S, D)` | `(8, 256, 256)` |
| i | `out_proj(context)` — `Linear(D, D)` | `(B, S, D)` | `(8, 256, 256)` |
| j | `Dropout` (residual dropout) | `(B, S, D)` | `(8, 256, 256)` |

Add the residual: `x = x + attention_output`. Shape still `(B, S, D)`.

**LayerNorm 2** → `(B, S, D)`.

**MLP** ([model/mlp.py](model/mlp.py)):

| Step | Operation | Output shape | Worked example |
| --- | --- | --- | --- |
| a | `fc1(x)` — `Linear(D, F)` | `(B, S, F)` | `(8, 256, 1024)` |
| b | `GELU` | `(B, S, F)` | `(8, 256, 1024)` |
| c | `Dropout` | `(B, S, F)` | `(8, 256, 1024)` |
| d | `fc2(x)` — `Linear(F, D)` | `(B, S, D)` | `(8, 256, 256)` |
| e | `Dropout` | `(B, S, D)` | `(8, 256, 256)` |

Add the residual: still `(B, S, D)`.

After `L` blocks, shape is still `(B, S, D)`.

### 2.3 Output head

| Step | Operation | Output shape | Worked example |
| --- | --- | --- | --- |
| 1 | Final `LayerNorm` | `(B, S, D)` | `(8, 256, 256)` |
| 2 | `lm_head(x)` — `Linear(D, V, bias=False)` whose weight is tied to the token embedding matrix | `(B, S, V)` | `(8, 256, 50257)` |

The `(B, S, V)` tensor is the logits used for cross-entropy.

### 2.4 Why each dimension is what it is

* `B`, `S` are dataloader choices.
* `D` is preserved by attention (the projections are `D → D`) and by the
  MLP (the residual sum requires the sub-block to project back to `D`).
* `F > D` — the MLP first widens to give the position-wise transform
  capacity, then projects back.
* `(B, H, S, S)` — the attention matrix is the only tensor whose memory
  scales as `S²` rather than `S`. This is where long-context models pay.

---

## 3. Parameter count

This section gives a closed-form expression for `P_total` as a function
of `(V, S_max, D, H, F, L)`. We then apply it to the worked example.

The model is built in [model/transformer.py](model/transformer.py):

```
token_embedding    : Embedding(V, D)              ─ shared with lm_head
positional_embedding: Embedding(S_max, D)         ─ learned
[ block × L ]      : LayerNorm + Attention + LayerNorm + MLP
final_norm         : LayerNorm(D)
lm_head            : Linear(D, V, bias=False)     ─ weight tied to E
```

### 3.1 Per-component formulas

**Token embedding** — one matrix of shape `(V, D)`:

```
P_emb = V · D
```

**Positional embedding (learned)** — one matrix of shape `(S_max, D)`:

```
P_pos = S_max · D
```

> If you swap back to sinusoidal positional encoding, `P_pos = 0`
> (it is a buffer, not a parameter).

**LayerNorm(D)** — affine `weight` + `bias`, both of length `D`:

```
P_LN = 2 · D
```

**Attention** ([model/attention.py:22-25](model/attention.py#L22-L25)) — four
`Linear(D, D, bias=True)` layers (`q_proj`, `k_proj`, `v_proj`, `out_proj`):

```
P_attn = 4 · (D² + D) = 4 D² + 4 D
```

**MLP** ([model/mlp.py:10-11](model/mlp.py#L10-L11)) —
`Linear(D, F, bias=True)` then `Linear(F, D, bias=True)`:

```
P_mlp = (D·F + F) + (F·D + D) = 2 D F + F + D
```

**One block** (two LayerNorms + attention + MLP):

```
P_block = 2 · P_LN + P_attn + P_mlp
        = 4D + (4 D² + 4 D) + (2 D F + F + D)
        = 4 D² + 2 D F + 9 D + F
```

**LM head** — `Linear(D, V, bias=False)` whose `.weight` is reassigned to
the token-embedding tensor at
[model/transformer.py:39](model/transformer.py#L39):

```
P_lm_head = 0   (weight-tied, no extra parameters)
```

### 3.2 Total

```
┌──────────────────────────────────────────────────────────────────┐
│  P_total = V·D + S_max·D + L · (4 D² + 2 D F + 9 D + F) + 2 D    │
└──────────────────────────────────────────────────────────────────┘
```

Two useful regimes:

* **Embedding-dominated** (small models, large vocab): `V·D` dwarfs
  everything else.
* **Block-dominated** (large `L`): `L · (4 D² + 2 D F)` dominates.
  Within that, `4 D²` (attention) vs. `2 D F` (MLP) determines whether
  the MLP or attention is "larger" — for the common `F = 4D` choice,
  `2DF = 8D²`, so MLPs are 2× the attention parameters.


---

## 4. Activation memory

"Activation memory" is the memory used by the **intermediate tensors that
must be retained from the forward pass so that backward can use them to
compute gradients**. It does *not* include the parameters or their
gradients — that comes in the next section. It scales with `B`, `S`, `L`,
and (critically) with `S²` because of the attention matrix.

### 4.1 How autograd decides what to save

For a layer `y = f(x)`, PyTorch's autograd saves whichever of `x` and `y`
is needed to compute `dx = dy · ∂f/∂x`. Some common rules:

| Layer | What gets saved (per call) | Bytes (bf16 = 2 B/elem) |
| --- | --- | --- |
| `Linear(in, out, bias=…)` | the input tensor | `2 · numel(input)` |
| `LayerNorm(D)` | the input tensor (mean/var are cheap scalars per row) | `2 · numel(input)` + small |
| `GELU` | the input tensor | `2 · numel(input)` |
| `Dropout(p)` | the boolean mask | `1 · numel(input)` (bool mask) |
| Matmul (in attention) | both operands | `2 · numel(A) + 2 · numel(B)` |
| `softmax` | the *output* tensor (probabilities) | `2 · numel(output)` |
| Residual add | nothing extra (gradients flow to both branches) | `0` |

Reshapes / transposes / `_split_heads` / `_merge_heads` save only a
*view*, not new memory.

### 4.2 Per-block activation accounting

The block executes `x → LN1 → MHA → +x → LN2 → MLP → +`. We list every
saved tensor with its shape and bf16 byte cost. Let
`E_D = 2·B·S·D`, `E_F = 2·B·S·F`, `E_S² = 2·B·H·S²` denote the bf16 byte
costs of the three "shape families".

**Attention sub-block:**

| # | Saved by | Tensor | Shape | bf16 bytes |
| --- | --- | --- | --- | --- |
| 1 | `LN1` backward | LN1 input (= block input) | `(B, S, D)` | `E_D` |
| 2 | `q_proj`, `k_proj`, `v_proj` backward | LN1 output (shared input) | `(B, S, D)` | `E_D` |
| 3 | `Q @ Kᵀ` backward | `Q` | `(B, H, S, Dh) ≡ (B, S, D)` | `E_D` |
| 4 | `Q @ Kᵀ` backward | `K` | `(B, H, S, Dh) ≡ (B, S, D)` | `E_D` |
| 5 | `attn @ V` backward | `V` | `(B, H, S, Dh) ≡ (B, S, D)` | `E_D` |
| 6 | `softmax` backward | softmax probabilities | `(B, H, S, S)` | `E_S²` |
| 7 | attention `Dropout` backward | bool mask | `(B, H, S, S)` | `½ E_S²` (bool = 1 B) |
| 8 | `attn @ V` backward | `attn` (= 6) | shared with 6 | — |
| 9 | `out_proj` backward | context = attn @ V | `(B, S, D)` | `E_D` |
| 10 | residual `Dropout` backward | bool mask | `(B, S, D)` | `½ E_D` |

**MLP sub-block:**

| # | Saved by | Tensor | Shape | bf16 bytes |
| --- | --- | --- | --- | --- |
| 11 | `LN2` backward | LN2 input (= post-attn residual) | `(B, S, D)` | `E_D` |
| 12 | `fc1` backward | LN2 output | `(B, S, D)` | `E_D` |
| 13 | `GELU` backward | fc1 output | `(B, S, F)` | `E_F` |
| 14 | first `Dropout` backward | bool mask | `(B, S, F)` | `½ E_F` |
| 15 | `fc2` backward | dropout output | `(B, S, F)` | `E_F` |
| 16 | second `Dropout` backward | bool mask | `(B, S, D)` | `½ E_D` |

Summing within one block:

```
A_block = (7 E_D)           ← rows 1–5, 9, 11–12 are (B, S, D) tensors
        + (1.0 E_D)         ← residual + final dropout masks (rows 10, 16: ½+½)
        + (2 E_F)           ← fc1 output and dropout-out tensor (rows 13, 15)
        + (0.5 E_F)         ← first MLP dropout mask (row 14)
        + (1.5 E_S²)        ← softmax probs + attention dropout mask (rows 6+7)
```

Cleaning up:

```
┌──────────────────────────────────────────────────────────────┐
│  A_block ≈ 8 · E_D + 2.5 · E_F + 1.5 · E_S²        (bf16)    │
│         =  16 · B·S·D + 5 · B·S·F + 3 · B·H·S²    bytes      │
└──────────────────────────────────────────────────────────────┘
```

> The exact coefficient (here: 16 / 5 / 3) varies by ±1 between
> references depending on whether you count the dropout masks, whether
> `LayerNorm` saves the input or the normalized output, and whether
> attention and projection are fused. Don't fixate on it — what matters
> is the *shape* of the formula: linear in `D`, linear in `F`, and
> quadratic in `S`.

### 4.3 Embedding / final-norm activations

Outside the blocks, we keep:

* The dropped-out post-embedding residual stream that feeds block 0:
  `(B, S, D) → E_D` bytes, plus a dropout mask `½ E_D`.
* The input to the final `LayerNorm`: `E_D`.
* The input to the LM head: `E_D`.
* The `logits` `(B, S, V)`: `2 · B · S · V` bytes (this is *big* if `V` is
  large — for the worked example, `2·8·256·50257 ≈ 196 MB`).

These contribute:

```
A_outside ≈ 3.5 · E_D + 2 · B · S · V
```

### 4.4 Total activation memory

```
┌──────────────────────────────────────────────────────────────┐
│  A_total ≈ L · (16 B S D + 5 B S F + 3 B H S²)               │
│           + 3.5 · (2 B S D) + 2 B S V        bytes (bf16)    │
└──────────────────────────────────────────────────────────────┘
```

For fp32 forward (no AMP), multiply the bf16 terms by 2 (drop the bool
mask factors of ½ — masks are still 1 byte either way).

---

## 5. Total training memory

To do one optimizer step we need, in addition to activations:

1. **Parameters** themselves (the weights).
2. **Gradients** of the loss with respect to each parameter.
3. **Optimizer state** — for Adam, two extra tensors per parameter
   (first moment `m`, second moment `v`).
4. **Activations** for backward (Section 4).
5. Small overhead for input batches, attention masks, RNG, framework
   bookkeeping (usually < 1 % of the rest).

We give the formula for the most common configuration —
**AdamW with mixed-precision (bf16 forward, fp32 master weights)** — and
then table the alternatives.

### 5.1 Memory for the static (per-parameter) buffers

Define `P = P_total` (Section 3). Then for each storage role, the memory
is `P × bytes_per_role`.

**Mixed-precision AdamW** ([train/trainer.py](train/trainer.py) uses AMP):

| Role | Dtype | Bytes / param | Why |
| --- | --- | --- | --- |
| Weights used in forward | bf16 | `2` | what the kernels read |
| Gradients | bf16 | `2` | accumulated during backward |
| Master weights | fp32 | `4` | the "source of truth" updated by AdamW |
| Adam first moment `m` | fp32 | `4` | running mean of gradients |
| Adam second moment `v` | fp32 | `4` | running variance of gradients |
| **Total per parameter** | | **`16`** | |


> Note that **mixed-precision AdamW and pure-fp32 AdamW take the same
> total** — 16 bytes/param. Mixed precision mainly saves on 
> *activation* memory, not parameter memory.

**What lives in fp32 vs low precision.** Mixed precision is really about
*forward/backward compute* and *activation memory*; the per-parameter
total is unchanged (see note above). There are two common implementation
styles, and they store *different* per-parameter buffers even though
both sum to 16 bytes/param:

The table earlier in this section describes the explicit-master-copy
style. **This codebase uses autocast**
([train/trainer.py:87–124](train/trainer.py#L87)): the model's parameters
stay fp32 throughout, and `torch.amp.autocast(dtype=amp_dtype)` decides
per-op which intermediates to compute in `amp_dtype` (bf16 when the GPU
supports it, fp16 otherwise).

Inside an autocast region PyTorch keeps an op-level allowlist:

| Computation | Runs in | Why |
| --- | --- | --- |
| `Linear` / `matmul` (Q, K, V projections, MLP, LM head) | bf16 | matmul kernels run at full tensor-core throughput in bf16 and accumulate in fp32 internally |
| Batched matmul (`Q @ Kᵀ`, `attn @ V`) | bf16 | same |
| `softmax`, `log_softmax`, `cross_entropy` | fp32 | exponentials and log-sum-exp overflow and lose precision in bf16/fp16 |
| `LayerNorm`, `RMSNorm` | fp32 | mean/var reductions and `1/√var` need fp32 precision |
| Element-wise (`GELU`, `add`, `dropout`) | inherits input dtype | cheap, numerically forgiving |
| Loss reduction, `clip_grad_norm_`, optimizer step | fp32 | applied to fp32 grads/params outside the autocast block |

Each saved activation inherits the dtype of the op that produced it.
For one block under bf16 autocast in this repo, the activation table
from Section 4.2 reads as:

| Saved tensor | Dtype | Why |
| --- | --- | --- |
| Block input `x` (residual stream) | bf16 | output of the previous `out_proj` / `fc2` (`Linear`) |
| `LN1` / `LN2` input | bf16 | the residual stream is bf16 |
| `LN1` / `LN2` output (= input to projections) | fp32 | LayerNorm upcasts |
| `Q`, `K`, `V` | bf16 | output of `Linear` |
| Softmax probabilities | fp32 | softmax upcasts |
| Attention dropout mask | bool (1 B) | dtype-independent |
| Context = `attn @ V` | bf16 | batched matmul output |
| `out_proj` / `fc1` / `fc2` outputs | bf16 | `Linear` outputs |
| `GELU` input (= `fc1` output) | bf16 | element-wise inherits |
| Activation gradients (during backward) | same dtype as the corresponding forward tensor | autograd casts as needed |
| Weight gradients in `param.grad` | fp32 | leaf parameter is fp32, so the accumulator is fp32 |
| Logits, loss | fp32 | cross-entropy upcasts |

This is why **mixed precision roughly halves activation memory** (the
`E_D` and `E_F` rows in Section 4.2's table are 2 B/elem instead of
4 B/elem) but **does not shrink the per-parameter total** in Section
5.1 above. The fp32 islands (LayerNorm output, softmax probabilities)
were the cheaper part of the activation budget to begin with, so the
halving is close to total even though it isn't literal.

**`bf16` vs `fp16`.** Both use 16-bit storage, but they trade off
range vs precision differently. `bf16` matches fp32's 8-bit exponent
(same overflow/underflow range, less mantissa precision) and so needs
no loss scaling; `fp16` has a much narrower exponent range, so
gradients silently underflow to zero without help. The fix is loss
scaling: `torch.amp.GradScaler` keeps a single fp32 scalar `s` that
multiplies the loss before `.backward()` and is undone before the
optimizer step ([train/trainer.py:89](train/trainer.py#L89), enabled
only on the fp16 path). It costs ~4 bytes total — negligible — but it
*is* extra state when running fp16.

### 5.2 Total memory formula

```
┌──────────────────────────────────────────────────────────────────┐
│  M_total =  P · bytes_per_param_role_sum   (Section 5.1)         │
│           + A_total                         (Section 4)          │
│           + overhead   (≪ either of the above)                   │
└──────────────────────────────────────────────────────────────────┘
```

Equivalent compact form for mixed-precision AdamW:

```
  M_total ≈ 16 · P                   ← weights + grads + master + m + v
          + A_total(B, S, …)         ← activation memory
          + O(B·S·V) bookkeeping     ← logits, loss, cross-entropy intermediates
```

### 5.3 Worked example

`P = 16,090,880` (Section 3.3), mixed-precision AdamW, `A_total ≈ 296 MiB`
(Section 4.5):

| Component | Formula | Value |
| --- | --- | --- |
| Weights (bf16) | `2 P` | `30.7 MiB` |
| Gradients (bf16) | `2 P` | `30.7 MiB` |
| Master weights (fp32) | `4 P` | `61.4 MiB` |
| Adam `m` (fp32) | `4 P` | `61.4 MiB` |
| Adam `v` (fp32) | `4 P` | `61.4 MiB` |
| **Parameter-bound total** | `16 P` | **`245.6 MiB`** |
| Activations | Section 4.5 | **`≈ 296 MiB`** |
| **Grand total** | | **`≈ 540 MiB`** |

So this 16 M-parameter model trains comfortably on a single GPU at
`B = 8, S = 256`. The activation memory and the parameter-state memory
are roughly the same order — typical for small-to-medium models. As `P`
grows and `S` stays modest, the `16 P` term dominates. As `S` grows,
the activations (with their `S²` factor) come to dominate.

### 5.4 Knobs you can actually turn

| Knob | What it scales | When to reach for it |
| --- | --- | --- |
| Lower batch size `B` | activations linearly | OOM during training |
| Lower seq len `S` | activations roughly quadratically | OOM, or you don't need long context |
| Activation checkpointing | recompute the `(B, S, F)` and `(B, H, S²)` tensors during backward — saves most of `A_total`, costs extra forward FLOPs | training large models on small GPUs |
| Smaller optimizer (SGD vs Adam) | from `16 P` to `12 P` or `8 P` | parameter memory pressure |
| ZeRO / sharded optimizer states | divides optimizer state by data-parallel world size | multi-GPU training |
| Mixed precision (bf16 / fp16) | activations roughly halve; parameter total unchanged (see 5.1) | almost always on modern GPUs |

---

## TL;DR formulas

```
P_total   = V·D + S_max·D + L·(4D² + 2DF + 9D + F) + 2D

A_block   ≈ 16 B S D + 5 B S F + 3 B H S²            (bytes, bf16)
A_total   ≈ L · A_block + 7 B S D + 2 B S V          (bytes, bf16)

M_total   ≈ 16 · P_total + A_total                   (bytes, mixed-prec AdamW)
```

---

## Appendix: Broadcasting

Many of the shape juggles in this chapter (adding a `(1, 1, S, S)`
causal mask to a `(B, H, S, S)` score tensor, adding a `(B, 1, 1, S)`
padding mask, broadcasting a `(S, D)` positional embedding over the
batch) rely on **broadcasting**. The rules are short, the mental model
is short, and once both click, a lot of code stops looking magical.

### The rules

Given two tensors `A` of shape `(a_n, …, a_1)` and `B` of shape
`(b_m, …, b_1)`, NumPy / PyTorch decide whether they can be combined
element-wise by aligning their shapes **from the right** and applying
these rules at each aligned axis:

1. If both sizes are equal, fine.
2. If one of the sizes is `1`, fine — that axis is *broadcast* (the
   same value is reused along it).
3. If one of the tensors has fewer dims than the other, the missing
   leading dims are treated as size `1` (rule 2 then applies to them).
4. Otherwise, error.

The output shape at each axis is `max(a_i, b_i)`. No data is copied —
the broadcast axis is implemented by setting its stride to `0`, so the
same memory is reread.

Tiny example:

```
A: shape (3,)        → aligned as (1, 1, 3)
B: shape (4, 1, 3)   → already (4, 1, 3)
A + B: shape         →          (4, 1, 3)
```

### The mental model

> A size-`1` axis means *"this dimension is free — the same value will
> be reused everywhere along it."* The way you choose which axes get
> broadcast against which is by inserting size-`1` axes in the right
> positions, using `unsqueeze(d)` or the equivalent indexing trick
> `x[:, None, :]`.

This is exactly what the attention-mask construction does:

```
causal_mask :  (   1, 1, S, S)   ← broadcasts over batch and heads
key_padding :  (B,    1, 1, S)   ← broadcasts over heads and query axis
sum         :  (B,    1, S, S)   ← (B, 1, S, S), then added to scores (B, H, S, S)
```

Each `1` is a deliberate "broadcast me along this axis" marker.

### Worked example: pairwise distances for k-means

A clean illustration of the same idea. You have

* `points` of shape `(D, F)` — `D` points in `F`-dim feature space,
* `centroids` of shape `(C, F)` — `C ≪ D` cluster centers,

and you want `dists` of shape `(D, C)` where `dists[i, j]` is the
Euclidean distance from point `i` to centroid `j`. The naive double
`for` loop is `O(D·C)` Python overhead. Broadcasting collapses it to
one expression:

```python
import torch

# Insert size-1 axes so the two operands align as (D, 1, F) and (1, C, F).
diff   = points[:, None, :] - centroids[None, :, :]   # (D, C, F)
sq_dist = (diff ** 2).sum(dim=-1)                     # (D, C)
dists  = sq_dist.sqrt()                               # (D, C)

# k-means assignment: nearest centroid per point.
assignments = sq_dist.argmin(dim=1)                   # (D,)
```

What happens shape-wise:

```
points[:,  None, :]  : (D, 1, F)
centroids[None, :, :]: (1, C, F)
align from the right :   D  1  F
                         1  C  F
                       ----------
broadcast output     :   D  C  F
```

The `(D, 1, F)` tensor reuses each point along the `C` axis (its stride
on that axis is `0`); the `(1, C, F)` tensor reuses each centroid along
the `D` axis. Their elementwise difference materializes a `(D, C, F)`
tensor where row `i`, slot `j` holds `points[i] - centroids[j]`. One
sum over the last axis gives squared distances; one sqrt gives the
real thing.

Two important caveats — both worth knowing because they come up
constantly:

1. **The intermediate `(D, C, F)` tensor is real memory.** For
   `D = 10⁶`, `C = 100`, `F = 128` in fp32, that's `~51 GB`. The
   broadcast itself is free (zero-stride view), but the *result of the
   subtraction* is a fresh tensor of the broadcast shape. Profile
   accordingly.

2. **For k-means and friends you don't actually need that
   intermediate.** Use the algebraic identity
   `‖x − c‖² = ‖x‖² + ‖c‖² − 2·x·c`, which only needs a matmul:

   ```python
   x2 = (points    ** 2).sum(dim=1, keepdim=True)   # (D, 1)
   c2 = (centroids ** 2).sum(dim=1, keepdim=True).T # (1, C)
   sq_dist = x2 + c2 - 2.0 * points @ centroids.T   # (D, C)
   ```

   Here every operand and intermediate is at most `(D, C)`. This is
   what `torch.cdist(points, centroids)` does under the hood, plus a
   sqrt and a clamp to avoid tiny negatives from floating-point error.
   You only fall back to the explicit `(D, C, F)` broadcast form when
   the per-coordinate `diff` tensor is what you actually want
   (e.g. for the centroid update step in k-means, where you need to
   accumulate the points themselves, not just their distances).

The same `unsqueeze`-and-broadcast pattern appears everywhere in deep
learning — adding a bias to a batched activation, computing pairwise
similarities (attention is literally a softmax over pairwise
similarities), masking, multi-head reshapes. Once you start seeing
`None` / `unsqueeze` as "insert a free axis here," the rest of the
code reads itself.
