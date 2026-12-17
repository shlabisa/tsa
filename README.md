# Sequence Models: From RNNs to Transformers

A first-principles study guide covering everything that consumes ordered data — sensor time series, text, audio, and images(via patching).

---

## Table of Contents

1. [The Problem](#1-the-problem)
2. [Evolution of Sequence Models](#2-evolution-of-sequence-models)
3. [Tokenization and Embeddings](#3-tokenization-and-embeddings)
4. [Transformer Mechanics](#4-transformer-mechanics)
5. [Transformer Taxonomy](#5-transformer-taxonomy)
6. [Autoregressive Generation, Prefill, Decode, KV-Cache](#6-autoregressive-generation)
7. [Parameter Counting and Memory Sizing](#7-parameter-counting-and-memory-sizing)
8. [Executable PyTorch Implementations](#8-executable-pytorch-implementations)
9. [Hyperparameters: What Each Knob Does](#9-hyperparameters-what-each-knob-does)
10. [Beyond Transformers](#10-beyond-transformers)
11. [Mental Model: Picking an Architecture](#11-mental-model-picking-an-architecture)

---

## 1. The Problem

### 1.1 What makes data "sequential"

Data is sequential when **order carries information**. Shuffle the rows and you destroy meaning.

| Domain | One element | Sequence | What order encodes |
|---|---|---|---|
| Weather | temp/humidity/pressure reading | hourly readings | trend, seasonality, momentum |
| Text | token | sentence | syntax, meaning, reference |
| Audio | frame of spectrogram | utterance | phonemes, prosody |
| Sensors / IoT | multi-channel reading | window of readings | drift, anomaly onset, machine state |
| Finance | OHLCV bar | price history | regime, volatility clustering |
| Images (ViT) | patch | raster-ordered patches | spatial layout |

A tabular model (random forest, MLP on flattened features) has no notion of "previous". You either hand-engineer lag features (`t-1`, `t-7`, rolling mean) or use an architecture that consumes order natively. This guide is about the latter.

### 1.2 The canonical shape

Nearly every sequence model in this guide consumes:

```
[batch, seq_len, features]
```

- `batch` — independent examples processed together (pure throughput, no semantics)
- `seq_len` (T) — how many timesteps/tokens; comes from your data or your chosen window
- `features` (d) — how many numbers describe one timestep; comes from your data (3 sensors) or your design (768-dim embedding)

And produces one of:

| Task type | Output shape | Example |
|---|---|---|
| Sequence → one value | `[batch, 1]` | predict tomorrow's temperature |
| Sequence → one label | `[batch, num_classes]` | is this machine window anomalous? |
| Sequence → sequence (aligned) | `[batch, T, out]` | label every timestep (NER, per-step forecast) |
| Sequence → sequence (generated) | `[batch, T_out, vocab]` | translation, text generation |

### 1.3 The core problem every architecture solves

> Given all information up to now (and optionally, the whole sequence), build a representation that captures what matters, at the right timescale, without forgetting or drowning.

Three tensions define the whole field:

1. **Memory** — how far back can information travel intact?
2. **Compute** — can you process timesteps in parallel, or must you crawl one at a time?
3. **Selectivity** — can the model decide *which* past moments matter for *this* prediction?

RNN → LSTM → GRU → Transformer is the history of trading these three against each other.

### 1.4 Running example used throughout

**Weather forecasting.** Input: 48 hourly readings of `[temperature, humidity, pressure]`. Output: next hour's temperature.

```
x: [batch, 48, 3]  →  model  →  y: [batch, 1]
```

We'll implement this in every architecture so you can compare directly.

---

## 2. Evolution of Sequence Models

### 2.1 Recurrent Neural Networks (RNN)

#### Mechanism

An RNN maintains a hidden state `h` and updates it once per timestep. The same weights are reused at every step.

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$$

| Symbol | Shape | Meaning |
|---|---|---|
| $x_t$ | `[d_in]` | input at timestep t |
| $h_{t-1}$ | `[d_h]` | previous hidden state |
| $h_t$ | `[d_h]` | new hidden state |
| $W_x$ | `[d_h, d_in]` | input projection (shared across all t) |
| $W_h$ | `[d_h, d_h]` | recurrent projection (shared across all t) |
| $b$ | `[d_h]` | bias |

```
──h0──►┌─────┐──h1──►┌─────┐──h2──►┌─────┐──h3──► ...
       │cell │       │cell │       │cell │
──x1──►└─────┘──x2──►└─────┘──x3──►└─────┘
      (same weights at every step — "unrolled", not copied)
```

`d_h` (hidden size) is **your design choice** — it is the model's memory capacity. `d_in` comes from your data.

#### PyTorch

```python
import torch
import torch.nn as nn

class WeatherRNN(nn.Module):
    def __init__(self, n_features=3, hidden=64, num_layers=1):
        super().__init__()
        self.rnn = nn.RNN(n_features, hidden, num_layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                  # (B, T, 3)
        out, h_n = self.rnn(x)             # out: (B, T, 64)   h_n: (num_layers, B, 64)
        last = out[:, -1, :]               # (B, 64)  -- final timestep's hidden state
        return self.head(last)             # (B, 1)

model = WeatherRNN()
x = torch.randn(32, 48, 3)                 # (B=32, T=48, features=3)
y = model(x)                               # (32, 1)
```

**Parameter count:** $d_h \cdot d_{in} + d_h \cdot d_h + d_h = 64 \cdot 3 + 64 \cdot 64 + 64 = 4{,}288$

#### Limitations

| Problem | Cause |
|---|---|
| **Vanishing gradients** | Backprop through T steps multiplies T Jacobians. With $\|W_h\| < 1$, gradient $\to 0$ exponentially. Information from t=1 cannot reach t=100. |
| **Exploding gradients** | Same mechanism with $\|W_h\| > 1$. Mitigated by gradient clipping, but fragile. |
| **Recency bias** | Each step overwrites `h` entirely via `tanh`. Later inputs dominate. |
| **No parallelism** | $h_t$ requires $h_{t-1}$. Training time is $O(T)$ sequential steps regardless of hardware. |

The vanishing gradient is the killer. It's not a tuning problem — it's structural. Which motivates gating.

---

### 2.2 Long Short-Term Memory (LSTM)

#### Core idea

Add a second state, the **cell state** $c_t$, which is updated **additively** rather than by full overwrite. Addition has gradient 1, so information can flow across many timesteps without exponential decay. This is the "constant error carousel."

Then use learned **gates** (sigmoid-valued, in [0,1]) to control what gets erased, written, and exposed.

#### Equations

$$
\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) && \text{forget gate} \\
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) && \text{input gate} \\
\tilde c_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c) && \text{candidate memory} \\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde c_t && \text{cell update (additive!)} \\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) && \text{output gate} \\
h_t &= o_t \odot \tanh(c_t) && \text{exposed state}
\end{aligned}
$$

$\odot$ is elementwise multiplication. Every gate is a full linear layer with its own weights and bias — diagrams usually hide this.

```
        c_{t-1} ──────►(×)──────────►(+)──────────► c_t
                        ▲              ▲
                       f_t         i_t ⊙ c̃_t
                        │              │
        h_{t-1} ────────┴──────────────┴────► gates ──► o_t ──► h_t
        x_t     ────────┘
```

Read it as three decisions per step: **forget** (what to drop from memory), **write** (what to add), **output** (what part of memory to expose).

#### PyTorch

```python
class WeatherLSTM(nn.Module):
    def __init__(self, n_features=3, hidden=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                        # (B, T, 3)
        out, (h_n, c_n) = self.lstm(x)           # out: (B, T, 64)
                                                 # h_n: (num_layers, B, 64)
                                                 # c_n: (num_layers, B, 64)
        return self.head(out[:, -1, :])          # (B, 1)
```

**PyTorch terminology decoded:**

| Name | Is | Shape |
|---|---|---|
| `output` | all hidden states $[h_1 \dots h_T]$ | `(B, T, hidden)` |
| `h_n` | final hidden state $h_T$ only | `(layers, B, hidden)` |
| `c_n` | final cell state $c_T$ only | `(layers, B, hidden)` |

**Parameter count:** 4 gates × $(d_h d_{in} + d_h^2 + d_h)$. PyTorch uses two bias vectors, so:

$$4(d_h d_{in} + d_h^2 + 2d_h) = 4(64 \cdot 3 + 4096 + 128) = 17{,}664 \text{ per layer}$$

**4× an RNN** for the same hidden size. That's the price of gating.

#### Limitations

- Still sequential: $O(T)$ training time, no parallelism across timesteps.
- Gates help but don't eliminate long-range decay — practical limit is roughly hundreds of steps, not tens of thousands.
- 4× parameters and 4× compute per step vs. vanilla RNN.
- Two states to carry, more memory during training (backprop through time stores all intermediate states).

---

### 2.3 Gated Recurrent Unit (GRU)

#### Core idea

Same gating insight, fewer moving parts. Merge cell and hidden state into one; merge forget and input gates into a single **update gate** that interpolates between old and new.

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) && \text{update gate} \\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) && \text{reset gate} \\
\tilde h_t &= \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h) && \text{candidate} \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde h_t && \text{interpolate}
\end{aligned}
$$

The final line is the whole idea: $z_t = 0$ means "keep the old state untouched", $z_t = 1$ means "replace it". The reset gate controls how much of the past feeds the candidate.

#### PyTorch

```python
class WeatherGRU(nn.Module):
    def __init__(self, n_features=3, hidden=64, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                # (B, T, 3)
        out, h_n = self.gru(x)           # out: (B, T, 64)   h_n: (layers, B, 64)
        return self.head(out[:, -1, :])  # (B, 1)
```

**Parameter count:** 3 gates instead of 4 → $3(d_h d_{in} + d_h^2 + 2d_h) = 13{,}248$ per layer. **~25% fewer than LSTM.**

#### LSTM vs GRU

| | LSTM | GRU |
|---|---|---|
| States | 2 ($h$, $c$) | 1 ($h$) |
| Gates | 3 (forget, input, output) | 2 (update, reset) |
| Params (d_h=64, d_in=3) | 17,664 | 13,248 |
| Long sequences | slightly better | slightly worse |
| Small data / fast training | slower | faster, less overfitting |

Empirically they're close. Default to GRU for smaller datasets and faster iteration; LSTM when sequences are long and you have data to support the extra capacity.

---

### 2.4 Bidirectional RNNs

Run two independent recurrent stacks — one left-to-right, one right-to-left — and concatenate.

```
forward:   x1 → x2 → x3 → ... → xT     (own weights, own states)
backward:  x1 ← x2 ← x3 ← ... ← xT     (own weights, own states)
                    ↓
           concat → (B, T, 2*hidden)
```

```python
self.lstm = nn.LSTM(3, 64, batch_first=True, bidirectional=True)
# out: (B, T, 128)   <- 2 × hidden
# h_n: (2*num_layers, B, 64)
self.head = nn.Linear(128, 1)   # note the doubled input dim
```

**Critical limitation:** the backward pass reads future timesteps. Valid for classification of a complete recorded sequence (sentiment, offline anomaly detection, NER). **Invalid for real-time forecasting** — you'd be leaking the future you're trying to predict.

---

### 2.5 Sequence aggregation

Once you have `(B, T, hidden)`, you must reduce it before a classifier/regressor. Options:

| Strategy | Code | Extra params | Notes |
|---|---|---|---|
| Last state | `out[:, -1, :]` | 0 | cheapest; assumes last step summarizes everything |
| Mean pool | `out.mean(1)` | 0 | robust, treats all steps equally |
| Max pool | `out.max(1).values` | 0 | picks strongest activation per feature |
| Attention pool | learned scores | `hidden` (+bias) | learns *which* steps matter |
| Concat all | `out.flatten(1)` | huge downstream layer | `T × hidden` input to head — scales badly |

**Attention pooling** — the natural bridge to transformers:

```python
class AttentionPool(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Linear(hidden, 1)          # hidden+1 params

    def forward(self, h):                          # (B, T, H)
        w = self.score(h)                          # (B, T, 1)
        w = torch.softmax(w, dim=1)                # (B, T, 1)  sums to 1 over T
        return (w * h).sum(dim=1)                  # (B, H)
```

Instead of $s = \frac{1}{T}\sum_t h_t$, learn $s = \sum_t \alpha_t h_t$ where $\alpha_t = \text{softmax}(f(h_t))$.

Note the limitation that motivates real attention: here $\alpha_t$ depends only on $h_t$ itself. It cannot say "step 12 matters *because of* what happened at step 40." That requires pairwise interaction — which is exactly what self-attention adds.

---

### 2.6 Why the industry moved to attention

| Property | RNN/LSTM/GRU | Transformer |
|---|---|---|
| Training parallelism across T | ❌ sequential | ✅ full parallel |
| Path length between distant tokens | $O(T)$ | $O(1)$ |
| Compute per layer | $O(T \cdot d^2)$ | $O(T^2 d + T d^2)$ |
| Memory per layer | $O(T d)$ | $O(T^2)$ attention matrix |
| Long-range modeling | decays | direct access |
| Scales with hardware | poorly | extremely well |

Two forces did it:

1. **Path length.** For an LSTM, information from token 1 reaching token 500 passes through 500 nonlinear transforms. In attention, token 500 reads token 1 **directly** with a single dot product. Gradient flows in one hop.

2. **Parallelism.** GPUs are throughput machines. An RNN's `for t in range(T)` leaves them idle. Attention computes all $T \times T$ interactions as one matmul. This is the real reason we have 100B+ parameter models — the architecture matches the hardware.

The trade: attention is $O(T^2)$ in sequence length. RNNs are $O(T)$. For very long sequences, RNN-style recurrence is *cheaper* — which is why state-space models (§10) are a live research area.

---

## 3. Tokenization and Embeddings

Before a transformer sees text, text must become vectors. This step is often glossed over and causes real confusion.

### 3.1 Tokenization

Splitting raw text into discrete units that map to integer IDs.

| Scheme | "unhappiness" becomes | Vocab size | Trade-off |
|---|---|---|---|
| Character | `u,n,h,a,p,...` | ~100 | tiny vocab, very long sequences |
| Word | `unhappiness` | 100k–1M+ | short sequences, huge vocab, OOV problem |
| **Subword (BPE)** | `un`, `happi`, `ness` | 30k–100k | the practical winner |

**Byte-Pair Encoding (BPE)**, used by GPT/LLaMA:

1. Start with characters as the vocabulary.
2. Count all adjacent pairs in the training corpus.
3. Merge the most frequent pair into a new token.
4. Repeat until you hit target vocab size.

Result: common words become single tokens; rare words decompose into known pieces. No out-of-vocabulary word ever — worst case it decomposes to bytes.

```python
# conceptually
text   = "the cat sat"
tokens = ["the", " cat", " sat"]       # note leading spaces are part of tokens
ids    = [464, 3797, 3332]             # (T,) integers -> vocabulary indices
```

Rule of thumb for English: **1 token ≈ 0.75 words ≈ 4 characters.**

### 3.2 Embeddings

An embedding layer is a **lookup table**: a matrix of shape `(vocab_size, d_model)` where row `i` is the learned vector for token `i`.

```python
embed = nn.Embedding(num_embeddings=50000, embedding_dim=768)
ids   = torch.tensor([[464, 3797, 3332]])   # (B=1, T=3)
vecs  = embed(ids)                          # (1, 3, 768)
```

Parameters: `50000 × 768 = 38.4M` — often the single largest layer in a small model.

### 3.3 Word2Vec: where embeddings came from

Word2Vec (2013) established that you can learn word vectors from co-occurrence alone, and the resulting geometry is meaningful.

**Skip-gram objective:** given a center word, predict its context words.

$$P(w_{context} \mid w_{center}) = \frac{\exp(v_{context} \cdot v_{center})}{\sum_{w \in V} \exp(v_w \cdot v_{center})}$$

Two matrices are learned (input vectors and output vectors); the input matrix is kept as "the embeddings."

**CBOW** is the mirror image: predict the center word from the average of its context.

The famous property:

```
vec("king") - vec("man") + vec("woman") ≈ vec("queen")
```

Semantic relationships become **linear directions** in vector space, learned purely from "words that appear in similar contexts get similar vectors."

**Critical limitation — Word2Vec embeddings are static.** `"bank"` has exactly one vector, whether it's a river bank or a financial bank. One word, one vector, always.

**This is precisely what transformers fix.** A transformer's embedding layer starts static (same lookup table), but every attention block rewrites each token's vector using its neighbors. After a few layers, `"bank"` in *"river bank"* and `"bank"` in *"bank account"* have completely different representations. That is what "contextual embedding" means, and it is the single biggest practical upgrade transformers delivered for NLP.

```
Word2Vec:      token → fixed vector                    (context-free)
Transformer:   token → vector → attention → vector'    (context-dependent)
```

### 3.4 The same idea for non-text

You need `(B, T, d_model)`. How you get there depends on modality:

| Modality | "Tokenization" | Embedding |
|---|---|---|
| Text | BPE subwords | `nn.Embedding(vocab, d_model)` |
| Time series | each timestep is already a token | `nn.Linear(n_features, d_model)` |
| Time series (patched) | chunk into windows of 16 steps | `nn.Linear(16 * n_features, d_model)` |
| Images (ViT) | split into 16×16 pixel patches | `nn.Linear(16*16*3, d_model)` or `nn.Conv2d` |
| Audio | spectrogram frames | `nn.Linear(n_mels, d_model)` |

```python
# ViT patch embedding — an image becomes a sequence
patch = nn.Conv2d(3, 768, kernel_size=16, stride=16)   # non-overlapping patches
img   = torch.randn(1, 3, 224, 224)                    # (B, C, H, W)
z     = patch(img)                                     # (1, 768, 14, 14)
z     = z.flatten(2).transpose(1, 2)                   # (1, 196, 768) = (B, T, d_model)
```

224/16 = 14, so 14×14 = **196 patches** = sequence length 196. From here, a ViT is *literally the same encoder stack* as BERT. Nothing about the transformer knows or cares that it started as an image.

### 3.5 Positional encoding

Attention is **permutation-equivariant**: shuffle the input tokens and the output set is identical, just reordered. $QK^T$ compares content, not position. So order must be injected explicitly.

$$X = \text{token embedding} + \text{positional information}$$

| Method | How | Used by | Notes |
|---|---|---|---|
| **Sinusoidal** | fixed sin/cos of varying frequency | original Transformer | no params, extrapolates to unseen lengths |
| **Learned absolute** | `nn.Parameter(max_len, d_model)` | BERT, GPT-2, ViT | simple, but hard-capped at `max_len` |
| **RoPE** (rotary) | rotate Q and K by position-dependent angle | LLaMA, most modern LLMs | encodes *relative* position, extrapolates well |
| **ALiBi** | add a linear distance penalty to scores | some long-context models | very cheap, strong extrapolation |

Sinusoidal:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

```python
def sinusoidal_pe(max_len, d_model):
    pos = torch.arange(max_len).unsqueeze(1)                    # (max_len, 1)
    i   = torch.arange(0, d_model, 2)                           # (d_model/2,)
    div = torch.exp(-math.log(10000.0) * i / d_model)           # (d_model/2,)
    pe  = torch.zeros(max_len, d_model)                         # (max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)                          # even dims
    pe[:, 1::2] = torch.cos(pos * div)                          # odd dims
    return pe                                                    # (max_len, d_model)
```

Learned (simpler, what most code uses):

```python
self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
x = self.embed(ids) + self.pos[:, :T, :]                        # (B, T, d_model)
```

**RoPE**, the modern default, doesn't add anything — it *rotates* Q and K in 2D subspaces by an angle proportional to position. Because the dot product of two rotated vectors depends only on their angle *difference*, $Q_i \cdot K_j$ automatically encodes $i - j$ — relative distance, for free, with zero parameters.

**Why this matters for time series:** if your timesteps are irregularly spaced, positional encoding is where you inject actual timestamps rather than integer indices.

---

## 4. Transformer Mechanics

### 4.1 Scaled dot-product attention

Given $X \in \mathbb{R}^{T \times d}$:

$$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Shape trace (single head):

```
X          (T, d_model)
Q = X·Wq   (T, d_k)
K = X·Wk   (T, d_k)
V = X·Wv   (T, d_v)
QKᵀ        (T, T)        ← every token scored against every token
softmax    (T, T)        ← each row sums to 1
·V         (T, d_v)      ← weighted average of value vectors
```

**Q, K, V interpretation:**

| Term | Role | Analogy |
|---|---|---|
| Query | what this position is looking for | search box |
| Key | what this position offers | document title |
| Value | information actually retrieved | document content |

**Why $\sqrt{d_k}$?** For random Q,K with unit variance, $q \cdot k$ has variance $d_k$. Without scaling, large $d_k$ pushes softmax into saturated regions where gradients vanish. Dividing by $\sqrt{d_k}$ restores unit variance.

**The one non-linear-layer step.** $W_Q, W_K, W_V, W_O$ are ordinary linear layers. What makes attention different is $QK^T$ — multiplying two *data-dependent* outputs together. A linear layer's weights are fixed after training; attention computes its mixing weights fresh on every forward pass, from the content of the input. That's the entire innovation.

### 4.2 Masking

A mask sets scores to $-\infty$ before softmax, so they become 0 after.

$$\text{scores}_{ij} = \begin{cases} \frac{Q_i K_j^T}{\sqrt{d_k}} & \text{allowed} \\ -\infty & \text{blocked}\end{cases}$$

**Causal mask** (T=5, `True` = blocked):

```
        k1    k2    k3    k4    k5
q1  [   ·   ████  ████  ████  ████ ]
q2  [   ·     ·   ████  ████  ████ ]
q3  [   ·     ·     ·   ████  ████ ]
q4  [   ·     ·     ·     ·   ████ ]
q5  [   ·     ·     ·     ·     ·  ]
```

```python
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float('-inf'))
```

| Mask type | Purpose |
|---|---|
| None | encoder — every token sees every token |
| Causal | decoder — position t sees only 1..t |
| Padding | ignore `<PAD>` tokens in variable-length batches |
| Prefix | full attention within prompt, causal after (modern decoder-only LLMs) |

**Why causal masking exists.** For next-token prediction, position 5's output is trained to predict token 6. If position 5 could attend to token 6, it would trivially copy the answer. Masking prevents this leak.

Equivalently: you *could* train by chopping a 10-token sentence into 10 separate prefix→next-token examples, feeding each through separately. That's 10 forward passes recomputing shared prefixes. The causal mask gives you all 10 predictions in **one** forward pass, mathematically identical, with the shared computation done once. **The mask is a parallelization trick, not a different learning objective.**

### 4.3 Multi-head attention

Split $d_{model}$ into `h` heads of size $d_k = d_{model}/h$, run attention independently in each, concatenate, project.

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W_O$$

```
X (T, 512)
  ├── head 1 → (T, 64)  ─┐
  ├── head 2 → (T, 64)   │
  ├── ...                ├─ concat → (T, 512) → W_O → (T, 512)
  └── head 8 → (T, 64)  ─┘
```

**Why split rather than one big head?** Each head learns a different relation type — one tracks syntactic dependencies, one tracks coreference, one tracks local adjacency. A single 512-dim attention produces one weighting pattern; 8 heads produce 8 simultaneous patterns.

**Why must $d_{model}$ be divisible by `h`?** Because $d_k = d_{model}/h$ must be an integer for the reshape `(B,T,d_model) → (B,T,h,d_k)` to work. That's the entire reason — pure tensor bookkeeping.

**Parameter count is unchanged by head count.** 8 heads of 64 or 1 head of 512 both use $4 d_{model}^2$ parameters. Heads are free — you're partitioning the same weights, not adding more.

### 4.4 The full block

Modern convention is **pre-norm** (LayerNorm before each sublayer) — it trains far more stably at depth than the original post-norm.

$$x \leftarrow x + \text{MHA}(\text{LN}(x))$$
$$x \leftarrow x + \text{FFN}(\text{LN}(x))$$

$$\text{FFN}(x) = W_2 \,\text{GELU}(W_1 x + b_1) + b_2, \qquad W_1: d \to 4d, \quad W_2: 4d \to d$$

```
        ┌──────────────────────────────┐
  x ────┤                              │
        │   LayerNorm                  │
        │       ↓                      │
        │   Multi-Head Attention       │
        │       ↓                      │
        └──►(+)◄──────── residual ─────┘
             ↓
        ┌────┴─────────────────────────┐
        │   LayerNorm                  │
        │       ↓                      │
        │   FFN (d → 4d → d)           │
        │       ↓                      │
        └──►(+)◄──────── residual ─────┘
             ↓
        (B, T, d_model)     ← shape identical to input
```

**Every sublayer preserves `(B, T, d_model)`.** That's why blocks stack trivially: `for block in blocks: x = block(x)`.

| Component | Job | If you removed it |
|---|---|---|
| Attention | mix information *across* tokens | tokens never communicate |
| FFN | transform each token *independently* | no per-token nonlinear capacity (holds ~⅔ of all params) |
| Residual | gradient highway | deep stacks won't train |
| LayerNorm | stabilize activation scale | divergence at depth |

Attention moves information sideways; the FFN thinks about it. Both are needed.

---

## 5. Transformer Taxonomy

All three variants use the **same block machinery**. They differ in exactly two binary choices:

1. Is self-attention causally masked?
2. Is there a cross-attention sublayer?

| | Encoder-only | Decoder-only | Encoder-Decoder |
|---|---|---|---|
| Self-attn mask | none | causal | enc: none / dec: causal |
| Cross-attention | no | no | yes (in decoder) |
| Sees future | yes | no | source: yes, target: no |
| Output head | pooling → classifier | `Linear(d, vocab)` per position | `Linear(d, vocab)` per position |
| Examples | BERT, RoBERTa, ViT | GPT, LLaMA, Mistral | T5, BART, Whisper |
| Best at | understanding, classification, embedding | generation | seq2seq across modalities |

### 5.1 Encoder-only (BERT, ViT)

No mask. Every token is contextualized by the entire sequence, both directions.

```
tokens/patches                (B, T)
  → embed + positional        (B, T, d_model)
  → N encoder blocks          (B, T, d_model)      full attention
  → pool ([CLS] / mean)       (B, d_model)
  → Linear                    (B, num_classes)
```

Use when the **whole input is available and you're not predicting within it**. No leak risk exists, so bidirectional context is free upside.

Applications: sentiment, NER, retrieval embeddings, ViT image classification, **time-series anomaly detection and window classification**.

Pretraining: **Masked Language Modeling** — randomly mask 15% of tokens, predict them from both-side context. This is why BERT can't generate: it was never trained to predict a *next* token.

**Pooling choices:**

```python
pooled = z[:, 0, :]      # [CLS] token — a prepended learnable token trained to summarize
pooled = z.mean(dim=1)   # mean pool — often stronger for embeddings
pooled = attn_pool(z)    # learned attention pooling
```

### 5.2 Decoder-only (GPT, LLaMA)

Causal mask everywhere, `Linear(d_model, vocab)` on every position.

```
token ids                     (B, T)
  → embed + positional        (B, T, d_model)
  → N decoder blocks          (B, T, d_model)      causal at every layer
  → LayerNorm                 (B, T, d_model)
  → Linear(d_model, vocab)    (B, T, vocab)
```

`logits[:, t, :]` is the prediction for token `t+1`. Loss is cross-entropy across all positions at once — one forward pass gives T training signals.

```python
logits = model(tokens[:, :-1])                  # (B, T-1, vocab)
loss = F.cross_entropy(
    logits.reshape(-1, vocab),                  # (B*(T-1), vocab)
    tokens[:, 1:].reshape(-1)                   # (B*(T-1),)
)
```

**Does stacking decoders make sense?** Yes. The causal mask is reapplied identically at every layer, so the no-leak guarantee holds at any depth. Depth adds refinement, not visibility. Real models stack 12–126 blocks.

**Why decoder-only won for LLMs:** one objective (next token), unlimited unlabeled training data, and the task format is universal — translation, summarization, Q&A, and code all become "continue this text."

### 5.3 Encoder-decoder (T5, Whisper)

Two stacks joined by cross-attention.

```
SOURCE                                TARGET
src ids      (B, S)                   tgt ids      (B, L)
  ↓ embed                               ↓ embed
(B, S, d)                             (B, L, d)
  ↓ N encoder blocks (no mask)          ↓ N decoder blocks:
(B, S, d) ═══ memory ═══════════►         1. causal self-attn
   computed ONCE                          2. cross-attn ← memory
                                          3. FFN
                                        ↓
                                      (B, L, d) → Linear → (B, L, vocab)
```

**Cross-attention** is the joining mechanism — identical math, different sources:

$$Q = X_{dec}W_Q \in \mathbb{R}^{L \times d_k}, \qquad K,V = M_{enc}W_{K},M_{enc}W_V \in \mathbb{R}^{S \times d_k}$$

$$\text{scores} \in \mathbb{R}^{L \times S} \quad \text{(no causal mask — the source is fully visible)}$$

Read it as: *"given what I've generated so far (Q), which parts of the source (K,V) are relevant to my next word?"*

**Why not just use a decoder-only model?** If you concatenated source+target and causal-masked everything, the source tokens would only see *previous* source tokens — needlessly crippling the input representation, since nothing is being predicted within the source. Encoder-decoder gives the source full bidirectional context while keeping the target properly masked.

(Modern decoder-only LLMs sidestep this with a **prefix mask**: full attention within the prompt, causal only for generated tokens. So the two designs have partly converged.)

Use when: input and output are **different sequences or different modalities** — translation, summarization, speech→text (Whisper), image→caption.

### 5.4 Choosing between the three

```
Are you generating a sequence?
├── NO  → Encoder-only
│         (classification, regression, embeddings, anomaly detection, ViT)
│
└── YES → Is the input a different sequence/modality from the output?
          ├── NO  → Decoder-only     (language modeling, forecasting a continuation)
          └── YES → Encoder-Decoder  (translation, ASR, captioning)
                     ...or decoder-only with a prefix mask, which is what
                        modern LLMs actually do
```

---

## 6. Autoregressive Generation

### 6.1 The loop

Training is parallel; **generation is inherently sequential** — you can't know token 6 before producing token 5.

```python
@torch.no_grad()
def generate(model, ids, max_new=50, temperature=1.0, top_k=50):
    for _ in range(max_new):
        logits = model(ids)                          # (B, T, vocab)
        logits = logits[:, -1, :] / temperature       # (B, vocab)  last position only
        if top_k:
            v, _ = torch.topk(logits, top_k)          # (B, top_k)
            logits[logits < v[:, [-1]]] = -float('inf')
        probs = torch.softmax(logits, dim=-1)         # (B, vocab)
        nxt = torch.multinomial(probs, 1)             # (B, 1)
        ids = torch.cat([ids, nxt], dim=1)            # (B, T+1)
    return ids
```

| Sampling knob | Effect |
|---|---|
| `temperature < 1` | sharper distribution, more deterministic |
| `temperature > 1` | flatter, more random |
| `top_k` | sample only from k most likely tokens |
| `top_p` (nucleus) | sample from smallest set with cumulative prob ≥ p |
| greedy (`argmax`) | fully deterministic, tends to repeat |

### 6.2 Prefill vs decode

Generation has two phases with completely different performance characteristics.

| | **Prefill** | **Decode** |
|---|---|---|
| What | process the entire prompt | generate one token |
| Tokens per pass | T (all at once) | 1 |
| Parallel? | yes, fully | no, strictly sequential |
| Bottleneck | **compute** (big matmuls) | **memory bandwidth** (weights >> work) |
| Cost | $O(T^2 d)$ once | $O(T d)$ per token, with cache |
| User sees | time-to-first-token | tokens-per-second |

This split explains real LLM serving behavior: a long prompt costs a one-off compute burst; long *generation* costs sustained memory bandwidth. Batching helps decode enormously (reuse weight loads across sequences) but barely helps prefill (already compute-saturated).

### 6.3 KV-caching

Naive generation recomputes K and V for the entire prefix at every step — $O(T^2)$ redundant work per token, $O(T^3)$ total.

Key insight: **K and V for past tokens never change.** Causal masking guarantees token 5's K/V don't depend on token 6. So cache them.

```
Step t=5 without cache:  compute K,V for tokens 1-5, attend      → 5 tokens of work
Step t=6 without cache:  compute K,V for tokens 1-6, attend      → 6 tokens of work (5 wasted)

With cache:
Step t=6:  compute K,V for token 6 only → append to cache → attend over cached 1-6
                                                             ↑ 1 token of work
```

```python
class CachedAttention(nn.Module):
    def forward(self, x, cache=None):                # x: (B, 1, d) during decode
        q = self.Wq(x)                               # (B, 1, d)
        k = self.Wk(x)                               # (B, 1, d)
        v = self.Wv(x)                               # (B, 1, d)
        if cache is not None:
            k = torch.cat([cache['k'], k], dim=1)    # (B, T_past+1, d)
            v = torch.cat([cache['v'], v], dim=1)    # (B, T_past+1, d)
        new_cache = {'k': k, 'v': v}
        # (B,1,d) @ (B,d,T) -> (B,1,T)  -- one query against all cached keys
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        out = torch.softmax(scores, -1) @ v          # (B, 1, d)
        return self.Wo(out), new_cache               # no causal mask needed:
                                                     # the cache only holds the past
```

**Note:** during cached decode you don't need a causal mask at all — the cache physically contains only past tokens.

**Cache memory cost:**

$$\text{KV cache bytes} = 2 \times L \times T \times d_{model} \times B \times \text{bytes/param}$$

(2 for K and V, L = number of layers.)

**Example — LLaMA-2-7B, batch 1, 4096 context, fp16:**

$$2 \times 32 \times 4096 \times 4096 \times 1 \times 2 = 2.1\ \text{GB}$$

For 7B weights at fp16 (14 GB), the cache adds 15% at batch 1 — and **scales linearly with batch size**. At batch 32 the cache is 67 GB, dwarfing the model. This is why KV cache compression (multi-query attention, grouped-query attention, PagedAttention) is such an active area.

| Variant | K/V heads | Cache size |
|---|---|---|
| MHA (standard) | h | baseline |
| MQA (multi-query) | 1 | ÷ h |
| GQA (grouped-query) | g (e.g. 8) | ÷ (h/g) |

LLaMA-2-70B uses GQA specifically to keep the cache tractable.

---

## 7. Parameter Counting and Memory Sizing

### 7.1 Component formulas

Let $d = d_{model}$, $f = d_{ff}$ (typically $4d$), $L$ = layers, $V$ = vocab, $h$ = heads.

| Component | Formula | Notes |
|---|---|---|
| Token embedding | $V \cdot d$ | often tied with output head |
| Positional (learned) | $T_{max} \cdot d$ | 0 for sinusoidal/RoPE |
| **Attention** $W_Q,W_K,W_V,W_O$ | $4d^2 + 4d$ | independent of `h` |
| **FFN** $W_1, W_2$ | $2df + f + d = 8d^2 + 5d$ | when $f = 4d$ |
| LayerNorm (×2 per block) | $2 \cdot 2d = 4d$ | scale + shift |
| **Per block total** | $\approx 12d^2$ | 4d² attn + 8d² ffn |
| Full model | $L \cdot 12d^2 + Vd$ | |
| Output head | $d \cdot V$ | usually *tied* to embedding (0 extra) |

**Key ratio: the FFN holds ⅔ of every block's parameters.** Attention gets the attention; the FFN does most of the parameter work.

### 7.2 Worked example — GPT-2 Small

$d = 768$, $L = 12$, $h = 12$, $V = 50257$, $T_{max} = 1024$, $f = 3072$.

| Component | Calculation | Params |
|---|---|---|
| Token embedding | 50257 × 768 | 38.6 M |
| Positional | 1024 × 768 | 0.8 M |
| Attention (per block) | 4 × 768² + 4×768 | 2.36 M |
| FFN (per block) | 2 × 768 × 3072 + 3072 + 768 | 4.72 M |
| LayerNorms (per block) | 4 × 768 | 0.003 M |
| **Per block** | | **7.08 M** |
| 12 blocks | 12 × 7.08 M | 85 M |
| Final LN | 2 × 768 | ~0 |
| **Total** | 38.6 + 0.8 + 85 | **≈ 124 M** ✓ |

Matches the published figure.

### 7.3 LSTM vs Transformer at equal width

Weather task: `d_in = 3`, hidden/`d_model` = 512.

| Model | Formula | Params |
|---|---|---|
| 1-layer LSTM | $4(512 \cdot 3 + 512^2 + 2 \cdot 512)$ | 1.06 M |
| 2-layer LSTM | + $4(512^2 + 512^2 + 2 \cdot 512)$ | 3.16 M |
| 1 Transformer block | $12 \cdot 512^2$ | 3.15 M |
| 12 Transformer blocks | $12 \cdot 12 \cdot 512^2$ | 37.7 M |

**One transformer block ≈ two LSTM layers** in parameter count. But the transformer trains in $O(1)$ sequential steps vs $O(T)$ — for T=48 that's roughly a 48× wall-clock advantage per epoch on adequate hardware, which is what actually justifies the size.

### 7.4 Memory during training

$$\text{Training memory} \approx \underbrace{4P}_{\text{fp32 weights}} + \underbrace{4P}_{\text{gradients}} + \underbrace{8P}_{\text{Adam } m, v} + \text{activations}$$

**16 bytes per parameter** before activations. A 1B-param model needs ~16 GB just for optimizer state.

Activations add $O(L \cdot B \cdot T \cdot d)$ plus the attention matrices $O(L \cdot B \cdot h \cdot T^2)$ — the $T^2$ term is what makes long context expensive, and what FlashAttention eliminates by never materializing the full matrix.

### 7.5 Model size reference

| Model | Type | L | d_model | Heads | Params | Context |
|---|---|---|---|---|---|---|
| Weather LSTM | LSTM | 2 | 64 | — | 35 K | 48 |
| Small TS Transformer | Enc | 2 | 64 | 4 | 100 K | 48 |
| BERT-base | Enc | 12 | 768 | 12 | 110 M | 512 |
| ViT-B/16 | Enc | 12 | 768 | 12 | 86 M | 196 |
| GPT-2 small | Dec | 12 | 768 | 12 | 124 M | 1024 |
| GPT-2 XL | Dec | 48 | 1600 | 25 | 1.5 B | 1024 |
| T5-base | Enc-Dec | 12+12 | 768 | 12 | 220 M | 512 |
| Whisper-large | Enc-Dec | 32+32 | 1280 | 20 | 1.55 B | 30 s audio |
| LLaMA-2-7B | Dec | 32 | 4096 | 32 | 6.7 B | 4096 |
| LLaMA-2-70B | Dec | 80 | 8192 | 64 (GQA 8) | 69 B | 4096 |

Notice the pattern: **width and depth scale together**. Doubling depth without widening underperforms; the empirical rule is roughly $d_{model} \approx 64 \cdot L$ for well-shaped models.

---

## 8. Executable PyTorch Implementations

All code below is tested and runs as-is. Every line carries its tensor shape.

### 8.1 Multi-Head Attention with causal masking

Handles self-attention, cross-attention, causal masking, and padding masks in one module.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    """Self-attention when x_kv is None; cross-attention when x_kv is provided."""
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.h    = num_heads
        self.d_k  = d_model // num_heads              # per-head dimension
        self.Wq   = nn.Linear(d_model, d_model)       # (d_model, d_model)
        self.Wk   = nn.Linear(d_model, d_model)       # (d_model, d_model)
        self.Wv   = nn.Linear(d_model, d_model)       # (d_model, d_model)
        self.Wo   = nn.Linear(d_model, d_model)       # (d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_q, x_kv=None, causal=False, key_padding_mask=None):
        # x_q:  (B, Tq, d_model)
        # x_kv: (B, Tk, d_model) or None -> self-attention
        x_kv = x_q if x_kv is None else x_kv
        B, Tq, D = x_q.shape                          # (B, Tq, d_model)
        Tk = x_kv.shape[1]                            # Tk

        # project, split into heads, move head dim forward
        q = self.Wq(x_q ).view(B, Tq, self.h, self.d_k).transpose(1, 2)  # (B, h, Tq, d_k)
        k = self.Wk(x_kv).view(B, Tk, self.h, self.d_k).transpose(1, 2)  # (B, h, Tk, d_k)
        v = self.Wv(x_kv).view(B, Tk, self.h, self.d_k).transpose(1, 2)  # (B, h, Tk, d_k)

        # scaled dot-product scores: every query against every key
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)         # (B, h, Tq, Tk)

        if causal:                                    # block attention to future positions
            cm = torch.ones(Tq, Tk, dtype=torch.bool,
                            device=x_q.device).triu(1)                    # (Tq, Tk) upper-tri
            scores = scores.masked_fill(cm, float('-inf'))                # (B, h, Tq, Tk)

        if key_padding_mask is not None:              # (B, Tk) True where PAD
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :], float('-inf'))        # (B, h, Tq, Tk)

        attn = self.drop(torch.softmax(scores, dim=-1))                   # (B, h, Tq, Tk)
        out  = attn @ v                                                    # (B, h, Tq, d_k)
        out  = out.transpose(1, 2).contiguous().view(B, Tq, D)             # (B, Tq, d_model)
        return self.Wo(out), attn                                          # (B,Tq,d_model), (B,h,Tq,Tk)
```

```python
mha = MultiHeadAttention(512, 8)
x = torch.randn(2, 10, 512)                    # (B=2, T=10, d_model=512)
out, attn = mha(x, causal=True)                # out (2, 10, 512), attn (2, 8, 10, 10)

# verify the mask: query 3 must have zero weight on keys 4+
assert attn[0, 0, 3, 4:].abs().max() == 0
assert torch.allclose(attn[0, 0, 3].sum(), torch.tensor(1.0))

# cross-attention: 4 target queries attending over 7 source keys
q, kv = torch.randn(2, 4, 512), torch.randn(2, 7, 512)
o, a = mha(q, kv)                              # o (2, 4, 512), a (2, 8, 4, 7)
```

### 8.2 Complete decoder-only transformer with LM head

```python
class DecoderBlock(nn.Module):
    """Pre-norm block: causal self-attention + FFN, both with residuals."""
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = nn.Sequential(
            nn.Linear(d_model, d_ff),          # (B, T, d_model) -> (B, T, d_ff)
            nn.GELU(),
            nn.Linear(d_ff, d_model),          # (B, T, d_ff)    -> (B, T, d_model)
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                      # (B, T, d_model)
        h, _ = self.attn(self.ln1(x), causal=True)   # (B, T, d_model)
        x = x + self.drop(h)                         # (B, T, d_model)  residual 1
        x = x + self.ffn(self.ln2(x))                # (B, T, d_model)  residual 2
        return x                                     # (B, T, d_model)  shape preserved


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=6,
                 max_len=512, dropout=0.1):
        super().__init__()
        self.tok    = nn.Embedding(vocab_size, d_model)          # (V, d_model)
        self.pos    = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.drop   = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.ln_f   = nn.LayerNorm(d_model)
        self.head   = nn.Linear(d_model, vocab_size, bias=False) # (d_model, V)
        self.head.weight = self.tok.weight       # weight tying: saves V*d params
        self.max_len = max_len
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Without this, tied embeddings default to N(0,1) and initial loss
        # explodes (~200 instead of ln(V)). GPT-2 uses std=0.02.
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape                                     # (B, T)
        assert T <= self.max_len
        x = self.tok(idx) + self.pos[:, :T, :]               # (B, T, d_model)
        x = self.drop(x)                                     # (B, T, d_model)
        for blk in self.blocks:
            x = blk(x)                                       # (B, T, d_model) each block
        x = self.ln_f(x)                                     # (B, T, d_model)
        logits = self.head(x)                                # (B, T, vocab_size)

        loss = None
        if targets is not None:                              # targets: (B, T)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),         # (B*T, vocab_size)
                targets.reshape(-1),                         # (B*T,)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_len:]                # (B, <=max_len)
            logits, _ = self(idx_cond)                       # (B, T, vocab)
            logits = logits[:, -1, :] / temperature          # (B, vocab)  last position
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')  # (B, vocab)
            probs = torch.softmax(logits, dim=-1)            # (B, vocab)
            nxt   = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx   = torch.cat([idx, nxt], dim=1)             # (B, T+1)
        return idx
```

Verified output:

```python
model = GPT(vocab_size=1000, d_model=256, num_heads=8, num_layers=6)
idx = torch.randint(0, 1000, (2, 16))                  # (2, 16)

logits, loss = model(idx[:, :-1], idx[:, 1:])          # shift by one
# logits (2, 15, 1000)   loss 6.98   <- ln(1000)=6.91, correct for untrained
# params 5,126,144

out = model.generate(torch.randint(0, 1000, (1, 4)), max_new_tokens=8, top_k=50)
# (1, 12)
```

**The training shift.** `idx[:, :-1]` is input, `idx[:, 1:]` is target — position `t` of the input predicts position `t` of the target, which is token `t+1` of the original. Combined with the causal mask, this gives 15 training signals from one forward pass with zero leakage.

**Sanity check for any LM you train:** initial loss must be ≈ `ln(vocab_size)`. If it's much higher, your initialization is broken. If much lower, you have a leak.

### 8.3 Time-series transformer (encoder-only) for the weather task

```python
class TimeSeriesTransformer(nn.Module):
    def __init__(self, n_features=3, d_model=64, num_heads=4, num_layers=2,
                 max_len=48, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)      # (B,T,3) -> (B,T,d_model)
        self.pos  = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,   # norm_first = pre-norm
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers)
        self.head    = nn.Linear(d_model, 1)

    def forward(self, x):                    # (B, T, n_features)
        T = x.shape[1]
        z = self.proj(x) + self.pos[:, :T, :]   # (B, T, d_model)
        z = self.encoder(z)                     # (B, T, d_model)
        return self.head(z.mean(dim=1))         # (B, 1)  mean pool over time

ts = TimeSeriesTransformer()
y = ts(torch.randn(32, 48, 3))               # (32, 1),  103,361 params
```

**No causal mask here** — you have the full 48-hour window in hand and are predicting *outside* it. There is no leak. Add `causal=True` only when producing a per-timestep output where step `t`'s prediction must not see step `t+1`.

### 8.4 Verified parameter comparison

```python
def count(m): return sum(p.numel() for p in m.parameters())

count(nn.RNN (3, 64, batch_first=True))   #  4,416
count(nn.GRU (3, 64, batch_first=True))   # 13,248   ~3x RNN
count(nn.LSTM(3, 64, batch_first=True))   # 17,664   ~4x RNN
count(TimeSeriesTransformer())            # 103,361  (d_model=64, 2 layers)
```

---

## 9. Hyperparameters: What Each Knob Does

### 9.1 Recurrent models

| Knob | Effect of increasing | Risk | Typical |
|---|---|---|---|
| `hidden_size` | more memory capacity per step; params grow $O(h^2)$ | overfit, slow | 64–512 |
| `num_layers` | hierarchical abstraction — layer 1 sees raw input, layer 2 sees layer 1's patterns | vanishing gradients return; ≥4 rarely helps | 1–3 |
| `bidirectional` | both-direction context, 2× params | **invalid for forecasting** | task-dependent |
| `dropout` | regularization between layers | underfit if too high | 0.1–0.3 |
| `seq_len` | longer history | quadratic-ish memory in BPTT; gradient decay | 20–200 |

### 9.2 Transformers

| Knob | Effect of increasing | Risk | Typical |
|---|---|---|---|
| `d_model` | representation capacity; params $O(d^2)$ per layer | dominates cost | 64 (TS) → 8192 (LLM) |
| `num_layers` | depth = more abstraction stages; params scale linearly | needs more data; must scale with width | 2 (TS) → 80 (LLM) |
| `num_heads` | more simultaneous relation types; **params unchanged** | too many → `d_k` too small to be expressive | 4–64, keep `d_k` ≥ 32 |
| `d_ff` | per-token capacity; ⅔ of block params | biggest memory lever | `4 × d_model` |
| `max_len` | longer context | attention memory $O(T^2)$ | 48 (TS) → 128k (LLM) |
| `dropout` | regularization | slows convergence | 0.0 (large) – 0.3 (small) |
| `warmup steps` | LR ramp; transformers diverge without it | — | 5–10% of total steps |

**Depth vs width intuition:**
- **Deeper** = more sequential refinement stages. Layer 1 finds local patterns, layer 6 finds abstract ones. Analogous to CNN depth.
- **Wider** = more information per token at every stage.
- They must scale together. A 48-layer model at `d_model=64` underperforms a 6-layer model at `d_model=512` with the same parameter budget.

**Heads are free capacity.** 8 heads of 64 and 1 head of 512 have identical parameter counts. More heads = more distinct attention patterns at no parameter cost. Only constraint: `d_k = d_model/h` shouldn't drop below ~32 or each head becomes too low-dimensional to represent anything useful.

### 9.3 Practical training defaults

| Setting | Recurrent | Transformer |
|---|---|---|
| Optimizer | Adam | AdamW (weight decay 0.1) |
| LR | 1e-3 | 3e-4 (small) / 1e-4 (large) |
| Schedule | plateau decay | **linear warmup → cosine decay** |
| Grad clipping | essential (1.0) | recommended (1.0) |
| Batch size | 32–128 | as large as memory allows |
| Normalization | — | pre-norm (`norm_first=True`) |

**Transformers essentially require LR warmup.** Early in training, attention distributions are near-uniform and gradients are unstable; a large initial LR diverges. Ramp from 0 over the first few thousand steps.

### 9.4 Time-series specific gotchas

1. **Scale your inputs.** Normalize with statistics computed on the training split only. Fitting a scaler on the full dataset leaks test information.
2. **Never shuffle before splitting.** Split chronologically: train on the past, validate on the future. Random splits give beautiful, meaningless metrics.
3. **Beware trivial baselines.** For many series, "predict the last value" is very strong. Always report your model against persistence. Beating it is the actual bar.
4. **Watch for the lag artifact.** A model that outputs `x[t]` as its prediction for `x[t+1]` looks excellent on RMSE and is worthless. Plot predictions against truth and check for a one-step shift.
5. **Multi-step forecasting.** Choose deliberately between *recursive* (feed predictions back — fast, but errors compound) and *direct* (one head per horizon — no compounding, more parameters).

---

## 10. Beyond Transformers

### 10.1 The quadratic problem

Attention costs $O(T^2 d)$ compute and $O(T^2)$ memory for the score matrix. Doubling context quadruples cost.

| Context T | Score matrix (fp16, 1 head, batch 1) |
|---|---|
| 1,024 | 2 MB |
| 8,192 | 128 MB |
| 32,768 | 2 GB |
| 128,000 | 32 GB |

Multiply by heads × layers × batch and it's immediately fatal. Every long-context technique exists to attack this term.

### 10.2 Efficiency approaches

| Approach | Idea | Complexity | Trade-off |
|---|---|---|---|
| **FlashAttention** | never materialize the $T \times T$ matrix; tile and recompute in SRAM | still $O(T^2)$ compute, $O(T)$ memory | none — strictly better, exact |
| **Sparse attention** | each token attends to a subset (local window + a few global) | $O(T\sqrt{T})$ or $O(T)$ | may miss some long-range links |
| **Linear attention** | drop softmax; reorder to $(K^TV)$ first | $O(T)$ | weaker in practice |
| **Sliding window** | fixed local window (Mistral) | $O(T \cdot w)$ | long range only via stacked layers |
| **GQA / MQA** | share K,V across heads | shrinks KV cache | slight quality loss |

FlashAttention is not an approximation — it computes exactly the same result with a better memory access pattern. It is a pure win and is now standard.

### 10.3 State-space models (S4, Mamba)

The most interesting recent development: **recurrence is back**, reformulated to train in parallel.

A continuous-time linear state space:

$$h'(t) = Ah(t) + Bx(t), \qquad y(t) = Ch(t) + Dx(t)$$

Discretized, this is a linear recurrence — which can be computed either as a recurrence (fast inference, $O(1)$ per step) **or** as a convolution (parallel training). That duality is the trick RNNs lacked.

**Mamba** adds *selectivity*: making A, B, C input-dependent, so the model can choose what to remember — the gating idea from LSTMs, but in a parallelizable form.

| | Transformer | Mamba / SSM |
|---|---|---|
| Training | parallel, $O(T^2)$ | parallel, $O(T \log T)$ |
| Inference per token | $O(T)$ with cache | $O(1)$ — constant state |
| Memory during generation | KV cache grows with T | fixed-size state |
| Long context | expensive | natural |
| Recall of specific tokens | excellent | weaker (compressed state) |

The trade-off is fundamental: a transformer keeps every token addressable (perfect recall, growing cost); an SSM compresses history into fixed state (constant cost, lossy recall). Hybrid architectures interleaving both are an active frontier.

### 10.4 Other sequence architectures worth knowing

| Architecture | Idea | Best for |
|---|---|---|
| **TCN** | dilated causal 1D convolutions; receptive field grows exponentially with depth | time series, strong and underrated baseline |
| **Informer / Autoformer** | sparse attention + seasonal decomposition | long-horizon forecasting |
| **PatchTST** | chunk the series into patches, treat as tokens (ViT for time series) | multivariate forecasting SOTA-class |
| **N-BEATS / N-HiTS** | pure MLP with basis expansion, no attention or recurrence | univariate forecasting; frequently beats transformers |
| **TFT** | LSTM + attention + variable selection | interpretable multi-horizon forecasting |

**Important honesty note:** on many standard time-series benchmarks, transformers do **not** beat simple baselines. The paper *"Are Transformers Effective for Time Series Forecasting?"* (2022) showed a single linear layer beating several transformer models. PatchTST later restored competitiveness via patching. The lesson: for time series, **always benchmark against linear models and gradient boosting before assuming a transformer is warranted**. Language is not time series — the field's intuitions don't transfer for free.

### 10.5 Current limitations of transformers

| Limitation | Detail |
|---|---|
| Quadratic scaling | context length is expensive; FlashAttention helps memory, not compute |
| No inherent order | positional encoding is bolted on; extrapolation beyond trained lengths is unreliable |
| Data hungry | needs far more data than RNNs to beat them on small datasets |
| KV cache | dominates memory at inference with large batches |
| Sequential generation | one token at a time — no parallelism at inference |
| Fixed context | information outside the window is simply invisible |
| Poor arithmetic/algorithms | struggles with tasks requiring precise multi-step computation |

---

## 11. Mental Model: Picking an Architecture

### 11.1 Decision tree

```
START: I have ordered data.

1. Is order actually informative?
   NO  → use gradient boosting / MLP on aggregate features. Stop.
   YES → continue.

2. How much data?
   < 1,000 sequences  → linear model, ARIMA, gradient boosting w/ lag features
   1k – 10k           → GRU / LSTM (transformers will overfit)
   10k – 100k         → LSTM, TCN, or small transformer — benchmark all
   > 100k             → transformer is viable

3. Sequence length?
   < 50    → anything; GRU is a strong cheap default
   50–500  → LSTM/GRU or transformer
   500–5k  → transformer w/ FlashAttention, or TCN
   > 5k    → sparse/sliding attention, SSM (Mamba), or patching

4. Am I generating a sequence?
   NO  → encoder-only (or an RNN with pooling)
   YES → is input a different sequence/modality from output?
         NO  → decoder-only
         YES → encoder-decoder (or decoder-only with prefix mask)

5. Is future information available at inference time?
   NO (real-time forecasting) → causal only. NEVER bidirectional.
   YES (offline analysis)     → bidirectional / full attention is free upside.

6. Latency constraints?
   Tight   → GRU, TCN, or a distilled small model
   Relaxed → whatever is most accurate
```

### 11.2 Quick reference by task

| Task | Recommended | Why |
|---|---|---|
| Next-hour temperature, small dataset | GRU / LSTM, or linear baseline | small data, short sequence, low latency |
| Multivariate long-horizon forecasting | PatchTST or TFT | patching handles length; benchmark vs linear |
| Sensor anomaly detection (offline) | Bi-LSTM or encoder-only transformer | full window available, no leak risk |
| Sensor anomaly detection (streaming) | GRU or causal transformer | must not see the future |
| Text classification / sentiment | Encoder-only (BERT-family) | bidirectional context, no generation |
| Text generation / chat | Decoder-only (GPT-family) | autoregressive by definition |
| Translation / summarization | Encoder-decoder, or decoder-only w/ prefix | cross-sequence mapping |
| Speech → text | Encoder-decoder (Whisper) | cross-modal |
| Image classification | Encoder-only (ViT), or a CNN | patches → sequence; CNN often better on small data |
| Image captioning | Encoder-decoder | cross-modal generation |
| Retrieval embeddings | Encoder-only + mean pooling | needs one vector per input |

### 11.3 The three questions that settle 90% of decisions

1. **Can the model see the future at inference time?**
   No → causal mask, no bidirectionality, no exceptions. This is a correctness constraint, not a tuning choice. Almost all silent time-series failures are leaks here.

2. **Am I producing one output or a sequence of outputs?**
   One output → encoder + pooling. A sequence, generated step by step → decoder with causal masking.

3. **Do I have enough data to justify attention?**
   Transformers have very weak inductive bias — they assume almost nothing and must learn structure from data. RNNs and CNNs bake in strong assumptions (recency, locality) that act as free regularization when data is scarce. **Below ~10k examples, the simpler architecture usually wins.**

### 11.4 A workflow that avoids wasted weeks

1. **Baseline first.** Persistence (`ŷ = x[t]`) for forecasting; majority class for classification. Everything must beat this.
2. **Then a linear model.** Ridge on lag features. Beats transformers on many real series.
3. **Then gradient boosting.** LightGBM on lag/rolling features. Still the pragmatic winner on tabular-ish time series.
4. **Then a GRU.** First architecture that consumes order natively.
5. **Then a transformer.** Only if steps 1–4 are exhausted and you have the data.

Ascend one rung at a time and stop the moment the added complexity stops paying. Most production time-series systems live at step 3.

### 11.5 One-paragraph summary of the whole field

Sequence models exist to build a representation of ordered data. RNNs do it with a single overwritten state and fail at long range because gradients vanish through repeated multiplication. LSTMs and GRUs fix this with gates and an additive memory path, buying hundreds of steps of range at 3–4× the parameters — but they remain strictly sequential, so training can't parallelize. Transformers discard recurrence entirely: every token reads every other token directly through one dot product, giving $O(1)$ path length and full training parallelism, at $O(T^2)$ cost. The mechanism is mostly ordinary linear layers; the single innovation is computing mixing weights from the *interaction* of two data-dependent projections ($QK^T$), which makes the weighting content-dependent rather than fixed at training time. Everything else — masking, cross-attention, encoder/decoder naming — is a choice about **what each position is allowed to look at**, and nothing more.

---

## Appendix: Shape Cheat Sheet

```
INPUT
  text        (B, T)                ← token ids
  time series (B, T, n_features)
  images      (B, C, H, W) → (B, T_patches, patch_dim)

EMBEDDING
  nn.Embedding(V, d)  : (B, T)              → (B, T, d)
  nn.Linear(feat, d)  : (B, T, feat)        → (B, T, d)
  + positional        : (B, T, d)           → (B, T, d)

ATTENTION (internals)
  Q,K,V               : (B, T, d)           → (B, h, T, d_k)
  QKᵀ / √d_k          :                     → (B, h, T, T)
  softmax @ V         :                     → (B, h, T, d_k)
  merge heads + Wo    :                     → (B, T, d)

BLOCK        (B, T, d) → (B, T, d)          ← always shape-preserving
STACK        (B, T, d) → (B, T, d)          ← N blocks, same shape

OUTPUT HEADS
  LM head        (B, T, d) → (B, T, V)      per-position next-token logits
  classification (B, T, d) → (B, d) → (B, C)  pool, then classify
  regression     (B, T, d) → (B, d) → (B, 1)  pool, then project

RECURRENT
  nn.LSTM  in (B, T, feat) → out (B, T, H), h_n (L, B, H), c_n (L, B, H)
  nn.GRU   in (B, T, feat) → out (B, T, H), h_n (L, B, H)
  bidirectional → out (B, T, 2H), h_n (2L, B, H)
```

## Appendix: Formula Reference

```
RNN         h_t = tanh(W_x x_t + W_h h_{t-1} + b)
LSTM        f,i,o = σ(Wx + Uh + b);  c_t = f⊙c_{t-1} + i⊙tanh(...);  h_t = o⊙tanh(c_t)
GRU         h_t = (1-z)⊙h_{t-1} + z⊙h̃_t
Attention   softmax(QKᵀ / √d_k) V
FFN         W_2 · GELU(W_1 x + b_1) + b_2
Block       x = x + Attn(LN(x)); x = x + FFN(LN(x))

PARAMS
  RNN       h·d_in + h² + 2h
  GRU       3(h·d_in + h² + 2h)
  LSTM      4(h·d_in + h² + 2h)
  Attention 4d² + 4d                      (independent of head count)
  FFN       8d² + 5d                      (when d_ff = 4d)
  Block     ≈ 12d²
  Model     L · 12d² + V·d

MEMORY
  Training  ≈ 16 bytes/param (fp32 + grads + Adam) + activations
  KV cache  2 · L · T · d · B · bytes_per_param
```
