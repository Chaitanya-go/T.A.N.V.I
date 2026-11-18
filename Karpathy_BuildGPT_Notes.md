# Let's Build GPT: From Scratch, In Code — Complete Notes
**Source:** Andrej Karpathy — YouTube  
**Topic:** Building a GPT language model from scratch using Python and PyTorch  
**Difficulty:** Intermediate (requires basic Python + some ML intuition)

---

## Table of Contents
1. [Big Picture — What Are We Building?](#1-big-picture)
2. [The Dataset — Tiny Shakespeare](#2-the-dataset)
3. [Tokenization](#3-tokenization)
4. [Train / Validation Split](#4-train--validation-split)
5. [Language Modelling — The Core Idea](#5-language-modelling--the-core-idea)
6. [Bigram Language Model (Baseline)](#6-bigram-language-model-baseline)
7. [The Mathematical Trick — Self-Attention](#7-the-mathematical-trick--self-attention)
8. [Scaled Dot-Product Attention](#8-scaled-dot-product-attention)
9. [Multi-Head Attention](#9-multi-head-attention)
10. [Feed-Forward Network](#10-feed-forward-network)
11. [Residual Connections](#11-residual-connections)
12. [Layer Normalization](#12-layer-normalization)
13. [Dropout](#13-dropout)
14. [The Full Transformer Block](#14-the-full-transformer-block)
15. [Scaling Up — The Full GPT](#15-scaling-up--the-full-gpt)
16. [Training Loop](#16-training-loop)
17. [Key Hyperparameters Explained](#17-key-hyperparameters-explained)
18. [GPT vs BERT — Decoder vs Encoder](#18-gpt-vs-bert--decoder-vs-encoder)
19. [Connection to GPT-2 / GPT-3](#19-connection-to-gpt-2--gpt-3)
20. [Summary of Every Key Insight](#20-summary-of-every-key-insight)

---

## 1. Big Picture

### What is a language model?
- A system that models the **probability distribution over sequences of tokens**.
- Given a sequence of characters (or words), it predicts: **what comes next?**
- GPT = **Generative Pre-trained Transformer**. The "generative" part means it generates the next token autoregressively — one token at a time.

### What are we building?
- A **character-level GPT** trained on the Tiny Shakespeare dataset.
- It learns the patterns of Shakespeare's writing and generates new Shakespeare-like text.
- The architecture is identical in principle to GPT-2 — just much smaller.

### Why character-level?
- Simpler tokenizer (each character = one token).
- No external tokenizer library needed.
- Easier to reason about for learning purposes.
- Real GPT models use **subword tokenization** (BPE), but the architecture is the same.

---

## 2. The Dataset — Tiny Shakespeare

- A single text file containing ~1 million characters of Shakespeare's works.
- Concatenated plays, all characters, all dialogue.
- Small enough to train on a laptop/Colab in minutes.
- Download: `wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`

```python
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print(f"Length of dataset: {len(text)} characters")
print(text[:250])  # preview first 250 chars
```

---

## 3. Tokenization

### What is tokenization?
- Converting raw text into integers (tokens) that a neural network can process.
- The network never sees characters — it sees numbers.

### Character-level tokenizer (what we build)
- **Vocabulary**: all unique characters in the dataset.
- Each character gets a unique integer index.

```python
# Get all unique characters
chars = sorted(list(set(text)))
vocab_size = len(chars)  # ~65 for Tiny Shakespeare

# Build encoder and decoder mappings
stoi = {ch: i for i, ch in enumerate(chars)}  # string to int
itos = {i: ch for i, ch in enumerate(chars)}  # int to string

encode = lambda s: [stoi[c] for c in s]       # encode string → list of ints
decode = lambda l: ''.join([itos[i] for i in l])  # decode list of ints → string
```

### Encode the entire dataset
```python
import torch
data = torch.tensor(encode(text), dtype=torch.long)
```

### Key insight
- This is a **lossless** tokenizer — you can perfectly reconstruct the original text.
- Real GPT tokenizers (BPE) have vocabulary sizes of 50,000–100,000 tokens.
- Larger vocabulary = fewer tokens per sentence = longer effective context.

---

## 4. Train / Validation Split

- Standard ML practice: split data so the model never trains on the test set.
- 90% training, 10% validation.

```python
n = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]
```

### Context window (block size)
- The model sees a fixed number of tokens at a time — the **context window**.
- `block_size = 8` for the initial small model (later scaled to 256).
- Important: the model processes ALL positions within a block in parallel.

```python
block_size = 8
x = train_data[:block_size]      # input: tokens 0–7
y = train_data[1:block_size+1]   # target: tokens 1–8 (shifted by 1)
```

### Why is it shifted by 1?
- At every position `t`, the model sees tokens `[0..t]` and predicts token `t+1`.
- This trains the model to predict the NEXT character, which is the core task.
- One block of 8 characters contains 8 separate training examples (one per position).

---

## 5. Language Modelling — The Core Idea

### The prediction task
- Input: sequence of tokens `[t0, t1, t2, ..., tn]`
- Output: for each position, predict the next token.
- The model is trained to **maximize the probability of the correct next token**.

### Batching
- Process multiple independent sequences in parallel for efficiency.
- `batch_size` = number of sequences processed simultaneously.

```python
batch_size = 4
block_size = 8

def get_batch(split):
    data = train_data if split == 'train' else val_data
    # Random starting positions for each sequence in the batch
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])         # (B, T)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])     # (B, T)
    return x, y
```

- `x` shape: `(batch_size, block_size)` = `(B, T)`
- `y` shape: `(batch_size, block_size)` = `(B, T)` — same shape, shifted by 1

---

## 6. Bigram Language Model (Baseline)

### What is a bigram model?
- Simplest possible language model.
- Predicts the next token based **only on the current token** — no context from earlier tokens.
- Each token independently looks up its prediction from an embedding table.

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off logits from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx shape: (B, T)
        logits = self.token_embedding_table(idx)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits  = logits.view(B*T, C)   # flatten for cross-entropy
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]           # last time step only: (B, C)
            probs  = F.softmax(logits, dim=-1)  # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)             # (B, T+1)
        return idx
```

### Cross-entropy loss
- Measures how wrong the model's probability distribution is.
- Perfect model: loss = 0. Random model (65 chars): loss ≈ `-ln(1/65)` ≈ **4.17**.
- At the start of training, loss should be close to 4.17 — confirms correct initialization.

### Training the bigram model
```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for steps in range(10000):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

### Bigram output quality
- After training, output is slightly Shakespeare-like in letter distribution.
- But terrible at actual words / sentences — it has NO memory across tokens.
- This motivates the need for attention.

---

## 7. The Mathematical Trick — Self-Attention

### The core problem with bigram
- Each token predicts independently — token at position 5 has no idea what tokens 1–4 said.
- We need tokens to **communicate** with each other.

### Naive solution: average past tokens
- Each token looks at all previous tokens and averages their values.
- This gives some context, but it's a very crude form of communication.

```python
# Slow version — explicit loop
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)

xbow = torch.zeros((B, T, C))  # bag-of-words (averaged context)
for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1]          # all tokens up to and including t
        xbow[b, t] = torch.mean(xprev, 0)
```

### Efficient version: matrix multiplication trick
- Instead of a loop, use a **lower triangular matrix** of weights.
- Multiply by the weight matrix to get weighted averages efficiently.

```python
# Version 2 — using matrix multiplication
wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)   # normalize rows to sum to 1
xbow2 = wei @ x                         # (T, T) @ (B, T, C) → (B, T, C)
```

### Version 3 — using Softmax
```python
tril = torch.tril(torch.ones(T, T))
wei  = torch.zeros((T, T))
wei  = wei.masked_fill(tril == 0, float('-inf'))  # future tokens → -inf
wei  = F.softmax(wei, dim=-1)                      # softmax makes -inf → 0
xbow3 = wei @ x
```

### Key insight: the triangular mask
- The lower triangular mask **prevents tokens from attending to future tokens**.
- This is called **causal** or **autoregressive** masking.
- It's essential for language generation — at inference time, future tokens don't exist yet.
- BERT (encoder-only) does NOT use this mask — it can attend in both directions.

---

## 8. Scaled Dot-Product Attention

### Why "self-attention"?
- Every token produces three vectors: **Query (Q)**, **Key (K)**, **Value (V)**.
- **Query**: "What am I looking for?"
- **Key**: "What do I contain / offer?"
- **Value**: "What information do I actually pass along?"
- Attention score = how much a query matches a key.

### Single-head attention implementation
```python
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Register as buffer (not a parameter — doesn't get trained)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Compute attention scores
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        # Weighted aggregation of values
        v   = self.value(x)  # (B, T, head_size)
        out = wei @ v        # (B, T, head_size)
        return out
```

### The scaling factor — why divide by `sqrt(head_size)`?
- Without scaling, dot products grow large when `head_size` is large.
- Large values → softmax becomes very peaked (near one-hot) → gradients vanish.
- Dividing by `sqrt(d_k)` keeps variance controlled at initialization.
- This is from the original "Attention Is All You Need" paper (Vaswani et al., 2017).

### Attention is a communication mechanism
- Tokens "vote" on how much to attend to each other.
- The weights (after softmax) sum to 1 — they form a probability distribution.
- Each token aggregates information from other tokens weighted by relevance.
- There is **no notion of space** in attention — it's purely data-dependent routing.
- Positional encoding is needed separately to give the model positional awareness.

### Cross-attention vs Self-attention
- **Self-attention**: Q, K, V all come from the same sequence (what we implement).
- **Cross-attention**: Q comes from one sequence, K and V come from another (used in encoder-decoder architectures like the original Transformer for translation).

---

## 9. Multi-Head Attention

### Why multiple heads?
- A single attention head can only learn one "type" of relationship between tokens.
- Multiple heads learn different relationships in parallel (e.g., one head for syntax, one for semantics).
- Their outputs are concatenated, giving a richer representation.

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # concat along channel dim
        out = self.dropout(self.proj(out))  # project back to n_embd
        return out
```

### Key formula
- If `n_embd = 32` and `num_heads = 4`, then `head_size = 32 / 4 = 8`.
- Each head operates on an 8-dimensional subspace.
- Total computation is the same as one big head — just split up.

---

## 10. Feed-Forward Network

### What does it do?
- After attention (tokens communicate), each token independently processes its updated representation.
- This is where the model "thinks" about what it gathered from other tokens.
- It's a simple MLP applied independently to each token position.

```python
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # expand by 4x (from the paper)
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),  # project back
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
```

### Why 4x expansion?
- The original Transformer paper uses an inner dimension of 4 × model dimension.
- Gives the network extra "thinking capacity" in the intermediate layer.
- This is a convention, not a hard requirement.

### Attention vs Feed-Forward
- **Attention** = communication (tokens talk to each other).
- **Feed-Forward** = computation (each token thinks independently).
- Both are essential. Attention without FFN = tokens share info but can't process it.

---

## 11. Residual Connections

### The problem they solve
- Deep networks suffer from **vanishing gradients** — gradients shrink exponentially through layers.
- Residual (skip) connections let gradients flow directly from output to input.

### Implementation
```python
# Instead of: x = layer(x)
# Use:        x = x + layer(x)
```

### Why this works
- The network learns the **residual** (difference) rather than the full transformation.
- Gradient highway: gradients flow directly back through the `+` operation unchanged.
- Introduced by He et al. (2016) in ResNet — now standard in all deep architectures.

### In the Transformer block
```python
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # attention with residual
        x = x + self.ffwd(self.ln2(x))  # feed-forward with residual
        return x
```

---

## 12. Layer Normalization

### What does it do?
- Normalizes the activations **across the feature dimension** (not the batch dimension).
- Keeps activations well-scaled throughout training — prevents exploding/vanishing values.

### BatchNorm vs LayerNorm
- **BatchNorm**: normalizes across the batch dimension. Problematic for variable-length sequences and small batches.
- **LayerNorm**: normalizes across the feature dimension for each token independently. Works better for NLP.

```python
nn.LayerNorm(n_embd)
# For each token independently:
# output = (x - mean(x)) / std(x) * gamma + beta
# gamma and beta are learned parameters
```

### Pre-norm vs Post-norm
- Original Transformer paper uses **post-norm**: LayerNorm after attention.
- Modern practice (including GPT-2) uses **pre-norm**: LayerNorm before attention.
- Pre-norm is more stable and easier to train.
- Karpathy uses pre-norm in this video.

---

## 13. Dropout

### What is it?
- During training, randomly **zeroes out** a fraction of activations.
- The fraction is the dropout probability (e.g., `dropout=0.2` means 20% are zeroed).
- At inference, all neurons are active (no dropout applied).

### Why does it help?
- Forces the network to not rely on any single path — learns redundant representations.
- Acts as **ensemble training**: each forward pass trains a slightly different network.
- Prevents overfitting on small datasets.

```python
self.dropout = nn.Dropout(p=0.2)
```

### When to use it
- After attention weights (before applying to values).
- After the feed-forward layer.
- After the final projection in multi-head attention.
- NOT inside LayerNorm or Embedding layers.

---

## 14. The Full Transformer Block

Each Transformer block = **LayerNorm → Attention → Residual → LayerNorm → FFN → Residual**

```
Input x
   │
   ├──────────────────────────────┐
   │                              │
   ▼                              │
LayerNorm                         │ (residual)
   │                              │
   ▼                              │
Multi-Head Attention              │
   │                              │
   └──── + ───────────────────────┘
              │
              ├──────────────────────────┐
              │                          │
              ▼                          │
          LayerNorm                      │ (residual)
              │                          │
              ▼                          │
          Feed-Forward                   │
              │                          │
              └──── + ────────────────────┘
                          │
                          ▼
                       Output x
```

Stack N of these blocks for the full model.

---

## 15. Scaling Up — The Full GPT

### Complete GPT model
```python
class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f   = nn.LayerNorm(n_embd)  # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # language model head

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)              # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
        x = tok_emb + pos_emb    # (B, T, n_embd) — add positional info
        x = self.blocks(x)       # apply transformer blocks
        x = self.ln_f(x)         # final layer norm
        logits = self.lm_head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits  = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]           # crop to block_size
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]                  # last time step: (B, C)
            probs  = F.softmax(logits, dim=-1)         # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)             # (B, T+1)
        return idx
```

### Two kinds of embeddings
1. **Token embedding**: maps each token ID to a learned vector. Encodes *what* the token is.
2. **Positional embedding**: maps each position (0, 1, 2, ...) to a learned vector. Encodes *where* the token is.
3. They are **added together** — not concatenated.

### Why learnable positional embeddings?
- Attention has no built-in notion of order — "the cat sat" and "sat cat the" look the same without positional info.
- Adding positional embeddings gives the model position awareness.
- Original Transformer used sinusoidal (fixed) positional encodings.
- GPT-2 uses learned positional embeddings (what Karpathy implements here).

---

## 16. Training Loop

```python
# Hyperparameters
batch_size  = 64
block_size  = 256
max_iters   = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters  = 200
n_embd  = 384
n_head  = 6
n_layer = 6
dropout = 0.2

# Model
model = GPTLanguageModel()
model = model.to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# Estimate loss over many batches (smoother estimate)
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# Training loop
for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
```

### Key training details
- `optimizer.zero_grad(set_to_none=True)` — slightly more efficient than setting to zero.
- `@torch.no_grad()` on eval function — disables gradient tracking for speed.
- `model.eval()` / `model.train()` — toggles dropout behavior.
- `AdamW` — Adam optimizer with weight decay. Better than vanilla SGD for transformers.

---

## 17. Key Hyperparameters Explained

| Hyperparameter | Small Model | Scaled Model | What It Controls |
|---|---|---|---|
| `batch_size` | 32 | 64 | Sequences processed in parallel per step |
| `block_size` | 8 | 256 | Context window — how many tokens the model can see |
| `n_embd` | 32 | 384 | Embedding dimension — richness of token representation |
| `n_head` | 4 | 6 | Number of attention heads |
| `n_layer` | 3 | 6 | Number of Transformer blocks stacked |
| `dropout` | 0.0 | 0.2 | Regularization — 0 for small models, 0.2 for larger |
| `learning_rate` | 1e-3 | 3e-4 | Step size for parameter updates |
| `max_iters` | 10000 | 5000 | Total training steps |

### Rule of thumb
- Larger `n_embd` and `n_layer` = more model capacity, slower training.
- Larger `block_size` = longer context, quadratic memory cost in attention.
- Larger `batch_size` = smoother gradients, more VRAM needed.

---

## 18. GPT vs BERT — Decoder vs Encoder

### GPT (Decoder-only)
- Uses **causal masking** — tokens can only attend to past tokens.
- Trained with next-token prediction (autoregressive).
- Good for text generation.
- What we build in this video.

### BERT (Encoder-only)
- **No causal masking** — tokens attend to all other tokens (bidirectional).
- Trained with masked language modelling (predict randomly masked tokens).
- Good for classification, question answering, named entity recognition.
- Cannot generate text autoregressively.

### Original Transformer (Encoder + Decoder)
- Used for sequence-to-sequence tasks (translation, summarization).
- Encoder: reads the source sequence (bidirectional attention).
- Decoder: generates the target sequence (causal attention + cross-attention to encoder).

### Key architectural difference
- Remove the triangular mask → encoder (BERT-style).
- Keep the triangular mask → decoder (GPT-style).
- That one line of code is the entire difference.

---

## 19. Connection to GPT-2 / GPT-3

### GPT-2 (OpenAI, 2019)
- 1.5 billion parameters (largest version).
- 48 Transformer layers, `n_embd=1600`, `n_head=25`.
- Context window: 1024 tokens.
- Uses **BPE tokenizer** (50,257 vocab size).
- Trained on WebText (~40GB of internet text).
- Architecture is almost identical to what Karpathy builds — just much bigger.

### GPT-3 (OpenAI, 2020)
- 175 billion parameters.
- 96 layers, `n_embd=12288`, `n_head=96`.
- Context window: 2048 tokens.
- Same architecture scaled further.

### The insight
- The architecture Karpathy builds in ~200 lines of PyTorch is the **same fundamental design** as GPT-2 and GPT-3.
- The difference is scale — more data, more parameters, more compute.
- This is why understanding the small version gives you real understanding of the large ones.

### What GPT-2 adds over this implementation
- Byte-Pair Encoding (BPE) tokenizer instead of character-level.
- More careful weight initialization (scaling by `1/sqrt(n_layer)`).
- Larger context window.
- Trained on much more data.

---

## 20. Summary of Every Key Insight

### Conceptual Insights

1. **Language modelling = next-token prediction.** Everything else is scaffolding around this one idea.

2. **Tokens need to communicate.** The bigram model fails because tokens are isolated. Attention solves this.

3. **Attention is data-dependent routing.** The weights are not fixed — they are computed from the input itself. This is what makes it powerful.

4. **Q/K/V decomposition.** Query asks "what do I want?", Key broadcasts "what I have", Value carries "what I'll give". Dot product of Q and K decides *how much* each V contributes.

5. **Causal masking is the difference between GPT and BERT.** One line of code. Huge architectural consequence.

6. **Attention is communication, FFN is computation.** Both are needed. They alternate in every Transformer block.

7. **Residual connections are a gradient highway.** They let the model learn small corrections rather than full transformations. Critical for training deep networks.

8. **Pre-norm is more stable than post-norm.** Modern practice applies LayerNorm before (not after) each sub-layer.

9. **Positional embeddings are necessary.** Attention is permutation-invariant — it doesn't know word order without positional information added explicitly.

10. **Scaling just works.** The same architecture at 10,000× the size gives GPT-3. No clever new ideas — just more data and compute.

### Engineering Insights

11. **Verify loss at initialization.** For 65 characters, expected loss ≈ 4.17. If it's wildly different, something is wrong before training even starts.

12. **`set_to_none=True` in zero_grad.** Slightly more memory-efficient than zeroing gradients.

13. **Estimate loss over many batches.** A single batch loss is noisy. Average over 200 batches for a reliable estimate.

14. **`model.eval()` disables dropout.** Always switch modes between training and evaluation.

15. **Crop context to `block_size` during generation.** The positional embedding table only has entries for positions 0 to `block_size-1`. Feeding longer sequences would crash.

16. **`register_buffer` for the triangular mask.** It's not a learnable parameter, but it should move to the correct device (CPU/GPU) with the model. `register_buffer` handles this automatically.

17. **The 4× expansion in FFN is from the paper.** Not a magic number — a convention that has been retained.

18. **Divide attention scores by `sqrt(head_size)`.** Without this, large head sizes produce peaked softmax distributions and vanishing gradients.

19. **Multi-head attention = run attention in parallel subspaces.** Same total compute, richer representations. Each head specializes in different relationship types.

20. **AdamW over SGD for transformers.** AdamW (Adam with proper weight decay) converges faster and more reliably for deep networks.

---

## Quick Reference — Tensor Shapes

| Variable | Shape | Meaning |
|---|---|---|
| `idx` | `(B, T)` | Input token indices |
| `tok_emb` | `(B, T, C)` | Token embeddings |
| `pos_emb` | `(T, C)` | Positional embeddings |
| `x` | `(B, T, C)` | Token + positional embeddings |
| `q, k, v` | `(B, T, head_size)` | Query, Key, Value vectors |
| `wei` | `(B, T, T)` | Attention weights (after softmax) |
| `out` (one head) | `(B, T, head_size)` | Head output |
| `out` (multi-head) | `(B, T, C)` | Concatenated heads |
| `logits` | `(B, T, vocab_size)` | Raw predictions |
| `loss` | `scalar` | Cross-entropy loss |

**Legend:** B = batch size, T = sequence length (block_size), C = n_embd, head_size = n_embd / n_head

---

## Glossary

| Term | Meaning |
|---|---|
| **Token** | The basic unit of text (character or subword) |
| **Logits** | Raw unnormalized scores before softmax |
| **Softmax** | Converts logits to probabilities (sum to 1) |
| **Autoregressive** | Generating one token at a time, each conditioned on previous |
| **Causal masking** | Preventing tokens from attending to future positions |
| **BPE** | Byte-Pair Encoding — subword tokenization used in GPT-2/3 |
| **RAG** | Retrieval-Augmented Generation — not covered in this video |
| **Fine-tuning** | Training a pre-trained model on a new, specific task |
| **RLHF** | Reinforcement Learning from Human Feedback — how ChatGPT is trained |
| **Perplexity** | `exp(loss)` — alternative metric for language model quality |
| **AVX2** | CPU instruction set for fast numerical computation |

---

*Notes compiled from Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" (YouTube, 2023). All code examples are Python/PyTorch. This document covers every concept, code section, and insight taught in the video.*
