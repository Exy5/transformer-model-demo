# Architecture Documentation — Mini Transformer LLM Demo

## Project Purpose and Goals

This project is a from-scratch, minimal GPT-style language model written in pure PyTorch. Its purpose is **educational**: every design choice prioritises readability and conceptual clarity over performance, scalability, or production suitability. The model trains on the Tiny Shakespeare corpus and generates Shakespearean-sounding text one character at a time.

Key goals:
- Demonstrate every component of the transformer decoder architecture in isolation
- Keep the total codebase small enough to read in one sitting
- Produce working, runnable code that generates coherent (if stylistically limited) output

---

## Module Breakdown

### `config.py`
Central hyperparameter file. Imported by every other module — no magic numbers scattered through the codebase. Defines two groups of settings:

| Constant | Value | Purpose |
|---|---|---|
| `BLOCK_SIZE` | 128 | Context window length (max tokens the model sees at once) |
| `N_EMBD` | 64 | Embedding dimension |
| `N_HEAD` | 4 | Number of attention heads per block |
| `N_LAYER` | 2 | Number of stacked transformer blocks |
| `DROPOUT` | 0.1 | Dropout rate during training |
| `BATCH_SIZE` | 32 | Training batch size |
| `LEARNING_RATE` | 3e-4 | AdamW learning rate |
| `MAX_ITERS` | 5000 | Total training iterations |
| `EVAL_INTERVAL` | 500 | Steps between loss evaluations |
| `EVAL_ITERS` | 200 | Batches averaged per loss estimate |
| `DATA_PATH` | `data/shakespeare.txt` | Training corpus path |
| `MODEL_PATH` | `checkpoints/model.pt` | Saved checkpoint path |

### `tokenizer.py` — `CharTokenizer`
Character-level tokenizer. Scans all unique characters in the training text, sorts them deterministically, and assigns each a sequential integer index. Provides `encode` (str → list[int]), `decode` (list[int] → str), `save` (write char list to file), and `load` (reconstruct mappings from file). The vocabulary is corpus-specific — a model trained on Shakespeare will not recognise characters outside that corpus.

### `model.py` — Five classes
Contains the entire transformer architecture. See the component hierarchy section below.

### `train.py`
Orchestrates the full training pipeline:
1. Downloads Shakespeare corpus from Karpathy's char-rnn repo if absent
2. Builds `CharTokenizer` vocabulary from full corpus
3. Encodes corpus to a `torch.long` tensor
4. Splits 90% train / 10% validation (no shuffling — sequential split)
5. Instantiates `GPTModel` and `AdamW` optimizer
6. Runs the training loop with periodic loss evaluation
7. Saves `checkpoints/model.pt` (state dict + vocab_size) and `checkpoints/vocab.txt`
8. Generates a 200-character sample at the end as a sanity check

### `chat.py`
CLI inference interface. Loads checkpoint + vocab, then enters an interactive loop: reads a text prompt from stdin, encodes it, calls `model.generate()`, strips the prompt from the output, and prints the continuation. Supports `/temp <value>` (clamps to 0.1–2.0) and `/quit` commands.

---

## Transformer Architecture — Component Hierarchy

```
GPTModel
├── token_embedding      nn.Embedding(vocab_size, 64)      — char ID → dense vector
├── position_embedding   nn.Embedding(128, 64)             — position index → dense vector
├── blocks               nn.Sequential of N_LAYER=2 blocks
│   └── TransformerBlock (×2)
│       ├── ln1          nn.LayerNorm(64)                  — pre-attention norm
│       ├── attention    MultiHeadAttention(4 heads, 16 head_size)
│       │   ├── heads    nn.ModuleList of 4 × Head(16)
│       │   │   ├── query    nn.Linear(64→16, bias=False)
│       │   │   ├── key      nn.Linear(64→16, bias=False)
│       │   │   ├── value    nn.Linear(64→16, bias=False)
│       │   │   └── tril     causal mask buffer (128×128)
│       │   ├── proj     nn.Linear(64→64)                  — concat heads → N_EMBD
│       │   └── dropout
│       ├── ln2          nn.LayerNorm(64)                  — pre-feedforward norm
│       └── feed_forward FeedForward
│           └── net      Sequential: Linear(64→256) → ReLU → Linear(256→64) → Dropout
├── ln_final             nn.LayerNorm(64)
└── lm_head              nn.Linear(64→vocab_size)          — logits over vocabulary
```

**Parameter count estimate (65-char vocabulary):**
- Token embedding: 65 × 64 = 4,160
- Position embedding: 128 × 64 = 8,192
- Per TransformerBlock: Q/K/V (3 × 64×16) + proj (64×64) + FFN (64×256 + 256×64) + LayerNorm biases ≈ 24,832
- 2 blocks: ~49,664
- lm_head: 64 × 65 = 4,160
- Total: ~66,000–100,000 depending on bias terms

---

## Data Flow

### Training

```
shakespeare.txt
    │
    ▼
CharTokenizer.build_vocab(text)          — scans unique chars, builds bidirectional map
    │
    ▼
CharTokenizer.encode(text) → tensor      — full corpus as torch.long, shape (N,)
    │
    ├── train_data = tensor[:90%]
    └── val_data   = tensor[90%:]
         │
         ▼ (each training step)
get_batch(train_data)
    → x: (32, 128)  — 32 random windows of 128 chars
    → y: (32, 128)  — x shifted right by 1 (next-char targets)
         │
         ▼
GPTModel.forward(x, y)
    1. token_embedding(x)              (32, 128, 64)
    2. + position_embedding([0..127])  (32, 128, 64)
    3. TransformerBlock × 2            (32, 128, 64)
       a. LayerNorm → MultiHeadAttention → residual add
       b. LayerNorm → FeedForward → residual add
    4. ln_final                        (32, 128, 64)
    5. lm_head                         (32, 128, 65)  ← logits
    6. cross_entropy(logits, y)        scalar loss
         │
         ▼
loss.backward() → optimizer.step()      — update all weights
```

### Inference (chat.py)

```
prompt string
    │
    ▼
CharTokenizer.encode(prompt) → idx: (1, T)
    │
    ▼  (loop max_new_tokens times)
GPTModel.generate(idx, max_new_tokens, temperature)
    │
    ├── crop idx to last BLOCK_SIZE tokens
    ├── forward pass → logits (1, T, vocab_size)
    ├── slice last position → logits (1, vocab_size)
    ├── divide by temperature
    ├── softmax → probabilities
    ├── torch.multinomial → idx_next (1, 1)
    └── cat(idx, idx_next) → idx (1, T+1)
         │
         ▼
CharTokenizer.decode(idx[0]) → full string
    │
    ▼
strip prompt prefix → response string
```

**Attention internals (per Head):**
```
x (B, T, 64)
  → Q = x @ W_q   (B, T, 16)
  → K = x @ W_k   (B, T, 16)
  → V = x @ W_v   (B, T, 16)
  → scores = Q @ K^T / sqrt(16)         (B, T, T)
  → scores.masked_fill(future==-inf)    causal mask
  → weights = softmax(scores)           (B, T, T)
  → out = weights @ V                   (B, T, 16)
```
Four heads run independently; their outputs are concatenated to (B, T, 64), then projected back to (B, T, 64) via `proj`.

---

## Key Design Decisions and Tradeoffs

**Decoder-only (causal) transformer.** The causal mask (`tril`) prevents any position from attending to future positions. This is the GPT variant, suited for autoregressive text generation. An encoder-only (BERT-style) model would remove the mask and allow bidirectional attention, but cannot generate text autoregressively.

**Character-level tokenization.** Simplest possible vocabulary — every unique character gets one ID. Advantages: no external tokenizer library, trivially understandable, zero out-of-vocabulary issues. Disadvantages: longer sequences for the same text compared to subword tokenization (BPE/WordPiece), and the model must learn to compose words from individual characters, which is harder.

**Pre-LayerNorm (Pre-LN).** `LayerNorm` is applied before each sub-layer (`ln1`, `ln2`), not after — this is the GPT-2+ convention. Pre-LN training is more stable than Post-LN (the original "Attention Is All You Need" formulation) because gradients flow more cleanly through the residual path.

**Residual connections.** `x = x + sublayer(x)` pattern in `TransformerBlock.forward`. This allows gradients to bypass layers entirely during backprop, which is critical for training deeper networks even at only 2 layers here.

**Learned positional embeddings.** A simple `nn.Embedding(BLOCK_SIZE, N_EMBD)` table rather than fixed sinusoidal encodings. Easier to implement; the tradeoff is that the model cannot generalise beyond `BLOCK_SIZE=128` characters (sinusoidal encodings can extrapolate).

**Head size derived from N_EMBD / N_HEAD.** Each of the 4 heads gets 16 dimensions (64/4). This keeps total attention capacity equal to embedding dimension.

**No weight tying.** Token embedding and `lm_head` weights are not tied (unlike GPT-2). Weight tying reduces parameter count and can improve perplexity but adds a subtle implementation detail that would obscure the educational clarity.

**CPU-only.** No `.to(device)` calls, no CUDA detection. Intentionally simple — training 5000 steps on this small model completes in a reasonable time on CPU.

**AdamW optimizer.** Standard choice for transformers. `optimizer.zero_grad(set_to_none=True)` sets gradients to `None` instead of zeroing them, which is a minor memory and performance optimisation.

**90/10 train/val split.** Sequential (not shuffled), which is standard for language modelling — you want to avoid data leakage where the same text appears in both splits just at different offsets.

---

## How to Train and Run

### Prerequisites
```bash
pip install torch
```

### Train
```bash
python train.py
```
- Auto-downloads `data/shakespeare.txt` (~1MB) on first run
- Trains for 5000 iterations (~minutes on modern CPU)
- Prints loss every 500 steps; expect train loss to drop from ~4.0 to ~1.5–1.8
- Saves `checkpoints/model.pt` and `checkpoints/vocab.txt`
- Prints a 200-character sample at the end

### Chat (requires trained model)
```bash
python chat.py
```
- Type any text prompt; the model will continue it in a Shakespearean style
- `/temp 0.5` — lower temperature, more deterministic output
- `/temp 1.2` — higher temperature, more varied/chaotic output
- `/quit` — exit

### Experiment with config
Edit `config.py` before running `train.py`:
- Increase `N_LAYER` / `N_EMBD` / `N_HEAD` for a more capable (but slower) model
- Increase `MAX_ITERS` for more training
- Change `DATA_PATH` to train on different text (requires re-running `train.py` to rebuild vocab)

---

## Notes

### Inconsistencies

1. **Hardcoded constants in `train.py` print statements.** `train.py` lines 129–130 print hardcoded `4` and `64` for attention heads and embedding dim instead of using `N_HEAD` and `N_EMBD` from config. If config values are changed for experimentation, the printed summary will be incorrect.

2. **`chat.py` hardcodes vocab path.** `tokenizer.load("checkpoints/vocab.txt")` uses a relative path literal rather than a constant from `config.py`. If `MODEL_PATH` is changed in config, the vocab path must be updated separately and manually kept in sync. `train.py` has the same hardcoded relative path at line 170.

3. **No device handling.** All tensors stay on CPU. If a user has a GPU and installs a CUDA-enabled PyTorch, the model will still run on CPU. This is fine for the project's intent but worth noting if the model is scaled up.

4. **`generate_response` strips prompt by character length.** `full_text[len(prompt):]` works correctly for this tokenizer (1 char = 1 token), but this assumption is baked into `chat.py` and would silently break if the tokenizer were ever swapped for a subword tokenizer.

### Concerns

5. **No unknown-character handling in `CharTokenizer.encode`.** If `chat.py` receives a prompt containing a character not in the training vocabulary (e.g. an emoji, or a character from a different language), `encode` will raise a bare `KeyError`. There is no graceful error message.

6. **Autoregressive generation is not streamed.** `chat.py` calls `model.generate()` for all `max_tokens=300` characters before printing anything. For a larger model or longer generation, the user sees no output until generation completes. Streaming would improve perceived responsiveness.

7. **`torch.load(..., weights_only=True)` is correct** (avoids arbitrary code execution from untrusted checkpoints) but only works on PyTorch >= 2.0. An older install would require removing that argument.

### Suggestions

8. **Add a `--prompt` CLI argument to `chat.py`** so the model can be used non-interactively (e.g. in scripts or tests: `python chat.py --prompt "To be"`).

9. **Consider a `generate.py` script** separate from the chat loop for batch generation or sampling, to keep `chat.py` focused on the interactive UX.

10. **Seed for reproducibility.** Neither `train.py` nor `chat.py` sets `torch.manual_seed`. Adding a seed (or an optional `--seed` argument) would make training runs reproducible for debugging and comparison.

11. **The model is a strong baseline for adding features** such as: nucleus (top-p) sampling, repetition penalty, beam search — all without changing the core architecture.
