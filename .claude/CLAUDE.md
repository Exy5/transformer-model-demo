# Mini Transformer LLM Demo

## Purpose
Educational demonstration project — a tiny GPT-like language model built from scratch to learn the transformer architecture step-by-step. Not a production system; clarity over performance.

## Tech Stack
- **Language:** Python 3.14
- **Framework:** PyTorch (CPU-only, no CUDA setup)
- **Tokenization:** Character-level (`CharTokenizer`)
- **Training data:** Tiny Shakespeare (~1MB, auto-downloaded from Karpathy's char-rnn repo)

## Project Structure
```
config.py       # All hyperparameters in one place (single source of truth)
tokenizer.py    # CharTokenizer: build vocab, encode, decode, save, load
model.py        # Full transformer: Head, MultiHeadAttention, FeedForward, TransformerBlock, GPTModel
train.py        # Data download, train/val split, training loop, checkpoint save
chat.py         # Interactive CLI: load checkpoint, prompt → generate → print
checkpoints/    # model.pt + vocab.txt (created at training time)
data/           # shakespeare.txt (downloaded at training time)
```

## Model Size (default config)
- ~100K parameters
- 2 transformer decoder layers (`N_LAYER=2`)
- 4 attention heads (`N_HEAD=4`), head size = 16 (64 / 4)
- 64-dim embeddings (`N_EMBD=64`)
- 128-token context window (`BLOCK_SIZE=128`)
- Vocabulary: ~65 unique characters (all chars in Shakespeare corpus)

## Key Workflows
- **Train:** `python train.py` — downloads data, trains for 5000 steps, saves `checkpoints/model.pt` and `checkpoints/vocab.txt`
- **Chat:** `python chat.py` — loads checkpoint, interactive prompt loop; `/temp <val>` adjusts temperature (0.1–2.0), `/quit` exits
- **Config:** edit `config.py` before training to change model size or training duration

## Checkpoints
`model.pt` stores `model_state_dict` + `vocab_size`. `vocab.txt` stores the raw character list (one string, index = position). Both must be present for `chat.py` to work.

## Conventions
- Code comments explain transformer concepts for learning purposes — preserve this style
- Conventional commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`
- `/review` and `/document` output is committed to the repo

## User Context
- Intermediate Python/ML knowledge
- Goal: learn transformer architecture hands-on

## Detailed Docs
See `.claude/docs/architecture.md` for full architecture walkthrough, data flow, and design notes.
