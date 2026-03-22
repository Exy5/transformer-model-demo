"""
Training Script

This script handles:
1. Downloading the Shakespeare training data
2. Preparing training/validation splits
3. Running the training loop
4. Saving the trained model

THE TRAINING LOOP — How the model learns:
    1. Grab a random batch of text chunks from the training data
    2. For each chunk, the model tries to predict the next character at every position
    3. Compare predictions to actual next characters (cross-entropy loss)
    4. Compute gradients (backpropagation) — how each weight contributed to the error
    5. Update weights slightly in the direction that reduces the error (Adam optimizer)
    6. Repeat thousands of times

The loss starts high (~4.0 for 65 characters = -ln(1/65)) and drops as the model
learns patterns in Shakespeare's text.
"""

import os
import urllib.request

import torch

from config import (
    BATCH_SIZE, BLOCK_SIZE, DATA_PATH, EVAL_INTERVAL, EVAL_ITERS,
    LEARNING_RATE, MAX_ITERS, MODEL_PATH, SEED,
)
from model import GPTModel
from tokenizer import CharTokenizer

# Shakespeare text hosted by Karpathy (author of the original char-RNN and nanoGPT)
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_data():
    """Download the Shakespeare dataset if not already present."""
    if os.path.exists(DATA_PATH):
        print(f"Data already exists at {DATA_PATH}")
        return
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    print(f"Downloading Shakespeare dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"Saved to {DATA_PATH}")


def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a random batch of training examples.

    Each example is a chunk of text (length BLOCK_SIZE) and its corresponding
    targets (the same chunk shifted by 1 position).

    Example (BLOCK_SIZE=4):
        text:    "Hello World"
        input:   "Hell"  -> target: "ello"
        input:   "o Wo"  -> target: " Wor"

    The model learns: given these characters, predict the next one.
    """
    # Pick random starting positions for each sequence in the batch
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    # Stack into tensors
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model: GPTModel, train_data: torch.Tensor, val_data: torch.Tensor) -> dict:
    """
    Estimate average loss on training and validation sets.

    We average over EVAL_ITERS batches to get a stable estimate,
    since any single batch might be unusually easy or hard.

    Training loss tells us: "Is the model learning?"
    Validation loss tells us: "Is the model generalizing, or just memorizing?"
    If val loss is much higher than train loss, the model is overfitting.
    """
    model.eval()  # Switch to evaluation mode (disables dropout)
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()  # Switch back to training mode
    return out


def train():
    """Main training function."""
    torch.manual_seed(SEED)

    # --- Step 1: Load and prepare data ---
    download_data()

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"Dataset size: {len(text):,} characters")

    # Build tokenizer vocabulary from the text
    tokenizer = CharTokenizer()
    tokenizer.build_vocab(text)
    print(f"Vocabulary size: {tokenizer.vocab_size} unique characters")
    print(f"Characters: {''.join(sorted(tokenizer.char_to_idx.keys()))}")

    # Encode the entire text into numbers
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # Split: 90% training, 10% validation
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    print(f"Train: {len(train_data):,} tokens, Val: {len(val_data):,} tokens")

    # --- Step 2: Create the model ---
    model = GPTModel(tokenizer.vocab_size)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {n_params:,}")
    print(f"Model architecture:")
    print(f"  - Layers: {len(model.blocks)}")
    print(f"  - Attention heads: {4}")
    print(f"  - Embedding dim: {64}")
    print(f"  - Context window: {BLOCK_SIZE} characters")

    # --- Step 3: Set up the optimizer ---
    # Adam is the go-to optimizer for transformers. It adapts the learning
    # rate for each parameter individually based on gradient history.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # --- Step 4: Training loop ---
    print(f"\nTraining for {MAX_ITERS} iterations...\n")

    for iter_num in range(MAX_ITERS):
        # Periodically evaluate on train and val sets
        if iter_num % EVAL_INTERVAL == 0 or iter_num == MAX_ITERS - 1:
            losses = estimate_loss(model, train_data, val_data)
            print(f"Step {iter_num:5d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")

        # Get a batch of training data
        xb, yb = get_batch(train_data)

        # Forward pass: compute predictions and loss
        _, loss = model(xb, yb)

        # Backward pass: compute gradients
        optimizer.zero_grad(set_to_none=True)  # Reset gradients from previous step
        loss.backward()                         # Compute gradients via backpropagation

        # Update weights
        optimizer.step()

    print(f"\nTraining complete! Final loss: {loss.item():.4f}")

    # --- Step 5: Save the trained model ---
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": tokenizer.vocab_size,
    }, MODEL_PATH)

    # Save tokenizer vocabulary
    tokenizer.save("checkpoints/vocab.txt")

    print(f"Model saved to {MODEL_PATH}")
    print(f"Vocabulary saved to checkpoints/vocab.txt")

    # --- Bonus: Generate a sample ---
    print("\n--- Sample generation ---")
    context = torch.zeros((1, 1), dtype=torch.long)  # Start with a "null" character
    generated = model.generate(context, max_new_tokens=200)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    train()
