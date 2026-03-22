"""
Mini GPT Model — The Transformer Architecture

This file contains the entire transformer decoder architecture, broken into
clearly separated components. Each class represents one building block:

    1. Head            — A single self-attention head
    2. MultiHeadAttention — Multiple heads running in parallel
    3. FeedForward     — A small neural network applied to each position
    4. TransformerBlock — One layer: attention + feedforward + residual connections
    5. GPTModel        — The full model: embeddings + layers + output

The "Attention Is All You Need" paper (Vaswani et al., 2017) introduced this
architecture. Our model is a decoder-only variant (like GPT), meaning it only
generates text left-to-right, never peeking at future tokens.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER, DROPOUT


# =============================================================================
# 1. SELF-ATTENTION HEAD
# =============================================================================
# This is the core innovation of the transformer.
#
# For each token, self-attention asks: "Which other tokens in the sequence
# should I pay attention to, and how much?"
#
# It does this with three learned projections:
#   - Query (Q): "What am I looking for?"
#   - Key (K):   "What do I contain?"
#   - Value (V): "What information do I provide?"
#
# Attention score = softmax(Q @ K^T / sqrt(head_size))
# Output = attention scores @ V
#
# The division by sqrt(head_size) prevents the dot products from getting
# too large, which would make softmax produce near-one-hot distributions.
# =============================================================================

class Head(nn.Module):
    """One head of self-attention."""

    def __init__(self, head_size: int):
        super().__init__()
        # These linear layers project the input into Q, K, V spaces
        # No bias is used (common simplification in attention)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)

        # The causal mask: a lower-triangular matrix that prevents the model
        # from looking at future tokens. When generating "The cat sat",
        # the model predicting "sat" can only see "The" and "cat", not what
        # comes after. This is what makes the model autoregressive.
        # register_buffer = stored in the model but not a trainable parameter
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # Batch, Time (sequence length), Channels (embedding dim)

        q = self.query(x)  # (B, T, head_size)
        k = self.key(x)    # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Compute attention scores: how much should each token attend to every other?
        # (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        head_size = q.shape[-1]
        scores = q @ k.transpose(-2, -1) * (head_size ** -0.5)

        # Apply causal mask: set future positions to -infinity so softmax gives them 0
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # Softmax normalizes scores to probabilities (sum to 1 per row)
        weights = F.softmax(scores, dim=-1)  # (B, T, T)
        weights = self.dropout(weights)

        # Weighted sum of values — this is the attention output
        out = weights @ v  # (B, T, head_size)
        return out


# =============================================================================
# 2. MULTI-HEAD ATTENTION
# =============================================================================
# Instead of one big attention head, we use multiple smaller heads in parallel.
# Each head can learn to focus on different patterns:
#   - One head might attend to the previous character
#   - Another might attend to repeating patterns
#   - Another might focus on vowels vs consonants
#
# After all heads compute their outputs, we concatenate them and project
# back to the embedding dimension.
# =============================================================================

class MultiHeadAttention(nn.Module):
    """Multiple attention heads running in parallel."""

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Project the concatenated head outputs back to embedding dimension
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run all heads in parallel and concatenate their outputs
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, N_EMBD)
        out = self.dropout(self.proj(out))
        return out


# =============================================================================
# 3. FEED-FORWARD NETWORK
# =============================================================================
# After attention mixes information between positions, this small neural
# network processes each position independently. It's a simple two-layer MLP:
#
#   input -> expand (4x wider) -> ReLU -> compress (back to original) -> output
#
# The expansion gives the network more capacity to learn complex transformations.
# Think of attention as "gathering information" and feed-forward as "processing it".
# =============================================================================

class FeedForward(nn.Module):
    """A simple two-layer neural network applied to each position."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),  # Expand: 64 -> 256
            nn.ReLU(),                        # Non-linearity
            nn.Linear(4 * N_EMBD, N_EMBD),  # Compress: 256 -> 64
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 4. TRANSFORMER BLOCK
# =============================================================================
# One complete transformer layer. It combines:
#   1. Multi-head self-attention (communication between tokens)
#   2. Feed-forward network (computation within each token)
#
# Two critical details:
#
# RESIDUAL CONNECTIONS (the "x + ..." pattern):
#   Instead of x = f(x), we do x = x + f(x). This lets gradients flow
#   directly through the network during training, preventing the "vanishing
#   gradient" problem in deep networks. It's like a highway for information.
#
# LAYER NORMALIZATION (LayerNorm):
#   Normalizes the activations to have mean=0 and std=1. This stabilizes
#   training by preventing values from growing too large or too small.
#   We apply it BEFORE each sub-layer (this is "Pre-LN", used in GPT-2+).
# =============================================================================

class TransformerBlock(nn.Module):
    """One transformer layer: attention + feedforward with residual connections."""

    def __init__(self):
        super().__init__()
        head_size = N_EMBD // N_HEAD  # Split embedding across heads: 64 / 4 = 16
        self.attention = MultiHeadAttention(N_HEAD, head_size)
        self.feed_forward = FeedForward()
        self.ln1 = nn.LayerNorm(N_EMBD)  # Layer norm before attention
        self.ln2 = nn.LayerNorm(N_EMBD)  # Layer norm before feed-forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection around attention
        x = x + self.attention(self.ln1(x))
        # Residual connection around feed-forward
        x = x + self.feed_forward(self.ln2(x))
        return x


# =============================================================================
# 5. THE FULL GPT MODEL
# =============================================================================
# Assembles all the pieces:
#
# 1. TOKEN EMBEDDING: Converts each character (integer) into a dense vector.
#    "a" -> [0.2, -0.5, 0.1, ...]  (N_EMBD-dimensional vector)
#
# 2. POSITION EMBEDDING: Adds position information. Without this, the model
#    wouldn't know if a character is at position 0 or position 50 — attention
#    is position-agnostic by design. We learn a unique vector for each position.
#
# 3. TRANSFORMER BLOCKS: Stack of N_LAYER transformer layers that progressively
#    refine the representation.
#
# 4. OUTPUT HEAD: Projects the final representation back to vocabulary size
#    to get a probability distribution over the next character.
# =============================================================================

class GPTModel(nn.Module):
    """A minimal GPT language model."""

    def __init__(self, vocab_size: int):
        super().__init__()

        # Each token ID maps to a learned vector
        self.token_embedding = nn.Embedding(vocab_size, N_EMBD)

        # Each position (0 to BLOCK_SIZE-1) maps to a learned vector
        self.position_embedding = nn.Embedding(BLOCK_SIZE, N_EMBD)

        # Stack of transformer layers
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(N_LAYER)])

        # Final layer norm (stabilizes the output)
        self.ln_final = nn.LayerNorm(N_EMBD)

        # Output projection: embedding dim -> vocab size
        # This produces "logits" — unnormalized scores for each possible next character
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        Args:
            idx: Input token IDs, shape (batch_size, sequence_length)
            targets: Target token IDs for training (shifted by 1), same shape

        Returns:
            logits: Predicted scores for next token, shape (B, T, vocab_size)
            loss: Cross-entropy loss (only if targets are provided)
        """
        B, T = idx.shape

        # Step 1: Convert token IDs to embedding vectors
        tok_emb = self.token_embedding(idx)        # (B, T, N_EMBD)

        # Step 2: Add positional information
        positions = torch.arange(T, device=idx.device)  # [0, 1, 2, ..., T-1]
        pos_emb = self.position_embedding(positions)     # (T, N_EMBD)
        x = tok_emb + pos_emb                            # (B, T, N_EMBD) — broadcasting adds pos to each batch

        # Step 3: Pass through transformer layers
        x = self.blocks(x)        # (B, T, N_EMBD)
        x = self.ln_final(x)      # (B, T, N_EMBD)

        # Step 4: Project to vocabulary — get prediction scores
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if we have targets (during training)
        loss = None
        if targets is not None:
            # Reshape for cross-entropy: it expects (N, C) and (N,)
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        """
        Generate text autoregressively — one character at a time.

        This is how LLMs produce text:
        1. Feed in the current sequence
        2. Look at the model's prediction for the LAST position
        3. Sample a character from that prediction
        4. Append it to the sequence
        5. Repeat

        Args:
            idx: Starting token IDs, shape (1, T)
            max_new_tokens: How many characters to generate
            temperature: Controls randomness. Lower = more predictable,
                         higher = more creative. 1.0 = neutral.
        """
        for _ in range(max_new_tokens):
            # Crop to the last BLOCK_SIZE tokens (model can't see further)
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Get predictions
            logits, _ = self(idx_cond)

            # Focus only on the last position's predictions
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Apply temperature scaling
            logits = logits / temperature

            # Convert logits to probabilities
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)

            # Sample one token from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append to the sequence
            idx = torch.cat([idx, idx_next], dim=1)  # (B, T+1)

        return idx
