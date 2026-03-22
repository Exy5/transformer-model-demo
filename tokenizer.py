"""
Character-Level Tokenizer

LLMs don't understand text directly — they work with numbers.
A tokenizer converts text into a sequence of numbers (encoding)
and back into text (decoding).

Real LLMs use subword tokenizers (like BPE) that split text into
chunks like "transform" + "er". We use the simplest possible approach:
each CHARACTER gets its own number.

Example:
    "hello" -> [46, 43, 50, 50, 53]  (each letter = one number)

This is less efficient than subword tokenization, but much easier
to understand and debug.
"""

import os


class CharTokenizer:
    """Maps individual characters to integers and back."""

    def __init__(self):
        self.char_to_idx = {}  # e.g., {'h': 0, 'e': 1, 'l': 2, ...}
        self.idx_to_char = {}  # e.g., {0: 'h', 1: 'e', 2: 'l', ...}
        self.vocab_size = 0

    def build_vocab(self, text: str):
        """
        Scan all unique characters in the text and assign each one a number.
        This creates our "vocabulary" — the set of all tokens the model knows.
        """
        # sorted() ensures the mapping is deterministic (same text = same mapping)
        chars = sorted(set(text))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list[int]:
        """Convert a string into a list of integers."""
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, indices: list[int]) -> str:
        """Convert a list of integers back into a string."""
        return "".join(self.idx_to_char[i] for i in indices)

    def save(self, path: str):
        """Save the vocabulary so we can reload it later without the training data."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Just save the character list — we can reconstruct the mappings from it
        chars = [self.idx_to_char[i] for i in range(self.vocab_size)]
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(chars))

    def load(self, path: str):
        """Load a previously saved vocabulary."""
        with open(path, "r", encoding="utf-8") as f:
            chars = list(f.read())
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
