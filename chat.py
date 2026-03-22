"""
CLI Chat Interface

This provides an interactive prompt where you can "talk" to the trained model.

Important caveat: This is a CHARACTER-LEVEL model with ~100K parameters.
It doesn't actually "understand" your questions — it just continues text
in a Shakespeare-like style. Real chatbots (like ChatGPT) are:
  - 1,000,000x larger (billions of parameters)
  - Trained on internet-scale data (not just Shakespeare)
  - Fine-tuned with RLHF to follow instructions

Still, this demonstrates the exact same generation mechanism:
autoregressive token-by-token generation with temperature sampling.
"""

import sys

import torch

from config import MODEL_PATH
from model import GPTModel
from tokenizer import CharTokenizer


def load_model() -> tuple[GPTModel, CharTokenizer]:
    """Load the trained model and tokenizer from disk."""
    tokenizer = CharTokenizer()
    tokenizer.load("checkpoints/vocab.txt")

    checkpoint = torch.load(MODEL_PATH, weights_only=True)
    model = GPTModel(checkpoint["vocab_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # Disable dropout for generation

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded model with {n_params:,} parameters")

    return model, tokenizer


def generate_response(model: GPTModel, tokenizer: CharTokenizer, prompt: str,
                      max_tokens: int = 300, temperature: float = 0.8) -> str:
    """
    Generate text continuation from a prompt.

    The model encodes the prompt, then generates one character at a time,
    always feeding its previous output back as input for the next prediction.
    """
    # Encode the prompt into token IDs
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long)

    # Generate new tokens
    output = model.generate(idx, max_new_tokens=max_tokens, temperature=temperature)

    # Decode everything and return only the new part
    full_text = tokenizer.decode(output[0].tolist())
    return full_text[len(prompt):]


def main():
    print("=" * 60)
    print("  Mini GPT — Shakespeare Language Model")
    print("=" * 60)
    print()

    try:
        model, tokenizer = load_model()
    except FileNotFoundError:
        print("No trained model found! Run 'python train.py' first.")
        sys.exit(1)

    print()
    print("Type a prompt and the model will continue it in Shakespeare's style.")
    print("Commands: /temp <value> to change temperature, /quit to exit")
    print()

    temperature = 0.8

    while True:
        try:
            prompt = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not prompt:
            continue

        if prompt.lower() == "/quit":
            print("Goodbye!")
            break

        if prompt.lower().startswith("/temp"):
            parts = prompt.split()
            if len(parts) == 2:
                try:
                    temperature = float(parts[1])
                    temperature = max(0.1, min(2.0, temperature))
                    print(f"Temperature set to {temperature}")
                except ValueError:
                    print("Usage: /temp <0.1 to 2.0>")
            else:
                print(f"Current temperature: {temperature}")
                print("Usage: /temp <0.1 to 2.0>")
                print("  Low (0.1-0.5): More predictable, repetitive")
                print("  Mid (0.6-1.0): Balanced creativity")
                print("  High (1.1-2.0): More random, creative, but less coherent")
            continue

        # Generate and stream the response
        print(f"\nGPT > ", end="", flush=True)
        response = generate_response(model, tokenizer, prompt, temperature=temperature)
        print(response)
        print()


if __name__ == "__main__":
    main()
