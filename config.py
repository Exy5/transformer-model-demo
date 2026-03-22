"""
Configuration for our mini transformer model.

These hyperparameters control the size and behavior of the model.
Think of them as the "blueprint settings" — they determine how big
the brain is, how much context it can see, and how it learns.
"""

# --- Model Architecture ---

# How many characters the model can "see" at once when predicting the next one.
# Like a sliding window over the text. Bigger = more context, but slower.
BLOCK_SIZE = 128

# The size of each token's internal representation vector.
# Every character gets mapped to a vector of this size.
# Bigger = more expressive, but more parameters.
N_EMBD = 64

# Number of attention heads. Each head learns to "pay attention" to
# different patterns in the input (e.g., one head might focus on nearby
# characters, another on repeating patterns further away).
N_HEAD = 4

# Number of transformer layers stacked on top of each other.
# Each layer refines the model's understanding of the text.
# More layers = deeper understanding, but more parameters and slower.
N_LAYER = 2

# Dropout rate — randomly "turns off" this fraction of neurons during
# training. This prevents overfitting (memorizing the training data
# instead of learning general patterns).
DROPOUT = 0.1

# --- Training ---

# How many training examples to process at once.
# Larger batches = more stable training, but more memory.
BATCH_SIZE = 32

# How fast the model adjusts its weights during training.
# Too high = unstable, too low = slow learning.
LEARNING_RATE = 3e-4

# Total number of training iterations.
# Each iteration processes one batch of data.
MAX_ITERS = 5000

# How often to evaluate the model on validation data (every N iterations).
EVAL_INTERVAL = 500

# How many batches to average over when evaluating loss.
EVAL_ITERS = 200

# --- Reproducibility ---

# Fixed seed ensures the same random batch order and weight initialization
# every run — makes it easier to compare results when tweaking hyperparameters.
# Change to any other integer to get a different (but still reproducible) run.
SEED = 42

# --- Paths ---

DATA_PATH = "data/shakespeare.txt"
MODEL_PATH = "checkpoints/model.pt"
