from __future__ import annotations

from pathlib import Path
import torch

# Replace the model id below with your Llama 3.1 HF repo-id or local path.
# Example: 'meta-llama/Llama-3-1b' or a local path like '/path/to/llama3'
MODELS = {
    "llama3": "meta-llama/Llama-3-1b",
}

# Per-model number of transformer layers. Update if your checkpoint differs.
NUM_LAYERS = {
    "llama3": 32,
}

# Numeric dtype used when loading models (compatible with BitsAndBytes + CUDA)
DTYPE = torch.float16

# Embeddings directory (reuses project extraction/embeddings)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_DIR = PROJECT_ROOT / "extraction" / "embeddings"

# Typical evaluation positions used by the repo
KV_POSITIONS = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
MDQA_POSITIONS = [1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]

# Other optional settings
DEFAULT_DEVICE = "cuda"  # use "cuda" on your RTX 4060
