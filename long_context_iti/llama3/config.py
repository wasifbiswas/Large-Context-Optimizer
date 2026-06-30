from __future__ import annotations

import sys
import importlib.util
from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# Load the base project configuration (long_context_iti/config.py)
# ---------------------------------------------------------------------------
BASE_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.py"
spec = importlib.util.spec_from_file_location("base_config", str(BASE_CONFIG_PATH))
base_config = importlib.util.module_from_spec(spec)
assert spec and spec.loader, "Base config spec could not be loaded"
spec.loader.exec_module(base_config)

# Re-export all symbols from the base config so downstream scripts see a unified namespace.
# This mirrors "from config import *" but avoids importing this file recursively.
for name in dir(base_config):
    if not name.startswith("_"):
        globals()[name] = getattr(base_config, name)

# ---------------------------------------------------------------------------
# Llama‑specific overrides
# ---------------------------------------------------------------------------
# Replace the model id with the correct HF repo identifier for Llama 3.1.
MODELS["llama3"] = "meta-llama/Meta-Llama-3-8B-Instruct"

# Per‑model number of transformer layers (matches the original Mistral config).
NUM_LAYERS["llama3"] = 32

# Numeric dtype used when loading models (compatible with BitsAndBytes + CUDA).
DTYPE = torch.float16

# Hidden size per model – add Llama 3 entry matching the base config.
HIDDEN_SIZE["llama3"] = 4096
# Embeddings directory (re‑uses the project extraction/embeddings path).
EMBEDDINGS_DIR = Path(__file__).resolve().parents[1] / "extraction" / "embeddings"

# Typical evaluation positions used by the repo.
KV_POSITIONS = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
MDQA_POSITIONS = [1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]

# Other optional settings.
DEFAULT_DEVICE = "cuda"  # use "cuda" on your RTX 4060
BATCH_SIZE = 512
