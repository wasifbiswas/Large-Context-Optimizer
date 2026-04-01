"""Global configuration for the long-context ITI project.

This module centralizes model/task settings so each stage in the pipeline can
import a single source of truth.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATASETS_DIR = DATA_DIR / "datasets"
EXTRACTION_DIR = PROJECT_ROOT / "extraction"
EMBEDDINGS_DIR = EXTRACTION_DIR / "embeddings"
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS: Dict[str, str] = {
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "llama": "meta-llama/Meta-Llama-3-8B-Instruct",
}

NUM_LAYERS: Dict[str, int] = {
    "mistral": 32,
    "llama": 32,
}

HIDDEN_SIZE: Dict[str, int] = {
    "mistral": 4096,
    "llama": 4096,
}

NUM_PROMPTS_PER_POSITION = 10_000
KV_POSITIONS: List[int] = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
MDQA_POSITIONS: List[int] = [1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]

PROBE_RUNS = 10
ALPHA_VALUES: List[float] = [0.1, 0.5, 1.0, 2.0, 5.0]
DELTA_VALUES: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9]

BATCH_SIZE = 8
DTYPE = torch.bfloat16
QUANTIZATION = "4bit"
DISK_BUDGET_GB = 100

DEFAULT_SEED = 42


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Set all relevant RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_project_dirs() -> None:
    """Create expected project directories if they do not exist."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
