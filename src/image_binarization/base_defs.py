"""
Where we store enums, consts, etc.
"""
import re
from pathlib import Path

import numpy as np

BASE_DIR: Path = Path(__file__).resolve().parents[2]
DATASET_DIR = BASE_DIR / "dataset"
PROCESS_OUT_DIR = BASE_DIR / "output"
WEIGHTS_DIR = DATASET_DIR / "weights"

# how the dataset's stored.
IMAGE_PATTERN = re.compile(r"(\d+)\.(bmp|png|jpe?g|tiff?)", re.IGNORECASE)
GROUND_TRUTH_PATTERN = re.compile(
    r"(\d+)_GT\.(bmp|png|jpe?g|tiff?)", re.IGNORECASE)

# Default weight matrix for weighted median filter in noise_clearing.py().
DEFAULT_WMF_WEIGHTS = np.array(
    [
        [1, 2, 1],
        [2, 3, 2],
        [1, 2, 1],
    ]
)
