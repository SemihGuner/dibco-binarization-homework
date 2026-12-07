"""
Where we store enums, consts, etc.
"""
from pathlib import Path

import numpy as np

BASE_DIR: Path = Path(__file__).resolve().parents[2]


# Default weight matrix for weighted median filter in noise_clearing.py().
DEFAULT_WMF_WEIGHTS = np.array(
    [
        [1, 2, 1],
        [2, 3, 2],
        [1, 2, 1],
    ]
)
