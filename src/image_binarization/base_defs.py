"""
Where we store enums, consts, etc.
"""
import re
from dataclasses import dataclass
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

CATEGORIES = ["Image Count", "FM", "p-FM", "Fps", "PSNR", "DRD", "NRM", "MPM"]


@dataclass(frozen=True)
class EvaluationSummary:
    """Mean of each measure over the evaluated images."""

    image_count: int
    fm: float     # higher is better
    p_fm: float   # higher is better
    fps: float | None  # higher is better; None when no image ids were given
    psnr: float   # higher is better
    drd: float    # lower is better
    nrm: float    # lower is better
    mpm: float    # lower is better

    def __str__(self) -> str:
        fps = "-" if self.fps is None else f"{self.fps:.4f}"
        return "\n".join([
            f"Images : {self.image_count}",
            f"FM     : {self.fm:.4f}",
            f"p-FM   : {self.p_fm:.4f}",
            f"Fps    : {fps}",
            f"PSNR   : {self.psnr:.4f}",
            f"DRD    : {self.drd:.4f}",
            f"NRM    : {self.nrm:.6f}",
            f"MPM    : {self.mpm:.6f}",
        ])

    def to_array(self) -> list[int | float | None]:
        return [self.image_count, round(self.fm, 4), round(self.p_fm, 4), self.fps, round(self.psnr, 4), round(self.drd, 4), round(self.nrm, 6), round(self.mpm, 6)]
