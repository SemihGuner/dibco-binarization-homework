"""
DIBCO evaluation measures (the "Measure summary" column of dibco_dataset.xlsx).

    Measure            Function                 Better   Needs
    FM                 f_measure                higher   -
    p-FM (2010 type)   pseudo_f_measure_2010    higher   skeleton of the GT (optional)
    Fps (2013 type)    pseudo_f_measure_2013    higher   recall/precision weights
    PSNR               psnr                     higher   -
    DRD                drd                      lower    -
    NRM                nrm                      lower    -
    MPM                mpm                      lower    -

Image convention: every function takes 2D grayscale images in which text is
dark and background is white, as in the DIBCO files and cv.imread output
(pixels < 128 count as text). A bool array is read as a mask, True = text.

FM, Fps, PSNR and DRD give the same values as the official DIBCO_metrics tool
on its bundled example (PR_GT.tiff / PR_bin.bmp), to all 6 printed decimals.
"""
import itertools
from dataclasses import dataclass
from typing import Final, Self

import cv2 as cv
import numpy as np
from numpy.typing import ArrayLike, NDArray

from image_binarization.base_defs import WEIGHTS_DIR

Mask = NDArray[np.bool_]

# A pixel darker than this counts as text.
TEXT_THRESHOLD: Final = 128


# ---------------------------------------------------------------------------
# Reading the inputs
# ---------------------------------------------------------------------------

def to_text_mask(img: ArrayLike, name: str = "image") -> Mask:
    """Turn an image into a bool mask where True marks text pixels."""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D (grayscale) image, got shape {arr.shape}.")
    if arr.dtype == np.bool_:
        return arr
    return arr < TEXT_THRESHOLD


def _text_masks(binarized: ArrayLike, gt: ArrayLike) -> tuple[Mask, Mask]:
    """Text masks of the binarized result and of the ground truth."""
    result = to_text_mask(binarized, "binarized")
    truth = to_text_mask(gt, "gt")
    if result.shape != truth.shape:
        raise ValueError(
            f"binarized and gt sizes differ: {result.shape} vs {truth.shape}.")
    return result, truth


@dataclass(frozen=True)
class PixelCounts:
    """Confusion counts with text as the positive class."""

    tp: int  # text, found as text
    fp: int  # background, wrongly marked as text
    fn: int  # text, missed
    tn: int  # background, left as background

    @classmethod
    def of(cls, result: Mask, truth: Mask) -> Self:
        tp = int(np.count_nonzero(result & truth))
        fp = int(np.count_nonzero(result & ~truth))
        fn = int(np.count_nonzero(~result & truth))
        tn = result.size - tp - fp - fn
        return cls(tp, fp, fn, tn)

    @property
    def recall(self) -> float:
        """Share of the GT text that was found."""
        return self.tp / (self.tp + self.fn) if self.tp else 0.0

    @property
    def precision(self) -> float:
        """Share of the detected text that is really text."""
        return self.tp / (self.tp + self.fp) if self.tp else 0.0


def _f_score_percent(recall: float, precision: float) -> float:
    """Harmonic mean of recall and precision, in percent."""
    if recall + precision == 0:
        return 0.0
    return 100.0 * 2.0 * recall * precision / (recall + precision)


# ---------------------------------------------------------------------------
# F-measures
# ---------------------------------------------------------------------------

def f_measure(binarized: ArrayLike, gt: ArrayLike) -> float:
    """
    FM, in percent. Higher is better.

        R = TP / (TP + FN),  P = TP / (TP + FP),  FM = 2RP / (R + P)
    """
    counts = PixelCounts.of(*_text_masks(binarized, gt))
    return _f_score_percent(counts.recall, counts.precision)


def pseudo_f_measure_2010(
    binarized: ArrayLike,
    gt: ArrayLike,
    skeleton: ArrayLike | None = None,
) -> float:
    """
    p-FM of H-DIBCO 2010 and H-DIBCO 2012, in percent. Higher is better.

    Like FM, but recall is measured on the skeleton of the GT text: the share
    of skeleton pixels that were found. Precision is the ordinary one.

    Pass the official skeleton GT when there is one (load_skeleton). Without
    it the skeleton is computed with skeletonize(), which only approximates
    the official files.
    """
    result, truth = _text_masks(binarized, gt)

    if skeleton is None:
        skeleton_mask = skeletonize(truth)
    else:
        skeleton_mask = to_text_mask(skeleton, "skeleton")
    if skeleton_mask.shape != truth.shape:
        raise ValueError(
            f"skeleton and gt sizes differ: {skeleton_mask.shape} vs {truth.shape}.")

    skeleton_pixels = np.count_nonzero(skeleton_mask)
    if skeleton_pixels == 0:
        raise ValueError("The skeleton has no text pixels.")

    found_skeleton_pixels = np.count_nonzero(result & skeleton_mask)
    pseudo_recall = found_skeleton_pixels / skeleton_pixels
    precision = PixelCounts.of(result, truth).precision
    return _f_score_percent(pseudo_recall, precision)


def pseudo_f_measure_2013(
    binarized: ArrayLike,
    gt: ArrayLike,
    recall_weights: ArrayLike,
    precision_weights: ArrayLike,
) -> float:
    """
    Fps of DIBCO 2013 and later (Ntirogiannis et al., IEEE TIP 2013), in
    percent. Higher is better.

    Recall and precision where each pixel counts with a weight, so that small
    errors at stroke borders cost little. The weights are the raw values of
    BinEvalWeights.exe's *_RWeights.dat and *_PWeights.dat files
    (load_fps_weights). Following the tool's README:

        Rps = sum of Rw over TP / sum of Rw over all GT text
        Pps = sum of (1 + Pw) over TP / sum of (1 + Pw) over all detected text
    """
    result, truth = _text_masks(binarized, gt)
    recall_w = np.asarray(recall_weights, dtype=np.float64)
    precision_w = 1.0 + np.asarray(precision_weights, dtype=np.float64)
    if recall_w.shape != truth.shape or precision_w.shape != truth.shape:
        raise ValueError(
            f"weight sizes {recall_w.shape} / {precision_w.shape} "
            f"differ from gt {truth.shape}.")

    found_text = result & truth

    all_text_weight = recall_w[truth].sum()
    if all_text_weight == 0:
        raise ValueError("The recall weights are zero on every text pixel.")
    pseudo_recall = recall_w[found_text].sum() / all_text_weight

    detected_weight = precision_w[result].sum()
    if detected_weight == 0:
        pseudo_precision = 0.0
    else:
        pseudo_precision = precision_w[found_text].sum() / detected_weight

    return _f_score_percent(pseudo_recall, pseudo_precision)


# ---------------------------------------------------------------------------
# Pixel error measures
# ---------------------------------------------------------------------------

def psnr(binarized: ArrayLike, gt: ArrayLike) -> float:
    """
    PSNR in dB. Higher is better.

        MSE = share of wrong pixels,  PSNR = 10 * log10(1 / MSE)
    """
    result, truth = _text_masks(binarized, gt)
    mse = np.count_nonzero(result != truth) / result.size
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def nrm(binarized: ArrayLike, gt: ArrayLike) -> float:
    """
    Negative Rate Metric of DIBCO 2009, between 0 and 1. Lower is better.
    The 2009 paper prints it ×10^-2.

        NRM = (FN / (FN + TP) + FP / (FP + TN)) / 2
    """
    c = PixelCounts.of(*_text_masks(binarized, gt))
    if c.tp + c.fn == 0 or c.fp + c.tn == 0:
        raise ValueError(
            "NRM is undefined: the GT is all text or all background.")
    missed_text_rate = c.fn / (c.fn + c.tp)
    false_text_rate = c.fp / (c.fp + c.tn)
    return (missed_text_rate + false_text_rate) / 2.0


# ---------------------------------------------------------------------------
# DRD: Distance Reciprocal Distortion
# ---------------------------------------------------------------------------

DRD_WINDOW_SIZE: Final = 5
DRD_BLOCK_SIZE: Final = 8


def _drd_weight_matrix(size: int) -> NDArray[np.float64]:
    """
    Weight of each neighbour in the DRD window: 1 / distance to the center,
    normalized to sum to 1. The center itself gets 0.
    """
    radius = size // 2
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(dy, dx)
    weights = np.zeros_like(distance)
    weights[distance > 0] = 1.0 / distance[distance > 0]
    return weights / weights.sum()


DRD_WEIGHTS: Final = _drd_weight_matrix(DRD_WINDOW_SIZE)


def _count_non_uniform_blocks(truth: Mask, block_size: int) -> int:
    """
    Number of block_size x block_size GT blocks that hold both text and
    background. Only full blocks count; a partial strip at the right or
    bottom edge is left out.
    """
    rows = truth.shape[0] // block_size
    cols = truth.shape[1] // block_size
    full_blocks = truth[:rows * block_size, :cols * block_size]
    # (rows, block, cols, block): axes 1 and 3 run inside one block.
    blocks = full_blocks.reshape(rows, block_size, cols, block_size)
    text_per_block = blocks.sum(axis=(1, 3))
    is_mixed = (text_per_block > 0) & (text_per_block < block_size ** 2)
    return int(np.count_nonzero(is_mixed))


def drd(binarized: ArrayLike, gt: ArrayLike) -> float:
    """
    Distance Reciprocal Distortion (Lu, Kot, Shi, IEEE SPL 2004). Lower is
    better.

    For every wrong pixel k, DRD_k sums the DRD_WEIGHTS of the GT pixels in
    the 5x5 window around k that differ from k's value in the result: a lone
    wrong pixel in a flat area costs a lot, one at a stroke edge little.
    Window pixels outside the image are skipped.

        DRD = sum of DRD_k / NUBN

    NUBN is the number of 8x8 GT blocks holding both text and background.
    """
    result, truth = _text_masks(binarized, gt)

    nubn = _count_non_uniform_blocks(truth, DRD_BLOCK_SIZE)
    if nubn == 0:
        raise ValueError(
            "DRD is undefined: the GT has no 8x8 block with both text and background.")

    wrong = result != truth
    if not wrong.any():
        return 0.0
    wrong_pixel_values = result[wrong]

    # Instead of visiting the wrong pixels one by one, go over the window
    # positions: for each neighbour offset, compare every wrong pixel with
    # the GT pixel at that offset, all at once.
    height, width = truth.shape
    radius = DRD_WINDOW_SIZE // 2
    padded_truth = np.pad(truth, radius)
    padded_inside = np.pad(np.ones_like(truth), radius)

    distortion = 0.0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            weight = DRD_WEIGHTS[radius + dy, radius + dx]
            if weight == 0:
                continue
            rows = slice(radius + dy, radius + dy + height)
            cols = slice(radius + dx, radius + dx + width)
            neighbour = padded_truth[rows, cols][wrong]
            neighbour_inside = padded_inside[rows, cols][wrong]

            differs = (neighbour != wrong_pixel_values) & neighbour_inside
            distortion += weight * np.count_nonzero(differs)

    return float(distortion / nubn)


# ---------------------------------------------------------------------------
# MPM: Misclassification Penalty Metric
# ---------------------------------------------------------------------------

def _text_contour(truth: Mask) -> Mask:
    """Text pixels that touch the background through a 4-neighbour."""
    cross = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    # Outside the image counts as background, so text at the border is contour.
    eroded = cv.erode(truth.astype(np.uint8), cross,
                      borderType=cv.BORDER_CONSTANT, borderValue=0)
    return truth & (eroded == 0)


def mpm(binarized: ArrayLike, gt: ArrayLike) -> float:
    """
    Misclassification Penalty Metric of DIBCO 2009. Lower is better.
    The 2009 paper prints it ×10^-3.

    Each wrong pixel is penalized by its distance d to the GT text contour,
    so errors far from the strokes cost more:

        MPM = (sum of d over FN + sum of d over FP) / (2 * D)

    D, the sum of d over the whole image, keeps the result between 0 and 1.
    """
    result, truth = _text_masks(binarized, gt)

    contour = _text_contour(truth)
    if not contour.any():
        raise ValueError("MPM is undefined: the GT has no text.")

    # distanceTransform gives each pixel's distance to the nearest 0 pixel,
    # so the contour is passed as 0 and everything else as 1.
    distance = cv.distanceTransform(
        (~contour).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE
    ).astype(np.float64)

    total_distance = distance.sum()
    if total_distance == 0:
        return 0.0

    missed_text = truth & ~result
    false_text = result & ~truth
    penalty = distance[missed_text].sum() + distance[false_text].sum()
    return float(penalty / (2.0 * total_distance))


# ---------------------------------------------------------------------------
# Skeleton for p-FM (Zhang-Suen thinning)
# ---------------------------------------------------------------------------

# The 8 neighbours of a pixel, clockwise from north, as (dy, dx).
# In the Zhang-Suen paper they are called P2 ... P9.
_NEIGHBOUR_OFFSETS: Final = (
    (-1, 0),   # P2 north
    (-1, 1),   # P3 north-east
    (0, 1),    # P4 east
    (1, 1),    # P5 south-east
    (1, 0),    # P6 south
    (1, -1),   # P7 south-west
    (0, -1),   # P8 west
    (-1, -1),  # P9 north-west
)


def _zhang_suen_deletion_tables() -> tuple[Mask, Mask]:
    """
    For each of the 256 possible neighbourhoods, whether a text pixel may be
    removed; one table per Zhang-Suen sub-iteration.

    A neighbourhood is coded as an 8-bit number: bit k is set when neighbour
    k of _NEIGHBOUR_OFFSETS is text.
    """
    first_pass = np.zeros(256, np.bool_)
    second_pass = np.zeros(256, np.bool_)

    for code in range(256):
        p2, p3, p4, p5, p6, p7, p8, p9 = ((code >> bit) & 1 for bit in range(8))
        ring = (p2, p3, p4, p5, p6, p7, p8, p9, p2)  # closed loop around the pixel

        text_neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        background_to_text_steps = sum(
            before == 0 and after == 1 for before, after in itertools.pairwise(ring))

        # Keep end points (< 2 neighbours), inner pixels (> 6) and pixels
        # that hold two stroke parts together (more than one 0 -> 1 step).
        if not (2 <= text_neighbours <= 6 and background_to_text_steps == 1):
            continue

        # First pass peels the south-east side, second pass the north-west.
        first_pass[code] = p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0
        second_pass[code] = p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0

    return first_pass, second_pass


_ZHANG_SUEN_TABLES: Final = _zhang_suen_deletion_tables()


def _neighbourhood_codes(padded: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """8-bit neighbourhood code (see _zhang_suen_deletion_tables) of every
    pixel inside a 1-pixel border."""
    height, width = padded.shape[0] - 2, padded.shape[1] - 2
    codes = np.zeros((height, width), np.uint8)
    for bit, (dy, dx) in enumerate(_NEIGHBOUR_OFFSETS):
        neighbour = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        codes |= neighbour << bit
    return codes


def skeletonize(img: ArrayLike) -> Mask:
    """
    One-pixel-wide skeleton of the text (Zhang-Suen thinning).

    Used by pseudo_f_measure_2010 when there is no official skeleton GT, as
    for H-DIBCO 2012. On the H-DIBCO 2010 images it gives p-FM values within
    about 0.5 of the official _skelGT files.
    """
    padded = np.pad(to_text_mask(img), 1).astype(np.uint8)
    inner = padded[1:-1, 1:-1]  # a view: writing to it updates padded

    # Peel the strokes from both sides until nothing can be removed.
    changed = True
    while changed:
        changed = False
        for deletion_table in _ZHANG_SUEN_TABLES:
            codes = _neighbourhood_codes(padded)
            removable = (inner == 1) & deletion_table[codes]
            if removable.any():
                inner[removable] = 0
                changed = True

    return inner.astype(np.bool_)


# ---------------------------------------------------------------------------
# Loading the extra data of the dataset
# ---------------------------------------------------------------------------

def load_fps_weights(image_id: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(recall_weights, precision_weights) of a dataset image, for pseudo_f_measure_2013."""
    with np.load(WEIGHTS_DIR / f"{image_id}_weights.npz") as data:
        return data["recall"], data["precision"]


def load_skeleton(image_id: int) -> Mask:
    """Official H-DIBCO 2010 skeleton GT (images 11-20), for pseudo_f_measure_2010."""
    path = WEIGHTS_DIR / f"{image_id}_skel.png"
    # Checked first: cv.imread prints a warning for a missing file.
    if not path.is_file():
        raise FileNotFoundError(f"No skeleton GT at {path}.")
    img = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read the skeleton GT at {path}.")
    return to_text_mask(img)
