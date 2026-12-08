"""
This sub-module, metric, is used for comparing processed images to DIBCO contest results.
"""
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from image_binarization.base_defs import EvaluationSummary
from image_binarization.metric.calculations import (
    drd,
    f_measure,
    load_fps_weights,
    load_skeleton,
    mpm,
    nrm,
    pseudo_f_measure_2010,
    pseudo_f_measure_2013,
    psnr,
)


def evaluate(
    processed_images: Sequence[ArrayLike],
    ground_truths: Sequence[ArrayLike],
    image_ids: Sequence[int] | None = None,
) -> EvaluationSummary:
    """
    Compare each processed image with its ground truth and return the mean of
    every measure. The two lists must be in the same order.

    image_ids (the dataset numbers, e.g. 1 for 1.bmp) are optional. With
    them, Fps is computed from the dataset's weight files and p-FM uses the
    official skeleton GT where there is one (images 11-20). Without them, Fps
    is left out (None) and p-FM uses a computed skeleton.
    """
    if len(processed_images) != len(ground_truths):
        raise ValueError(
            f"Got {len(processed_images)} processed images but "
            f"{len(ground_truths)} ground truths.")
    if len(processed_images) == 0:
        raise ValueError("No images to evaluate.")
    if image_ids is not None and len(image_ids) != len(ground_truths):
        raise ValueError(
            f"Got {len(image_ids)} image ids for {len(ground_truths)} images.")

    scores: dict[str, list[float]] = {
        "fm": [], "p_fm": [], "fps": [], "psnr": [], "drd": [], "nrm": [], "mpm": [],
    }

    for index, (result, truth) in enumerate(zip(processed_images, ground_truths)):
        image_id = None if image_ids is None else image_ids[index]

        skeleton = None
        if image_id is not None:
            try:
                skeleton = load_skeleton(image_id)
            except FileNotFoundError:
                pass  # no official skeleton: p-FM computes one

        scores["fm"].append(f_measure(result, truth))
        scores["p_fm"].append(pseudo_f_measure_2010(result, truth, skeleton))
        scores["psnr"].append(psnr(result, truth))
        scores["drd"].append(drd(result, truth))
        scores["nrm"].append(nrm(result, truth))
        scores["mpm"].append(mpm(result, truth))
        if image_id is not None:
            recall_weights, precision_weights = load_fps_weights(image_id)
            scores["fps"].append(pseudo_f_measure_2013(
                result, truth, recall_weights, precision_weights))

    def mean(name: str) -> float:
        return float(np.mean(scores[name]))

    return EvaluationSummary(
        image_count=len(ground_truths),
        fm=mean("fm"),
        p_fm=mean("p_fm"),
        fps=mean("fps") if scores["fps"] else None,
        psnr=mean("psnr"),
        drd=mean("drd"),
        nrm=mean("nrm"),
        mpm=mean("mpm"),
    )
