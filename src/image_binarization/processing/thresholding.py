
import cv2 as cv
from cv2.typing import MatLike, NumPyArrayNumeric

from image_binarization.base_defs import *


def get_otsu_threshold(img: MatLike) -> tuple[float, cv.Mat | NumPyArrayNumeric]:
    if img is None or np.asarray(img).size == 0:
        raise ValueError("No image supplied to get_otsu_threshold().")
    return cv.threshold(img, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)
