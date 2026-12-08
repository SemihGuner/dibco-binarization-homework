import cv2 as cv

from image_binarization.base_defs import *
from image_binarization.processing.noise_clearing import apply_weighed_median_filter
from image_binarization.processing.thresholding import get_otsu_threshold


def main() -> None:
    Path.mkdir(PROCESS_OUT_DIR, exist_ok=True)

    images = [p for p in DATASET_DIR.iterdir(
    ) if IMAGE_PATTERN.fullmatch(p.name)]

    images.sort(key=lambda p: int(
        IMAGE_PATTERN.fullmatch(p.name).group(1)))  # type: ignore

    for img in images:
        _img = cv.imread(img, cv.IMREAD_GRAYSCALE)
        if _img is None:
            raise ValueError("Could not load the image.")
        _threshold, binary = get_otsu_threshold(
            apply_weighed_median_filter(_img))
        cv.imwrite(str(PROCESS_OUT_DIR / f"{img.stem}.png"), binary)


if __name__ == "__main__":
    main()
