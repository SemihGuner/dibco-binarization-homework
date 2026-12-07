import cv2 as cv

from image_binarization.base_defs import *
from image_binarization.noise_clearing import apply_weighed_median_filter
from image_binarization.thresholding_functions import get_otsu_threshold


def main() -> None:
    _img = cv.imread(str(BASE_DIR / "dataset" / "1.bmp"), cv.IMREAD_GRAYSCALE)

    if _img is None:
        raise ValueError("Could not load the image.")

    threshold, binary = get_otsu_threshold(apply_weighed_median_filter(_img))
    print("Otsu threshold:", threshold)
    cv.imshow("display", binary)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
