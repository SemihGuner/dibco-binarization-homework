import cv2 as cv

from image_binarization.base_defs import *
from image_binarization.metric import evaluate
from image_binarization.metric.save_disk import save_to_csv
from image_binarization.processing.noise_clearing import apply_weighed_median_filter
from image_binarization.processing.thresholding import get_otsu_threshold


def main() -> None:
    Path.mkdir(PROCESS_OUT_DIR, exist_ok=True)

    images = [p for p in DATASET_DIR.iterdir(
    ) if IMAGE_PATTERN.fullmatch(p.name)]
    images.sort(key=lambda p: int(
        IMAGE_PATTERN.fullmatch(p.name).group(1)))  # type: ignore

    ground_truths = [p for p in DATASET_DIR.iterdir(
    ) if GROUND_TRUTH_PATTERN.fullmatch(p.name)]
    ground_truths.sort(key=lambda p: int(
        GROUND_TRUTH_PATTERN.fullmatch(p.name).group(1)))  # type: ignore

    binary_list = []
    gt_binary_list = []
    image_ids = []

    for img, gt in zip(images, ground_truths, strict=True):
        _img = cv.imread(img, cv.IMREAD_GRAYSCALE)
        if _img is None:
            raise ValueError("Could not load the image.")
        _threshold, binary = get_otsu_threshold(
            apply_weighed_median_filter(_img))

        binary_list.append(binary)
        gt_binary_list.append(cv.imread(gt, cv.IMREAD_GRAYSCALE))
        image_ids.append(int(IMAGE_PATTERN.fullmatch(
            img.name).group(1)))  # type: ignore

        cv.imwrite(str(PROCESS_OUT_DIR / f"{img.stem}.png"), binary)

    eval_summary = evaluate(binary_list, gt_binary_list, image_ids)
    print(eval_summary)
    save_to_csv(eval_summary.to_array())


if __name__ == "__main__":
    main()
