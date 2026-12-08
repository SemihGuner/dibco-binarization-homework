"""
Save the eval to disk.
"""
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from image_binarization.base_defs import CATEGORIES, PROCESS_OUT_DIR

DATE_COLUMN = "Date & Hour"


def save_to_csv(
    result_data: list[int | float | None],
    out_file: Path = PROCESS_OUT_DIR / "eval_results.csv",
) -> None:
    needs_header = not out_file.exists() or out_file.stat().st_size == 0

    date = datetime.now(ZoneInfo("Europe/Istanbul")
                        ).strftime("%d/%m/%Y, %H:%M %z")

    # newline="" is what the csv module expects; without it Windows gets
    # an empty line after every row.
    with open(out_file, mode="a", encoding="UTF-8", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if needs_header:
            writer.writerow([DATE_COLUMN, *CATEGORIES])
        writer.writerow([date, *result_data])
