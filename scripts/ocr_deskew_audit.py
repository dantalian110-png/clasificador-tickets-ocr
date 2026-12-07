"""Repeatability control and consistent-color deskew evaluation."""
from pathlib import Path
import csv
import statistics
import math

import cv2
import numpy as np

from ocr_cer import CONFIG, ROOT, box_path_for, cer, hypothesis_text, reference_text
from ocr_preprocess import deskew, rotate, run_ocr_image, estimate_skew_degrees
from ocr_preprocess_audit import get_samples


def score(image, reference):
    return cer(reference, hypothesis_text(run_ocr_image(image, config=CONFIG)))


def main():
    sample, _, _ = get_samples()
    control_ids = ["X51006913028", "X51007846302", "X51008142034",
                   "X51007339657", "X51006414638"]
    print("NOISE_FLOOR_CONTROL")
    for ticket in control_ids:
        path = ROOT / "img" / f"{ticket}.jpg"
        image = cv2.imread(str(path))
        ref = reference_text(box_path_for(path))
        cer1 = score(image, ref)
        cer2 = score(image.copy(), ref)
        rotated = rotate(image, 0.1)
        cer01 = score(rotated, ref)
        print(ticket, "same_image", f"{cer1:.6f}", f"{cer2:.6f}",
              "delta_repeat", f"{cer2-cer1:+.6f}", "rotate_0.1", f"{cer01:.6f}",
              "delta_0.1", f"{cer01-cer1:+.6f}",
              "identity_pixels", np.array_equal(image, rotate(image, 0)))

    rows = []
    zero_count = 0
    print("REAL_DESKEW")
    for i, path in enumerate(sample, 1):
        image = cv2.imread(str(path))
        ref = reference_text(box_path_for(path))
        angle, n_segments = estimate_skew_degrees(image)
        fixed, used_angle, used_segments = deskew(image)
        base_cer = score(image, ref)
        deskew_cer = score(fixed, ref)
        if n_segments == 0:
            zero_count += 1
        rows.append({"ticket": path.stem, "angle": angle, "segments": n_segments,
                     "base_cer": base_cer, "deskew_cer": deskew_cer,
                     "delta_cer": deskew_cer - base_cer})
        print("PAIR", path.stem, f"angle={angle:.2f}", "segments", n_segments,
              f"base={base_cer:.4f}", f"deskew={deskew_cer:.4f}",
              f"delta={deskew_cer-base_cer:+.4f}")
        print("progress", i, "/30", flush=True)

    ds = [r["delta_cer"] for r in rows]
    print("SUMMARY", "n", len(rows), "fallback_no_segments", zero_count,
          "angles_abs_gt_1", sum(abs(r['angle']) > 1 for r in rows),
          "base_mean", f"{statistics.mean(r['base_cer'] for r in rows):.4f}",
          "deskew_mean", f"{statistics.mean(r['deskew_cer'] for r in rows):.4f}",
          "delta_mean", f"{statistics.mean(ds):+.4f}",
          "delta_median", f"{statistics.median(ds):+.4f}",
          "SE", f"{statistics.stdev(ds)/math.sqrt(len(ds)):.4f}",
          "better/worse/tie", sum(x<0 for x in ds), sum(x>0 for x in ds), sum(x==0 for x in ds))
    out = Path(__file__).resolve().parent.parent / "outputs" / "ocr_deskew_audit_consistent.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()
