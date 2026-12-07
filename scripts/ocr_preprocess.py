from pathlib import Path
import random

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from ocr_cer import (
    CONFIG,
    LANG,
    ROOT,
    cer,
    box_path_for,
    confidence_and_words,
    hypothesis_text,
    reference_text,
)


def to_gray(image):
    """Convert a BGR or grayscale OpenCV image to uint8 grayscale."""
    if image is None:
        raise ValueError("image is None")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def binarize_otsu(image):
    gray = to_gray(image)
    threshold, result = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return result, threshold


def binarize_adaptive(image, blockSize=31, C=10):
    if blockSize <= 1 or blockSize % 2 == 0:
        raise ValueError("blockSize must be odd and greater than 1")
    gray = to_gray(image)
    result = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, blockSize, C
    )
    return result


def rotate(image, angle_degrees):
    """Rotate without cropping, filling newly exposed pixels with white."""
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    cos_a, sin_a = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    matrix[0, 2] += new_w / 2 - center[0]
    matrix[1, 2] += new_h / 2 - center[1]
    border = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=border
    )


def estimate_skew_degrees(image):
    """Return (estimated skew degrees, number of usable Hough segments)."""
    gray = to_gray(image)
    # Resize only for angle estimation so large SROIE scans stay inexpensive.
    h, w = gray.shape
    scale = min(1.0, 1800 / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    bw, _ = binarize_otsu(gray)
    edges = cv2.Canny(255 - bw, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 1800, threshold=60,
        minLineLength=max(30, int(gray.shape[1] * 0.12)), maxLineGap=20
    )
    if lines is None:
        return 0.0, 0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if -15 <= angle <= 15:
            angles.append(float(angle))
    # OpenCV's positive rotation makes image-coordinate text slopes negative.
    # Return the applied skew angle so deskew() can rotate by its negative.
    return (-float(np.median(angles)), len(angles)) if angles else (0.0, 0)


def deskew(image):
    angle, segment_count = estimate_skew_degrees(image)
    return rotate(image, -angle), angle, segment_count


def run_ocr_image(image, config=CONFIG):
    """Run Tesseract directly on an in-memory grayscale/BGR image."""
    return pytesseract.image_to_data(
        image, lang=LANG, config=config, output_type=Output.DICT
    )


def evaluate(paths, method, config=CONFIG):
    rows = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        gray = to_gray(image)
        if method == "raw-gray":
            prepared = gray
        elif method == "otsu":
            prepared, _ = binarize_otsu(gray)
        elif method == "adaptive-31-10":
            prepared = binarize_adaptive(gray, blockSize=31, C=10)
        else:
            raise ValueError(method)
        data = run_ocr_image(prepared, config=config)
        confidence, words, zeros = confidence_and_words(data)
        ref = reference_text(box_path_for(path))
        hyp = hypothesis_text(data)
        rows.append({
            "ticket": path.stem, "confidence": confidence,
            "words": words, "zero_conf": zeros, "cer": cer(ref, hyp),
        })
    return rows


def print_comparison(label, before, after):
    a = {row["ticket"]: row for row in before}
    b = {row["ticket"]: row for row in after}
    paired_ids = sorted(a.keys() & b.keys())
    deltas = [b[t]["cer"] - a[t]["cer"] for t in paired_ids]
    both_conf = [
        (a[t]["confidence"], b[t]["confidence"])
        for t in paired_ids
        if a[t]["confidence"] is not None and b[t]["confidence"] is not None
    ]
    mean_conf_a = sum(x for x, _ in both_conf) / len(both_conf) if both_conf else None
    mean_conf_b = sum(y for _, y in both_conf) / len(both_conf) if both_conf else None
    print(
        label,
        "with_words", sum(r["words"] > 0 for r in after), "/", len(after),
        "baseline_mean_CER", f"{np.mean([r['cer'] for r in before]):.4f}",
        "mean_CER", f"{np.mean([r['cer'] for r in after]):.4f}",
        "mean_conf_same_paired", f"{mean_conf_a:.2f}->{mean_conf_b:.2f}" if both_conf else "n/a",
        "CER_better", sum(d < 0 for d in deltas),
        "CER_worse", sum(d > 0 for d in deltas),
        "CER_tie", sum(d == 0 for d in deltas),
        "recovered", sum(a[t]["words"] == 0 and b[t]["words"] > 0 for t in paired_ids),
    )


if __name__ == "__main__":
    all_paths = sorted((ROOT / "img").glob("*.jpg"))
    tuning = random.Random(2026).sample(all_paths, 30)
    tuning_ids = {path.stem for path in tuning}
    final = random.Random(2027).sample(
        [path for path in all_paths if path.stem not in tuning_ids], 30
    )
    print("tuning_ids", ",".join(path.stem for path in tuning))
    print("holdout_ids", ",".join(path.stem for path in final))
    print("target_stats", end=" ")
    target = cv2.imread(str(ROOT / "img" / "X51008142034.jpg"))
    target_gray = to_gray(target)
    _, otsu_value = binarize_otsu(target_gray)
    print("shape", target.shape, "gray_min", int(target_gray.min()),
          "gray_max", int(target_gray.max()), "gray_mean", float(target_gray.mean()),
          "otsu", otsu_value)
    print("OSD")
    try:
        print(pytesseract.image_to_osd(target, lang="osd", config="--psm 0"))
    except pytesseract.TesseractError as exc:
        print("OSD failed:", exc)

    baseline = evaluate(tuning, "raw-gray")
    for method in ("otsu", "adaptive-31-10"):
        result = evaluate(tuning, method)
        print_comparison("tuning", baseline, result)
    print("Deskew angle estimates:")
    for ticket in ("X51006913028", "X51007846302"):
        image = cv2.imread(str(ROOT / "img" / f"{ticket}.jpg"))
        print(ticket, estimate_skew_degrees(image))

    # Controlled skew experiment on a low-CER receipt. Positive rotation is
    # defined by OpenCV's getRotationMatrix2D convention.
    deskew_path = ROOT / "img" / "X51006913028.jpg"
    source = cv2.imread(str(deskew_path))
    ref = reference_text(box_path_for(deskew_path))
    base_data = run_ocr_image(source, config=CONFIG)
    base_cer = cer(ref, hypothesis_text(base_data))
    print("synthetic_skew", "baseline_CER", f"{base_cer:.4f}")
    for applied in (-8, -3, 3, 8):
        skewed = rotate(source, applied)
        raw_cer = cer(ref, hypothesis_text(run_ocr_image(skewed, config=CONFIG)))
        estimated, _ = estimate_skew_degrees(skewed)
        corrected = rotate(skewed, -estimated)
        corrected_cer = cer(ref, hypothesis_text(run_ocr_image(corrected, config=CONFIG)))
        print("angle", applied, "estimated_skew", f"{estimated:.2f}",
              "correction_applied", f"{-estimated:.2f}",
              "raw_CER", f"{raw_cer:.4f}", "deskew_CER", f"{corrected_cer:.4f}")

    # Holdout is untouched during parameter choice. Run only the selected setting
    # and raw grayscale, then report paired measurements.
    holdout_raw = evaluate(final, "raw-gray")
    holdout_otsu = evaluate(final, "otsu")
    holdout_adapt = evaluate(final, "adaptive-31-10")
    print_comparison("holdout-otsu", holdout_raw, holdout_otsu)
    print_comparison("holdout-adaptive", holdout_raw, holdout_adapt)
