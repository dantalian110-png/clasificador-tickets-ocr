"""Paired OCR audit for preprocessing, with fixed disjoint receipt samples."""
from pathlib import Path
import csv
import random

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from ocr_cer import CONFIG, ROOT, box_path_for, cer, confidence_and_words, hypothesis_text, reference_text
from ocr_preprocess import binarize_adaptive, binarize_otsu, to_gray

OUT = Path(__file__).resolve().parent.parent / "outputs"


def get_samples():
    paths = sorted((ROOT / "img").glob("*.jpg"))
    sample_a = random.Random(2026).sample(paths, 30)
    ids_a = {p.stem for p in sample_a}
    remaining = [p for p in paths if p.stem not in ids_a]
    sample_b = random.Random(2027).sample(remaining, 30)
    ids_b = {p.stem for p in sample_b}
    sample_c = random.Random(2028).sample(
        [p for p in remaining if p.stem not in ids_b], 30
    )
    return sample_a, sample_b, sample_c


def run_data(image):
    return pytesseract.image_to_data(
        image, lang="eng", config=CONFIG, output_type=Output.DICT
    )


def score_image(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    gray = to_gray(bgr)
    otsu, threshold = binarize_otsu(gray)
    adaptive = binarize_adaptive(gray, blockSize=31, C=10)
    ref = reference_text(box_path_for(path))
    inputs = {
        # Match the original color-image path in ocr_cer.run_ocr.
        "base": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        "otsu": otsu,
        "adaptive": adaptive,
    }
    rows = []
    for method, image in inputs.items():
        data = run_data(image)
        conf, words, zeros = confidence_and_words(data)
        hyp = hypothesis_text(data)
        rows.append({
            "ticket": path.stem, "method": method, "cer": cer(ref, hyp),
            "confidence": conf, "words": words, "zero_conf_words": zeros,
            "otsu_threshold": threshold,
        })
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    sets = {"tuning_2026": [], "previous_holdout_2027": []}
    sample_a, sample_b, sample_c = get_samples()
    print("sample_a_ids", ",".join(p.stem for p in sample_a))
    print("sample_b_ids", ",".join(p.stem for p in sample_b))
    print("sample_c_ids", ",".join(p.stem for p in sample_c))

    for name, sample in (("tuning_2026", sample_a), ("previous_holdout_2027", sample_b)):
        rows = []
        for i, path in enumerate(sample, 1):
            rows.extend(score_image(path))
            print("progress", name, i, "/", len(sample), flush=True)
        sets[name] = rows
        with (OUT / f"ocr_preprocess_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summarize(name, rows)

    gray_stats(sample_a)
    contrast_diagnostic()
    print("third_sample_seed_2028", ",".join(p.stem for p in sample_c))
    # Threshold 60 was selected from the tuning sample using candidates
    # {45,50,55,60,65,70,75,80}, with a fallback for zero-word cases.
    third_rows = []
    for i, path in enumerate(sample_c, 1):
        third_rows.extend(score_image(path))
        print("progress third_sample_2028", i, "/", len(sample_c), flush=True)
    with (OUT / "ocr_preprocess_third_sample_2028.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(third_rows[0]))
        writer.writeheader()
        writer.writerows(third_rows)
    summarize("third_sample_2028", third_rows)
    evaluate_fallback(third_rows, threshold=60)


def summarize(name, rows):
    by_ticket = {}
    for row in rows:
        by_ticket.setdefault(row["ticket"], {})[row["method"]] = row
    print("SUMMARY", name)
    for method in ("base", "otsu", "adaptive"):
        vals = [item[method] for item in by_ticket.values()]
        print(method,
              "with_words", sum(x["words"] > 0 for x in vals), "/", len(vals),
              "mean_CER", f"{np.mean([x['cer'] for x in vals]):.4f}",
              "mean_conf_all_recognized", f"{np.mean([x['confidence'] for x in vals if x['confidence'] is not None]):.2f}",
              "mean_words", f"{np.mean([x['words'] for x in vals]):.1f}")
        if method != "base":
            pairs = [(x["base"], x[method]) for x in by_ticket.values()]
            deltas = [b["cer"] - a["cer"] for a, b in pairs]
            both_words = [(a, b) for a, b in pairs if a["words"] and b["words"]]
            print("paired", method,
                  "CER_better/worse/tie", sum(d < 0 for d in deltas), sum(d > 0 for d in deltas), sum(d == 0 for d in deltas),
                  "confidence_same_images", f"{np.mean([a['confidence'] for a,b in both_words]):.2f}->{np.mean([b['confidence'] for a,b in both_words]):.2f}",
                  "recovered", sum(a["words"] == 0 and b["words"] > 0 for a,b in pairs),
                  "lost", sum(a["words"] > 0 and b["words"] == 0 for a,b in pairs))
    # Per-image paired deltas for both transformations.
    for ticket, methods in by_ticket.items():
        print("PAIR", ticket,
              *(f"{m}:CER={methods[m]['cer']:.4f},conf={methods[m]['confidence']},words={methods[m]['words']}" for m in ("base", "otsu", "adaptive")))


def gray_stats(paths):
    vals = []
    target_path = ROOT / "img" / "X51008142034.jpg"
    for path in paths:
        if path.stem == target_path.stem:
            continue
        gray = to_gray(cv2.imread(str(path)))
        _, threshold = binarize_otsu(gray)
        vals.append((path.stem, threshold))
    thresholds = np.array([v for _, v in vals])
    print("OTS_THRESH_OTHER_29", "min", thresholds.min(), "median", np.median(thresholds),
          "max", thresholds.max(), "target", 133.0,
          "below_target", int(np.sum(thresholds < 133.0)), "above_target", int(np.sum(thresholds > 133.0)))
    target = to_gray(cv2.imread(str(target_path)))
    working = to_gray(cv2.imread(str(ROOT / "img" / "X51006913028.jpg")))
    for name, gray, threshold in (("target", target, 133.0), ("working_X51006913028", working, binarize_otsu(working)[1])):
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        print("BLACK_FRACTION", name, "threshold", threshold, "pixels_le_threshold", f"{np.mean(gray <= threshold):.4%}",
              "otsu_black_output", f"{np.mean(bw == 0):.4%}")


def contrast_diagnostic():
    path = ROOT / "img" / "X51008142034.jpg"
    bgr = cv2.imread(str(path))
    gray = to_gray(bgr)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    normalized_otsu, threshold = binarize_otsu(clahe)
    ref = reference_text(box_path_for(path))
    for method, image in (("raw", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                          ("otsu", binarize_otsu(gray)[0]),
                          ("clahe_otsu", normalized_otsu),
                          ("adaptive_31_10", binarize_adaptive(gray, 31, 10))):
        data = run_data(image)
        conf, words, _ = confidence_and_words(data)
        print("TARGET_METHOD", method, "otsu_threshold_after_CLAHE", threshold,
              "words", words, "confidence", conf, "CER", f"{cer(ref, hypothesis_text(data)):.4f}")


def evaluate_fallback(rows, threshold):
    by_ticket = {}
    for row in rows:
        by_ticket.setdefault(row["ticket"], {})[row["method"]] = row
    chosen = []
    deltas = []
    applied = 0
    for ticket, methods in by_ticket.items():
        base, adaptive = methods["base"], methods["adaptive"]
        use_adaptive = base["words"] == 0 or base["confidence"] is not None and base["confidence"] < threshold
        result = adaptive if use_adaptive else base
        applied += use_adaptive
        delta = float(result["cer"]) - float(base["cer"])
        deltas.append((delta, ticket, use_adaptive))
        chosen.append(float(result["cer"]))
    base_mean = np.mean([float(m["base"]["cer"]) for m in by_ticket.values()])
    print("FALLBACK_TEST", "conf_below", threshold, "adaptive_applied", applied, "/", len(by_ticket),
          "base_mean_CER", f"{base_mean:.4f}", "fallback_mean_CER", f"{np.mean(chosen):.4f}",
          "better/worse/tie", sum(d < 0 for d,_,_ in deltas), sum(d > 0 for d,_,_ in deltas), sum(d == 0 for d,_,_ in deltas),
          "recovered", sum(use and by_ticket[t]["base"]["words"] == 0 and by_ticket[t]["adaptive"]["words"] > 0 for _,t,use in deltas))
    print("FALLBACK_APPLIED_TICKETS", ",".join(t for _,t,use in deltas if use))


if __name__ == "__main__":
    main()
