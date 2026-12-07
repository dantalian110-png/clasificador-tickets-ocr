"""Tune a small adaptive-threshold grid, then evaluate once on fresh seed 2029."""
from pathlib import Path
import csv
import random

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

from ocr_cer import CONFIG, ROOT, box_path_for, cer, confidence_and_words, hypothesis_text, reference_text
from ocr_preprocess_audit import get_samples
from ocr_preprocess import to_gray

OUT = Path(__file__).resolve().parent.parent / "outputs"
GRID = [(b, c) for b in (31, 51, 101) for c in (5, 10, 15)]


def evaluate_one(path, prepared):
    data = pytesseract.image_to_data(prepared, lang="eng", config=CONFIG, output_type=Output.DICT)
    conf, words, zeros = confidence_and_words(data)
    ref = reference_text(box_path_for(path))
    return {"ticket": path.stem, "cer": cer(ref, hypothesis_text(data)),
            "confidence": conf, "words": words, "zero_conf_words": zeros}


def get_fresh_2029():
    all_paths = sorted((ROOT / "img").glob("*.jpg"))
    a, b, c = get_samples()
    old = {p.stem for p in (*a, *b, *c)}
    return random.Random(2029).sample([p for p in all_paths if p.stem not in old], 30)


def main():
    sample_a, sample_b, _ = get_samples()
    train_valid = [("2026", p) for p in sample_a] + [("2027", p) for p in sample_b]
    base_rows = {}
    for file in ("ocr_preprocess_tuning_2026.csv", "ocr_preprocess_previous_holdout_2027.csv"):
        with (OUT / file).open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["method"] == "base":
                    base_rows[r["ticket"]] = r

    all_grid_rows = []
    means = []
    for block_size, c_value in GRID:
        rows = []
        for i, (fold, path) in enumerate(train_valid, 1):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise FileNotFoundError(path)
            gray = to_gray(bgr)
            prepared = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block_size, c_value
            )
            row = evaluate_one(path, prepared)
            row.update({"sample": fold, "blockSize": block_size, "C": c_value})
            rows.append(row)
            if i % 10 == 0:
                print("grid_progress", block_size, c_value, i, "/60", flush=True)
        all_grid_rows.extend(rows)
        by_sample = {
            sample: [r for r in rows if r["sample"] == sample]
            for sample in ("2026", "2027")
        }
        scores = {sample: np.mean([r["cer"] for r in rr]) for sample, rr in by_sample.items()}
        pooled = np.mean([r["cer"] for r in rows])
        pair = [(float(base_rows[r["ticket"]]["cer"]), r) for r in rows]
        better = sum(r["cer"] < base for base, r in pair)
        worse = sum(r["cer"] > base for base, r in pair)
        tie = len(pair) - better - worse
        mean_conf = np.mean([r["confidence"] for r in rows if r["confidence"] is not None])
        mean_words = np.mean([r["words"] for r in rows])
        means.append((pooled, block_size, c_value))
        print("GRID", block_size, c_value,
              "CER_2026", f"{scores['2026']:.4f}", "CER_2027", f"{scores['2027']:.4f}",
              "CER_pooled", f"{pooled:.4f}", "better/worse/tie", better, worse, tie,
              "mean_conf", f"{mean_conf:.2f}", "mean_words", f"{mean_words:.1f}", flush=True)
    OUT.mkdir(exist_ok=True)
    with (OUT / "ocr_adaptive_grid_2026_2027.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_grid_rows[0]))
        w.writeheader(); w.writerows(all_grid_rows)

    _, winner_bs, winner_c = min(means)
    print("WINNER", winner_bs, winner_c, "mean_CER_2026_2027", f"{min(means)[0]:.4f}")
    fresh = get_fresh_2029()
    print("FRESH_2029_IDS", ",".join(p.stem for p in fresh))
    final_rows = []
    for i, path in enumerate(fresh, 1):
        bgr = cv2.imread(str(path)); gray = to_gray(bgr)
        base_input = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        data_base = pytesseract.image_to_data(base_input, lang="eng", config=CONFIG, output_type=Output.DICT)
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, winner_bs, winner_c)
        data_adapt = pytesseract.image_to_data(adaptive, lang="eng", config=CONFIG, output_type=Output.DICT)
        ref = reference_text(box_path_for(path))
        for method, data in (("base", data_base), ("adaptive_winner", data_adapt)):
            conf, words, zeros = confidence_and_words(data)
            final_rows.append({"ticket": path.stem, "method": method,
                               "cer": cer(ref, hypothesis_text(data)), "confidence": conf,
                               "words": words, "zero_conf_words": zeros})
        print("final_progress", i, "/30", flush=True)
    with (OUT / "ocr_adaptive_winner_test_2029.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(final_rows[0])); w.writeheader(); w.writerows(final_rows)
    paired = {}
    for r in final_rows: paired.setdefault(r["ticket"], {})[r["method"]] = r
    deltas = [m["adaptive_winner"]["cer"] - m["base"]["cer"] for m in paired.values()]
    common = [(m["base"], m["adaptive_winner"]) for m in paired.values()
              if m["base"]["words"] and m["adaptive_winner"]["words"]]
    print("FINAL_2029", "winner", winner_bs, winner_c,
          "base_words", sum(m["base"]["words"] > 0 for m in paired.values()),
          "adapt_words", sum(m["adaptive_winner"]["words"] > 0 for m in paired.values()),
          "base_CER", f"{np.mean([m['base']['cer'] for m in paired.values()]):.4f}",
          "adapt_CER", f"{np.mean([m['adaptive_winner']['cer'] for m in paired.values()]):.4f}",
          "better/worse/tie", sum(x < 0 for x in deltas), sum(x > 0 for x in deltas), sum(x == 0 for x in deltas),
          "mean_conf_pairs", f"{np.mean([x['confidence'] for x,_ in common]):.2f}->{np.mean([y['confidence'] for _,y in common]):.2f}")


if __name__ == "__main__":
    main()
