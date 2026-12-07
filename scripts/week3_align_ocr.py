"""Align OCR lines to fixed test-box labels and bootstrap paired F1 by ticket."""
from pathlib import Path
from collections import defaultdict, Counter
from difflib import SequenceMatcher
import csv
import json

import cv2
import numpy as np
import pandas as pd
import pytesseract
from pytesseract import Output
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ocr_cer import CONFIG, LANG, ROOT
from ocr_preprocess import to_gray
from audit_v1 import label_ticket, norm

BASE = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT.parent
TEST = DATASET_ROOT / "test"
LABELS = ["company", "date", "address", "total", "otro"]
ENTITY_LABELS = ["company", "date", "address", "total"]
BOOTSTRAPS = 2000
SEED = 2026


def read_box(path):
    lines = []
    for raw in path.read_bytes().splitlines():
        if not raw.strip():
            continue
        textline = raw.decode("utf-8", errors="replace")
        parts = textline.split(",", 8)
        nums = list(map(int, parts[:8]))
        xs, ys = nums[0::2], nums[1::2]
        lines.append({"line_index": len(lines), "text": parts[8].strip(),
                      "xmin": min(xs), "xmax": max(xs),
                      "ymin": min(ys), "ymax": max(ys)})
    return lines


def image_to_lines(data):
    words_by_line = defaultdict(list)
    word_count = 0
    for i, (txt, raw_conf) in enumerate(zip(data["text"], data["conf"])):
        try:
            conf = float(raw_conf)
        except (ValueError, TypeError):
            continue
        txt = str(txt).strip()
        if conf < 0 or not txt:
            continue
        word_count += 1
        key = (data["page_num"][i], data["block_num"][i],
               data["par_num"][i], data["line_num"][i])
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        words_by_line[key].append({"text": txt, "xmin": x, "xmax": x+w,
                                   "ymin": y, "ymax": y+h, "conf": conf})
    lines = []
    for words in words_by_line.values():
        words.sort(key=lambda z: z["xmin"])
        lines.append({"line_index": len(lines),
                      "text": " ".join(w["text"] for w in words),
                      "xmin": min(w["xmin"] for w in words),
                      "xmax": max(w["xmax"] for w in words),
                      "ymin": min(w["ymin"] for w in words),
                      "ymax": max(w["ymax"] for w in words),
                      "word_count": len(words),
                      "mean_confidence": sum(w["conf"] for w in words)/len(words)})
    return lines, word_count


def overlap_ocr_fraction(ocr, box):
    ix = max(0, min(ocr["xmax"], box["xmax"]) - max(ocr["xmin"], box["xmin"]))
    iy = max(0, min(ocr["ymax"], box["ymax"]) - max(ocr["ymin"], box["ymin"]))
    inter = ix * iy
    area = max(1, (ocr["xmax"] - ocr["xmin"]) * (ocr["ymax"] - ocr["ymin"]))
    return inter / area


def align_lines(ocr_lines, box_lines, box_labels, box_ignored):
    """Map OCR line to box line with max intersection / OCR-line area >= 0.5."""
    matched_box = set()
    aligned = []
    for ocr in ocr_lines:
        best_idx, best_ratio = None, 0.0
        for j, box in enumerate(box_lines):
            ratio = overlap_ocr_fraction(ocr, box)
            if ratio > best_ratio:
                best_idx, best_ratio = j, ratio
        if best_idx is None or best_ratio < .50:
            target, ignored = "otro", False
        else:
            matched_box.add(best_idx)
            target, ignored = box_labels[best_idx], bool(box_ignored[best_idx])
        aligned.append({**ocr, "label": target, "ignored": ignored,
                        "box_match_index": best_idx,
                        "box_overlap_fraction": best_ratio})
    missed = Counter()
    for j, (label, ignored) in enumerate(zip(box_labels, box_ignored)):
        if not ignored and label in ENTITY_LABELS and j not in matched_box:
            missed[label] += 1
    return aligned, missed


def run_ocr(image, mode):
    if mode == "raw":
        input_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        gray = to_gray(image)
        input_image = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 101, 15
        )
    return pytesseract.image_to_data(input_image, lang=LANG,
                                     config=CONFIG, output_type=Output.DICT)


def shared_company(company, train_names):
    key = norm(company)
    for tr in train_names:
        if min(len(key), len(tr)) / max(1, max(len(key), len(tr))) < .81:
            continue
        if SequenceMatcher(None, key, tr).ratio() >= .9:
            return True
    return False


def class_score(rows, model):
    eligible = [r for r in rows if not r["ignored"]]
    y = [r["label"] for r in eligible]
    pred = model.predict([r["text"] for r in eligible]) if eligible else []
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0), eligible, pred


def main():
    train = pd.read_csv(BASE / "outputs" / "sroie_train_lines_v1.csv")
    train = train.loc[~train["ignored"]].copy()
    train["text"] = train["text"].fillna("").astype(str)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))),
        ("clf", LinearSVC(C=1.0, max_iter=5000)),
    ]).fit(train["text"], train["label"])
    train_names = {norm(json.loads(p.read_text(encoding="utf-8")).get("company", ""))
                   for p in (DATASET_ROOT / "train" / "entities").glob("*.txt")}

    all_rows = {mode: [] for mode in ("raw", "adaptive_101_15")}
    missed_by_mode = {mode: Counter() for mode in all_rows}
    box_support = Counter()
    zero_words = Counter()
    shared_flag = {}
    tickets = sorted((TEST / "entities").glob("*.txt"))

    for i, entity_path in enumerate(tickets, 1):
        ticket = entity_path.stem
        entities = json.loads(entity_path.read_text(encoding="utf-8"))
        shared = shared_company(entities.get("company", ""), train_names)
        shared_flag[ticket] = shared
        box_lines = read_box(TEST / "box" / f"{ticket}.txt")
        box_labels, box_ignored, _ = label_ticket(box_lines, entities)
        for lab, ign in zip(box_labels, box_ignored):
            if not ign:
                box_support[lab] += 1

        image_path = TEST / "img" / f"{ticket}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        for mode in all_rows:
            data = run_ocr(image, mode)
            ocr_lines, recognized_words = image_to_lines(data)
            if recognized_words == 0:
                zero_words[mode] += 1
            aligned, missed = align_lines(ocr_lines, box_lines, box_labels, box_ignored)
            missed_by_mode[mode].update(missed)
            for line in aligned:
                all_rows[mode].append({
                    "ticket_id": ticket, "line_index": line["line_index"],
                    "text": line["text"], "label": line["label"],
                    "ignored": line["ignored"], "company_shared": shared,
                    "xmin": line["xmin"], "ymin": line["ymin"],
                    "xmax": line["xmax"], "ymax": line["ymax"],
                    "word_count": line["word_count"],
                    "mean_confidence": line["mean_confidence"],
                    "box_match_index": line["box_match_index"],
                    "box_overlap_fraction": line["box_overlap_fraction"],
                })
        if i % 10 == 0:
            print("ALIGN_PROGRESS", i, "/", len(tickets), flush=True)

    # Save aligned outputs and compute predictions once per mode.
    frames = {}
    out_dir = BASE / "outputs"
    for mode, rows in all_rows.items():
        frame = pd.DataFrame(rows)
        mask = ~frame["ignored"].astype(bool)
        frame["prediction"] = ""
        frame.loc[mask, "prediction"] = model.predict(frame.loc[mask, "text"].fillna("").astype(str))
        frame.to_csv(out_dir / f"sroie_test_ocr_{mode}_box_aligned.csv",
                     index=False, encoding="utf-8-sig")
        frames[mode] = frame
        eligible = frame.loc[mask]
        print("MODE", mode, "lines", len(frame), "ignored", int((~mask).sum()),
              "evaluated", len(eligible), "zero_word_tickets", zero_words[mode],
              "supports", eligible["label"].value_counts().to_dict(),
              "macro_f1", f1_score(eligible["label"], eligible["prediction"],
                                    labels=LABELS, average="macro", zero_division=0))
        print("REPORT\n", classification_report(eligible["label"], eligible["prediction"],
                                                 labels=LABELS, zero_division=0, digits=4))
        print("BOX_NONOTHER_UNCOVERED", dict(missed_by_mode[mode]))
        for subset, sub in (("shared", eligible[eligible.company_shared]),
                            ("unshared", eligible[~eligible.company_shared])):
            print("SUBSET", mode, subset, "n", len(sub),
                  "macro_f1", f1_score(sub.label, sub.prediction, labels=LABELS,
                                        average="macro", zero_division=0))

    # Predict before measuring this rule: activate adaptive only for a ticket
    # where raw OCR recognized zero valid words.
    raw_zero_tickets = set()
    for ticket in shared_flag:
        subset = frames["raw"].loc[frames["raw"].ticket_id == ticket]
        if subset.empty:
            raw_zero_tickets.add(ticket)
    fallback_rows = []
    raw_rows = all_rows["raw"]
    adaptive_by_ticket = defaultdict(list)
    for row in all_rows["adaptive_101_15"]:
        adaptive_by_ticket[row["ticket_id"]].append(row)
    for row in raw_rows:
        if row["ticket_id"] not in raw_zero_tickets:
            fallback_rows.append(row)
    for ticket in raw_zero_tickets:
        fallback_rows.extend(adaptive_by_ticket[ticket])
    fallback_frame = pd.DataFrame(fallback_rows)
    fmask = ~fallback_frame["ignored"].astype(bool)
    fallback_frame["prediction"] = ""
    fallback_frame.loc[fmask, "prediction"] = model.predict(
        fallback_frame.loc[fmask, "text"].fillna("").astype(str)
    )
    fallback_f1 = f1_score(fallback_frame.loc[fmask, "label"], fallback_frame.loc[fmask, "prediction"],
                           labels=LABELS, average="macro", zero_division=0)
    raw_f1 = f1_score(frames["raw"].loc[~frames["raw"].ignored, "label"],
                      frames["raw"].loc[~frames["raw"].ignored, "prediction"],
                      labels=LABELS, average="macro", zero_division=0)
    fallback_frame.to_csv(out_dir / "sroie_test_ocr_zero_fallback_box_aligned.csv",
                          index=False, encoding="utf-8-sig")
    print("ZERO_FALLBACK", "triggered", len(raw_zero_tickets), sorted(raw_zero_tickets),
          "raw_macro", raw_f1, "fallback_macro", fallback_f1)

    # Paired ticket bootstrap: same sampled ticket IDs for raw and adaptive.
    ticket_ids = sorted(shared_flag)
    rows_by_mode_ticket = {
        mode: {ticket: group.to_dict("records")
               for ticket, group in frame.groupby("ticket_id")}
        for mode, frame in frames.items()
    }
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(BOOTSTRAPS):
        sample_ids = rng.choice(ticket_ids, size=len(ticket_ids), replace=True)
        scores = {}
        for mode in ("raw", "adaptive_101_15"):
            sample_rows = [row for ticket in sample_ids
                           for row in rows_by_mode_ticket[mode][ticket]
                           if not row["ignored"]]
            y = [row["label"] for row in sample_rows]
            # Predictions are fixed once above; bootstrap resamples ticket-level
            # (y, prediction) pairs, not model fits or vectorizer vocabularies.
            pred = [row["prediction"] for row in sample_rows]
            scores[mode] = f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)
        deltas.append(scores["adaptive_101_15"] - scores["raw"])
    raw_full = f1_score(frames["raw"].loc[~frames["raw"].ignored, "label"],
                        frames["raw"].loc[~frames["raw"].ignored, "prediction"],
                        labels=LABELS, average="macro", zero_division=0)
    adapt_full = f1_score(frames["adaptive_101_15"].loc[~frames["adaptive_101_15"].ignored, "label"],
                          frames["adaptive_101_15"].loc[~frames["adaptive_101_15"].ignored, "prediction"],
                          labels=LABELS, average="macro", zero_division=0)
    print("PAIRED_BOOTSTRAP", BOOTSTRAPS, "seed", SEED,
          "delta_adaptive_minus_raw", adapt_full - raw_full,
          "CI95", np.quantile(deltas, [.025, .975]).tolist())
    print("BOX_SUPPORT", dict(box_support), "tickets", len(tickets),
          "shared", sum(shared_flag.values()), "unshared", len(tickets)-sum(shared_flag.values()))


if __name__ == "__main__":
    main()
