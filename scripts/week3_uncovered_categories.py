"""Classify box date/total lines missed by the raw OCR line mapping."""
from pathlib import Path
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation

import pandas as pd

from week3_align_ocr import TEST, label_ticket, read_box

BASE = Path(__file__).resolve().parent.parent
raw = pd.read_csv(BASE / "outputs" / "sroie_test_ocr_raw_box_aligned.csv")
counts = {lab: Counter() for lab in ("total", "date")}
group_b_reads = Counter()
all_uncovered = {lab: [] for lab in counts}

def intersection(a, b):
    w = max(0, min(a["xmax"], b["xmax"]) - max(a["xmin"], b["xmin"]))
    h = max(0, min(a["ymax"], b["ymax"]) - max(a["ymin"], b["ymin"]))
    return w * h

def area(box):
    return max(1, (box["xmax"] - box["xmin"]) * (box["ymax"] - box["ymin"]))

def numeric_values(text):
    out = []
    for s in re.findall(r"(?<!\d)\d[\d,]*\.\d{1,2}(?!\d)", str(text)):
        try:
            out.append(Decimal(s.replace(",", "")))
        except InvalidOperation:
            pass
    return out

for entity_path in sorted((TEST / "entities").glob("*.txt")):
    ticket = entity_path.stem
    entities = json.loads(entity_path.read_text(encoding="utf-8"))
    boxes = read_box(TEST / "box" / f"{ticket}.txt")
    labels, ignored, _ = label_ticket(boxes, entities)
    ocr = raw.loc[raw.ticket_id == ticket]
    covered = set(
        int(r.box_match_index) for r in ocr.itertuples()
        if pd.notna(r.box_match_index) and r.box_overlap_fraction >= .5 and not r.ignored
    )
    ocr_boxes = [
        {"text": str(r.text), "xmin": int(r.xmin), "xmax": int(r.xmax),
         "ymin": int(r.ymin), "ymax": int(r.ymax)} for r in ocr.itertuples()
    ]
    for j, (label, ign) in enumerate(zip(labels, ignored)):
        if ign or label not in counts or j in covered:
            continue
        box = boxes[j]
        candidates = [(intersection(box, o), o) for o in ocr_boxes]
        inter, best = max(candidates, key=lambda pair: pair[0], default=(0, None))
        if inter == 0:
            category = "a_no_intersection"
            f_ocr = f_box = 0.0
        else:
            f_ocr = inter / area(best)
            f_box = inter / area(box)
            category = "b_wide_ocr_line" if f_ocr < .5 and f_box >= .5 else "c_other"
        counts[label][category] += 1
        record = {"ticket": ticket, "box_index": j, "box": box,
                  "ocr_text": None if best is None else best["text"],
                  "intersection": inter, "frac_ocr": f_ocr, "frac_box": f_box,
                  "category": category}
        all_uncovered[label].append(record)
        if label == "total" and category == "b_wide_ocr_line":
            expected = numeric_values(box["text"])
            observed = numeric_values(record["ocr_text"])
            correct = bool(expected and any(value in observed for value in expected))
            group_b_reads["correct" if correct else "incorrect_or_not_read"] += 1

for label in ("total", "date"):
    print(label, dict(counts[label]), "sum", sum(counts[label].values()))
print("total_group_b_numeric_read", dict(group_b_reads))
for ticket in ("X51007339638", "X51007339121", "X51007339134"):
    records = [r for r in all_uncovered["total"] if r["ticket"] == ticket]
    print("FOCUS", ticket, records)

pd.DataFrame([
    {"ticket_id": r["ticket"], "box_index": r["box_index"], "label": label,
     "category": r["category"], "ocr_text": r["ocr_text"],
     "intersection_over_ocr": r["frac_ocr"],
     "intersection_over_box": r["frac_box"]}
    for label, records in all_uncovered.items() for r in records
]).to_csv(BASE / "outputs" / "sroie_test_raw_uncovered_categories.csv",
          index=False, encoding="utf-8-sig")
