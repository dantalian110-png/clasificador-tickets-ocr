"""Inspect box positives missed by the raw OCR line-alignment threshold."""
from pathlib import Path
import json
import random

import pandas as pd

from week3_align_ocr import TEST, align_lines, label_ticket, read_box


BASE = Path(__file__).resolve().parent.parent
raw = pd.read_csv(BASE / "outputs" / "sroie_test_ocr_raw_box_aligned.csv")
missed_rows = {"total": [], "date": []}
counts = {"total": 0, "date": 0}

for entity_path in sorted((TEST / "entities").glob("*.txt")):
    ticket = entity_path.stem
    entities = json.loads(entity_path.read_text(encoding="utf-8"))
    boxes = read_box(TEST / "box" / f"{ticket}.txt")
    labels, ignored, _ = label_ticket(boxes, entities)
    ocr = raw.loc[raw.ticket_id == ticket]
    covered = set(
        int(r.box_match_index)
        for r in ocr.itertuples()
        if pd.notna(r.box_match_index)
        and r.box_overlap_fraction >= 0.50
        and not r.ignored
    )
    ocr_boxes = [
        {"text": str(r.text), "xmin": int(r.xmin), "xmax": int(r.xmax),
         "ymin": int(r.ymin), "ymax": int(r.ymax)}
        for r in ocr.itertuples()
    ]
    for i, (label, is_ignored) in enumerate(zip(labels, ignored)):
        if is_ignored or label not in missed_rows or i in covered:
            continue
        counts[label] += 1
        box = boxes[i]
        best = None
        best_intersection = 0
        for candidate in ocr_boxes:
            ix = max(0, min(candidate["xmax"], box["xmax"])
                     - max(candidate["xmin"], box["xmin"]))
            iy = max(0, min(candidate["ymax"], box["ymax"])
                     - max(candidate["ymin"], box["ymin"]))
            inter = ix * iy
            if inter > best_intersection:
                best, best_intersection = candidate, inter
        if best is None:
            candidate_info = None
            frac_ocr = frac_box = 0.0
        else:
            ocr_area = max(1, (best["xmax"] - best["xmin"])
                           * (best["ymax"] - best["ymin"]))
            box_area = max(1, (box["xmax"] - box["xmin"])
                           * (box["ymax"] - box["ymin"]))
            frac_ocr = best_intersection / ocr_area
            frac_box = best_intersection / box_area
            candidate_info = best
        missed_rows[label].append({
            "ticket": ticket, "box_index": i, "box": box,
            "candidate": candidate_info, "intersection": best_intersection,
            "frac_ocr": frac_ocr, "frac_box": frac_box,
        })

print("MISSED_COUNTS", counts)
rng = random.Random(2026)
for label in ("total", "date"):
    sample = rng.sample(missed_rows[label], min(10, len(missed_rows[label])))
    print(f"SAMPLE {label} n={len(sample)} (uniform sample, seed=2026)")
    for row in sample:
        b = row["box"]
        o = row["candidate"]
        print({
            "ticket": row["ticket"], "box_index_0based": row["box_index"],
            "box_text": b["text"],
            "box_xyxy": (b["xmin"], b["ymin"], b["xmax"], b["ymax"]),
            "ocr_text": None if o is None else o["text"],
            "ocr_xyxy": None if o is None else
                (o["xmin"], o["ymin"], o["xmax"], o["ymax"]),
            "intersection_px2": row["intersection"],
            "intersection/ocr_area": round(row["frac_ocr"], 4),
            "intersection/box_area": round(row["frac_box"], 4),
        })
