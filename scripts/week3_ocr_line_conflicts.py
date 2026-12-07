"""Assign box labels to OCR words by center and audit mixed-class OCR lines."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json

import cv2
import pandas as pd
import pytesseract
from pytesseract import Output

from ocr_line_labels import label_ocr_line
from week3_align_ocr import TEST, LANG, CONFIG, label_ticket, read_box

BASE = Path(__file__).resolve().parent.parent


def annotated_boxes(ticket, entities):
    boxes = read_box(TEST / "box" / f"{ticket}.txt")
    labels, ignored, _ = label_ticket(boxes, entities)
    for i, (box, lab, ign) in enumerate(zip(boxes, labels, ignored)):
        box["index"] = i
        box["label"] = lab
        box["ignored"] = bool(ign)
        box["area"] = max(1, (box["xmax"] - box["xmin"])
                          * (box["ymax"] - box["ymin"]))
    return boxes


def main():
    conflict_count = 0
    conflict_sets = Counter()
    pair_counts = Counter()
    priority_vs_majority_changes = 0
    total_lines = 0
    examples = []
    tickets = sorted((TEST / "entities").glob("*.txt"))

    for n, entity_path in enumerate(tickets, 1):
        ticket = entity_path.stem
        entities = json.loads(entity_path.read_text(encoding="utf-8"))
        boxes = annotated_boxes(ticket, entities)
        image = cv2.imread(str(TEST / "img" / f"{ticket}.jpg"))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(rgb, lang=LANG, config=CONFIG,
                                         output_type=Output.DICT)
        by_line = defaultdict(list)
        for i, raw_text in enumerate(data["text"]):
            text = str(raw_text).strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                continue
            if not text or conf < 0:
                continue
            x, y = int(data["left"][i]), int(data["top"][i])
            w, h = int(data["width"][i]), int(data["height"][i])
            key = (data["page_num"][i], data["block_num"][i],
                   data["par_num"][i], data["line_num"][i])
            by_line[key].append({"text": text, "cx": x + w / 2,
                                 "cy": y + h / 2, "left": x})

        for words in by_line.values():
            words.sort(key=lambda w: w["left"])
            result = label_ocr_line(words, boxes)
            total_lines += 1
            classes = result["positive_classes"]
            if len(classes) >= 2:
                conflict_count += 1
                conflict_sets[" + ".join(classes)] += 1
                for pair in combinations(classes, 2):
                    pair_counts[" + ".join(pair)] += 1
                if len(examples) < 5:
                    examples.append({"ticket": ticket,
                                     "text": " ".join(w["text"] for w in words),
                                     "classes": classes,
                                     "votes": result["votes"],
                                     "priority": result["priority_label"],
                                     "majority": result["majority_non_other_label"]})
            if result["priority_label"] != result["majority_non_other_label"]:
                priority_vs_majority_changes += 1
        if n % 25 == 0:
            print("CONFLICT_PROGRESS", n, "/", len(tickets), flush=True)

    print("OCR_LINE_COUNT", total_lines)
    print("POSITIVE_CLASS_CONFLICT_LINES", conflict_count)
    print("CONFLICT_CLASS_SETS", dict(conflict_sets))
    print("CONFLICT_PAIR_COUNTS", dict(pair_counts))
    print("PRIORITY_VS_NONOTHER_MAJORITY_CHANGED_LINES", priority_vs_majority_changes)
    print("EXAMPLES", examples)


if __name__ == "__main__":
    main()
