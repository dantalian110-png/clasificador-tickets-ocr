"""Count OCR lines mixing words assigned to ignored and nonignored boxes."""
from collections import Counter, defaultdict
from pathlib import Path
import json

import cv2
import pandas as pd

from week3_align_ocr import TEST, label_ticket, read_box, run_ocr

BASE = Path(__file__).resolve().parent.parent


def annotated_boxes(ticket, entities):
    boxes = read_box(TEST / "box" / f"{ticket}.txt")
    labels, ignored, _ = label_ticket(boxes, entities)
    for i, (box, label, is_ignored) in enumerate(zip(boxes, labels, ignored)):
        box.update({
            "index": i,
            "label": label,
            "ignored": bool(is_ignored),
            "area": max(1, (box["xmax"] - box["xmin"])
                        * (box["ymax"] - box["ymin"])),
        })
    return boxes


def word_ignore_state(word, boxes):
    cx = word["left"] + word["width"] / 2
    cy = word["top"] + word["height"] / 2
    containing = [b for b in boxes
                  if b["xmin"] <= cx < b["xmax"]
                  and b["ymin"] <= cy < b["ymax"]]
    if not containing:
        return False
    box = min(containing, key=lambda b: (b["area"], b["index"]))
    return box["ignored"]


def main():
    counts = {mode: Counter() for mode in ("raw", "adaptive_101_15")}
    examples = {mode: [] for mode in counts}
    entity_files = sorted((TEST / "entities").glob("*.txt"))
    for ticket_num, entity_path in enumerate(entity_files, 1):
        ticket = entity_path.stem
        entities = json.loads(entity_path.read_text(encoding="utf-8"))
        boxes = annotated_boxes(ticket, entities)
        image = cv2.imread(str(TEST / "img" / f"{ticket}.jpg"))
        for mode in counts:
            data = run_ocr(image, mode)
            states_by_line = defaultdict(list)
            texts_by_line = defaultdict(list)
            for i, raw_text in enumerate(data["text"]):
                text = str(raw_text).strip()
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    continue
                if not text or conf < 0:
                    continue
                key = (data["page_num"][i], data["block_num"][i],
                       data["par_num"][i], data["line_num"][i])
                word = {"left": int(data["left"][i]),
                        "top": int(data["top"][i]),
                        "width": int(data["width"][i]),
                        "height": int(data["height"][i])}
                states_by_line[key].append(word_ignore_state(word, boxes))
                texts_by_line[key].append(text)
            counts[mode]["ocr_lines"] += len(states_by_line)
            for key, states in states_by_line.items():
                if states and all(states):
                    counts[mode]["all_words_ignored"] += 1
                elif any(states) and not all(states):
                    counts[mode]["partially_ignored"] += 1
                    if len(examples[mode]) < 10:
                        examples[mode].append((ticket, " ".join(texts_by_line[key])))
        if ticket_num % 25 == 0:
            print("PARTIAL_PROGRESS", ticket_num, "/", len(entity_files), flush=True)

    for mode, result in counts.items():
        print(mode, dict(result))
        print(mode, "partial_examples", examples[mode])


if __name__ == "__main__":
    main()
