"""Measure whether OCR word centers fall inside missed box date/total boxes."""
from pathlib import Path
import json
from collections import Counter

import cv2
import pandas as pd
import pytesseract
from pytesseract import Output

from week3_align_ocr import TEST, LANG, CONFIG, label_ticket, read_box

BASE = Path(__file__).resolve().parent.parent
raw_lines = pd.read_csv(BASE / "outputs" / "sroie_test_ocr_raw_box_aligned.csv")
missed_by_ticket = {}
for entity_path in sorted((TEST / "entities").glob("*.txt")):
    ticket = entity_path.stem
    entities = json.loads(entity_path.read_text(encoding="utf-8"))
    boxes = read_box(TEST / "box" / f"{ticket}.txt")
    labels, ignored, _ = label_ticket(boxes, entities)
    aligned = raw_lines.loc[raw_lines.ticket_id == ticket]
    covered = set(
        int(r.box_match_index) for r in aligned.itertuples()
        if pd.notna(r.box_match_index) and r.box_overlap_fraction >= .5 and not r.ignored
    )
    missed_by_ticket[ticket] = [
        (i, boxes[i], labels[i]) for i in range(len(boxes))
        if labels[i] in ("total", "date") and not ignored[i] and i not in covered
    ]

word_coverage = Counter()
word_rows = []
tickets = sorted(missed_by_ticket)
for n, ticket in enumerate(tickets, 1):
    image = cv2.imread(str(TEST / "img" / f"{ticket}.jpg"))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(rgb, lang=LANG, config=CONFIG,
                                     output_type=Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        text = str(text).strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not text or conf < 0:
            continue
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        words.append({"text": text, "cx": x + w / 2, "cy": y + h / 2,
                      "conf": conf})
    for box_index, box, label in missed_by_ticket[ticket]:
        inside = [word for word in words
                  if box["xmin"] <= word["cx"] < box["xmax"]
                  and box["ymin"] <= word["cy"] < box["ymax"]]
        if inside:
            word_coverage[(label, "covered")] += 1
        else:
            word_coverage[(label, "uncovered")] += 1
        word_rows.append({"ticket_id": ticket, "box_index": box_index,
                          "label": label,
                          "ocr_words_in_box": " ".join(w["text"] for w in inside),
                          "word_center_covered": bool(inside)})
    if n % 25 == 0:
        print("WORD_PROGRESS", n, "/", len(tickets), flush=True)

pd.DataFrame(word_rows).to_csv(
    BASE / "outputs" / "sroie_test_raw_word_coverage.csv",
    index=False, encoding="utf-8-sig")
for label in ("total", "date"):
    print(label, "missed_boxes", sum(word_coverage[(label, k)] for k in ("covered", "uncovered")),
          "word_center_covered", word_coverage[(label, "covered")],
          "still_uncovered", word_coverage[(label, "uncovered")])
