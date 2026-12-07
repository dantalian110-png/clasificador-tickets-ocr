"""Pure voting logic that labels one OCR line from the box labels under its words.

Kept free of scikit-learn, OpenCV, Tesseract and dataset paths so it can be
unit-tested on its own.
"""
from collections import Counter

PRIORITY = ("total", "date", "company", "address")
POSITIVE = set(PRIORITY)


def label_ocr_line(words, box_lines):
    """Label one OCR line; return priority/majority labels and conflict details.

    Each word votes for the smallest labeled box containing its center. Ties in
    box area use the lower box index. Ignored boxes do not vote; unmatched words
    vote as 'otro'.
    """
    votes = Counter()
    assigned = []
    for word in words:
        cx, cy = word["cx"], word["cy"]
        containing = [b for b in box_lines
                      if b["xmin"] <= cx < b["xmax"]
                      and b["ymin"] <= cy < b["ymax"]]
        if not containing:
            label = "otro"
        else:
            box = min(containing, key=lambda b: (b["area"], b["index"]))
            label = None if box["ignored"] else box["label"]
        assigned.append(label)
        if label is not None:
            votes[label] += 1

    ignored = bool(assigned) and all(label is None for label in assigned)
    present = [lab for lab in PRIORITY if votes[lab] > 0]
    priority_label = None if ignored else (present[0] if present else "otro")
    non_other = {lab: votes[lab] for lab in PRIORITY if votes[lab] > 0}
    if ignored:
        majority_label = None
    elif non_other:
        max_votes = max(non_other.values())
        majority_label = next(lab for lab in PRIORITY if non_other.get(lab) == max_votes)
    else:
        majority_label = "otro"
    return {
        "priority_label": priority_label,
        "majority_non_other_label": majority_label,
        "ignored": ignored,
        "positive_classes": tuple(present),
        "votes": dict(votes),
        "word_labels": assigned,
    }
