from pathlib import Path
from collections import defaultdict
from statistics import median
import random
import sys

import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".pip_lib"))
from rapidfuzz.distance import Levenshtein

from dataset_paths import get_sroie_root

ROOT = get_sroie_root() / "train"
LANG = "eng"
CONFIG = "--psm 3"


def run_ocr(path, config=""):
    """Run Tesseract once and return its complete image_to_data dictionary."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return pytesseract.image_to_data(
        rgb, lang=LANG, config=config, output_type=Output.DICT
    )


def box_path_for(image_path):
    """Find the SROIE box annotation paired with an image path."""
    image_path = Path(image_path)
    return ROOT / "box" / f"{image_path.stem}.txt"


def normalize_text(text):
    return " ".join(str(text).upper().split())


def box_height(line):
    return max(1, line["ymax"] - line["ymin"])


def y_center(line):
    return (line["ymin"] + line["ymax"]) / 2


def same_row(a, b):
    overlap = max(0, min(a["ymax"], b["ymax"]) - max(a["ymin"], b["ymin"]))
    return overlap >= max(5, 0.5 * min(box_height(a), box_height(b)))


def representative(row):
    return {
        "ymin": median(line["ymin"] for line in row),
        "ymax": median(line["ymax"] for line in row),
        "xmin": median(line["xmin"] for line in row),
        "xmax": median(line["xmax"] for line in row),
    }


def geometric_rows(lines):
    """Cluster boxes by same_row, then sort rows top-to-bottom and boxes left-to-right."""
    rows = []
    for line in sorted(lines, key=lambda z: (y_center(z), z["xmin"])):
        matches = []
        for row_index, row in enumerate(rows):
            anchor = representative(row)
            if same_row(line, anchor):
                matches.append((abs(y_center(line) - y_center(anchor)), row_index))
        if matches:
            rows[min(matches)[1]].append(line)
        else:
            rows.append([line])
    rows.sort(key=lambda row: median(y_center(line) for line in row))
    for row in rows:
        row.sort(key=lambda line: (line["xmin"], y_center(line)))
    return rows


def reference_text(box_path):
    lines = []
    for raw in box_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split(",", 8)
        coords = list(map(int, parts[:8]))
        xs, ys = coords[0::2], coords[1::2]
        lines.append({
            "text": parts[8].strip(),
            "xmin": min(xs), "xmax": max(xs),
            "ymin": min(ys), "ymax": max(ys),
        })
    ordered = [line["text"] for row in geometric_rows(lines) for line in row]
    return normalize_text(" ".join(ordered))


def ocr_lines(data):
    """Rebuild Tesseract lines from hierarchy IDs and word boxes."""
    grouped = defaultdict(list)
    for i, (text, raw_conf) in enumerate(zip(data["text"], data["conf"])):
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        text = str(text).strip()
        if conf < 0 or not text:
            continue
        key = (
            data["page_num"][i], data["block_num"][i],
            data["par_num"][i], data["line_num"][i],
        )
        left, top = int(data["left"][i]), int(data["top"][i])
        width, height = int(data["width"][i]), int(data["height"][i])
        grouped[key].append({
            "text": text, "xmin": left, "xmax": left + width,
            "ymin": top, "ymax": top + height,
        })

    lines = []
    for words in grouped.values():
        words.sort(key=lambda word: word["xmin"])
        lines.append({
            "text": " ".join(word["text"] for word in words),
            "xmin": min(word["xmin"] for word in words),
            "xmax": max(word["xmax"] for word in words),
            "ymin": min(word["ymin"] for word in words),
            "ymax": max(word["ymax"] for word in words),
        })
    ordered = [line["text"] for row in geometric_rows(lines) for line in row]
    return ordered


def hypothesis_text(data):
    return normalize_text(" ".join(ocr_lines(data)))


def confidence_and_words(data):
    values = []
    for text, raw_conf in zip(data["text"], data["conf"]):
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf >= 0 and str(text).strip():
            values.append(conf)
    if not values:
        return None, 0, 0
    return sum(values) / len(values), len(values), sum(v == 0 for v in values)


def edit_distance(a, b):
    """Levenshtein distance using one dynamic-programming row."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,       # insertion
                previous[j] + 1,       # deletion
                previous[j - 1] + (ca != cb),  # match or substitution
            ))
        previous = current
    return previous[-1]


def cer(reference, hypothesis):
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def verify_cer_example():
    ref, hyp = "TOTAL: 9.00", "T0TAL 9.00"
    ours = edit_distance(ref, hyp)
    library = Levenshtein.distance(ref, hyp)
    assert ours == library == 2
    print("cer_check", ours, "/", len(ref), "=", cer(ref, hyp), "rapidfuzz_distance", library)


if __name__ == "__main__":
    verify_cer_example()
    paths = sorted((ROOT / "img").glob("*.jpg"))
    sample = random.Random(2026).sample(paths, 30)
    rows = []
    for path in sample:
        data = run_ocr(path, config=CONFIG)
        conf, words, zero_conf = confidence_and_words(data)
        ref = reference_text(ROOT / "box" / f"{path.stem}.txt")
        hyp = hypothesis_text(data)
        rows.append((path.stem, conf, words, zero_conf, cer(ref, hyp)))

    print("ticket_id,mean_confidence,valid_words,zero_conf_words,CER")
    for ticket, conf, words, zeros, score in rows:
        print(f"{ticket},{'' if conf is None else f'{conf:.4f}'},{words},{zeros},{score:.4f}")

    paired = [(conf, score) for _, conf, _, _, score in rows if conf is not None]
    rho, p_value = spearmanr([a for a, _ in paired], [b for _, b in paired])
    print("images", len(rows), "ocr_failures", sum(words == 0 for _, _, words, _, _ in rows))
    print("spearman_n", len(paired), "rho", rho, "p_value", p_value)
