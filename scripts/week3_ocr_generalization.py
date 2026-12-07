"""Train on annotated box lines; compare raw and adaptive OCR on official test."""
from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
import csv
import json
import re

import cv2
import pandas as pd
import pytesseract
from pytesseract import Output
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ocr_cer import CONFIG, LANG, ROOT
from ocr_preprocess import to_gray
from audit_v1 import label_ticket, norm


BASE = Path(__file__).resolve().parent.parent
TRAIN_CSV = BASE / "outputs" / "sroie_train_lines_v1.csv"
DATASET_ROOT = ROOT.parent
TEST_ROOT = DATASET_ROOT / "test"
LABELS = ["company", "date", "address", "total", "otro"]


def read_lines(data):
    """Reconstruct visual text lines from Tesseract word hierarchy and boxes."""
    grouped = defaultdict(list)
    for i, (text, raw_conf) in enumerate(zip(data["text"], data["conf"])):
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        text = str(text).strip()
        if conf < 0 or not text:
            continue
        key = (data["page_num"][i], data["block_num"][i],
               data["par_num"][i], data["line_num"][i])
        x, y = int(data["left"][i]), int(data["top"][i])
        w, h = int(data["width"][i]), int(data["height"][i])
        grouped[key].append({"text": text, "xmin": x, "xmax": x+w,
                             "ymin": y, "ymax": y+h, "conf": conf})
    out = []
    for words in grouped.values():
        words.sort(key=lambda z: z["xmin"])
        out.append({
            "line_index": len(out),
            "text": " ".join(w["text"] for w in words),
            "xmin": min(w["xmin"] for w in words),
            "xmax": max(w["xmax"] for w in words),
            "ymin": min(w["ymin"] for w in words),
            "ymax": max(w["ymax"] for w in words),
            "word_count": len(words),
            "mean_confidence": sum(w["conf"] for w in words) / len(words),
        })
    return sorted(out, key=lambda z: (z["ymin"], z["xmin"], z["line_index"]))


def is_shared(company, train_companies):
    key = norm(company)
    for train_name in train_companies:
        if min(len(key), len(train_name)) / max(1, max(len(key), len(train_name))) < .81:
            continue
        if SequenceMatcher(None, key, train_name).ratio() >= .9:
            return True
    return False


def ocr_image(image, mode):
    if mode == "raw":
        # Match the established image_to_data baseline path.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif mode == "adaptive_101_15":
        image = cv2.adaptiveThreshold(
            to_gray(image), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 101, 15
        )
    return pytesseract.image_to_data(
        image, lang=LANG, config=CONFIG, output_type=Output.DICT
    )


def main():
    train = pd.read_csv(TRAIN_CSV)
    train = train.loc[~train["ignored"]].copy()
    train["text"] = train["text"].fillna("").astype(str)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))),
        ("clf", LinearSVC(C=1.0, max_iter=5000)),
    ])
    model.fit(train["text"], train["label"])
    print("TRAIN_LINES", len(train), "supports", train["label"].value_counts().to_dict())

    train_companies = {
        norm(json.loads(p.read_text(encoding="utf-8")).get("company", ""))
        for p in (DATASET_ROOT / "train" / "entities").glob("*.txt")
    }
    all_records = {mode: [] for mode in ("raw", "adaptive_101_15")}
    test_tickets = sorted((TEST_ROOT / "entities").glob("*.txt"))
    shared_flags = {}

    for ticket_num, entity_path in enumerate(test_tickets, 1):
        ticket = entity_path.stem
        entities = json.loads(entity_path.read_text(encoding="utf-8"))
        shared = is_shared(entities.get("company", ""), train_companies)
        shared_flags[ticket] = shared
        image_path = TEST_ROOT / "img" / f"{ticket}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        for mode in all_records:
            data = ocr_image(image, mode)
            lines = read_lines(data)
            labels, ignored, diag = label_ticket(lines, entities)
            for line, label, skip in zip(lines, labels, ignored):
                all_records[mode].append({
                    "ticket_id": ticket,
                    "line_index": line["line_index"],
                    "text": line["text"],
                    "label": label,
                    "ignored": bool(skip),
                    "company_shared": shared,
                    "word_count": line["word_count"],
                    "mean_confidence": line["mean_confidence"],
                    "reliable_total_ticket": diag["reliable_total"],
                })

        if ticket_num % 10 == 0:
            print("OCR_PROGRESS", ticket_num, "/", len(test_tickets), flush=True)

    out_dir = BASE / "outputs"
    out_dir.mkdir(exist_ok=True)
    for mode, records in all_records.items():
        path = out_dir / f"sroie_test_ocr_{mode}_labeled.csv"
        frame = pd.DataFrame(records)
        eligible_mask = ~frame["ignored"]
        frame["prediction"] = ""
        frame.loc[eligible_mask, "prediction"] = model.predict(
            frame.loc[eligible_mask, "text"].fillna("").astype(str)
        )
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        eligible = frame.loc[eligible_mask].copy()
        eligible["pred"] = eligible["prediction"]
        print("\nMODE", mode,
              "tickets", len(shared_flags), "shared", sum(shared_flags.values()),
              "lines", len(frame), "ignored", int(frame["ignored"].sum()),
              "evaluated", len(eligible), "supports", eligible["label"].value_counts().to_dict(),
              "reliable_total_tickets", int(frame.groupby("ticket_id")["reliable_total_ticket"].first().sum()))
        print("MACRO_F1", f1_score(eligible["label"], eligible["pred"], labels=LABELS,
                                   average="macro", zero_division=0))
        print("REPORT\n", classification_report(eligible["label"], eligible["pred"],
                                                 labels=LABELS, zero_division=0, digits=4))
        print("CONFUSION_LABEL_ORDER", LABELS)
        print(confusion_matrix(eligible["label"], eligible["pred"], labels=LABELS))
        for subset_name, subset in (("shared", eligible[eligible["company_shared"]]),
                                    ("unshared", eligible[~eligible["company_shared"]])):
            print("SUBSET", subset_name, "n", len(subset),
                  "support", subset["label"].value_counts().to_dict(),
                  "macro_f1", f1_score(subset["label"], subset["pred"], labels=LABELS,
                                        average="macro", zero_division=0))
        print("CSV", path)


if __name__ == "__main__":
    main()
