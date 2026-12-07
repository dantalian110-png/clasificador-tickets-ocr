from pathlib import Path
import random
import cv2
import pytesseract
from pytesseract import Output

from dataset_paths import get_sroie_root

LANG = "eng"
PSM_CONFIG = "--psm 3"


def ocr_confidence(path, config=""):
    """Return (mean word confidence, valid word count); None if no words were read."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {path}")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(
        rgb,
        lang=LANG,
        config=config,
        output_type=Output.DICT,
    )

    confidences = []
    for text, raw_conf in zip(data["text"], data["conf"]):
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf >= 0 and text.strip():
            confidences.append(conf)

    if not confidences:
        return None, 0
    return sum(confidences) / len(confidences), len(confidences)


if __name__ == "__main__":
    image_dir = get_sroie_root() / "train" / "img"
    paths = sorted(image_dir.glob("*.jpg"))
    sample = random.Random(2026).sample(paths, 30)
    print("opencv-python", cv2.__version__)
    print("tesseract", pytesseract.get_tesseract_version())
    print("lang", LANG, "config", repr(PSM_CONFIG))
    print("ticket_id,mean_confidence,valid_words")
    values = []
    for path in sample:
        mean, count = ocr_confidence(path, config=PSM_CONFIG)
        print(f"{path.stem},{'' if mean is None else f'{mean:.4f}'},{count}")
        if mean is not None:
            values.append(mean)
    print("images_with_word_confidence", len(values), "of", len(sample))
    print("mean_of_image_means", sum(values) / len(values))
