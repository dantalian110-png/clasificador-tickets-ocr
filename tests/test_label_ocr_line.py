import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ocr_line_labels import label_ocr_line


class LabelOcrLineTests(unittest.TestCase):
    def test_all_words_in_ignored_boxes_marks_line_ignored(self):
        result = label_ocr_line(
            words=[{"text": "9.00", "cx": 5, "cy": 5}],
            box_lines=[{
                "xmin": 0, "xmax": 10, "ymin": 0, "ymax": 10,
                "area": 100, "index": 0, "label": "total", "ignored": True,
            }],
        )
        self.assertTrue(result["ignored"])
        self.assertIsNone(result["priority_label"])

    def test_partly_ignored_date_word_does_not_override_other(self):
        result = label_ocr_line(
            words=[
                {"text": "DATE", "cx": 5, "cy": 5},
                {"text": "ITEM", "cx": 15, "cy": 5},
            ],
            box_lines=[
                {"xmin": 0, "xmax": 10, "ymin": 0, "ymax": 10,
                 "area": 100, "index": 0, "label": "date", "ignored": True},
                {"xmin": 10, "xmax": 20, "ymin": 0, "ymax": 10,
                 "area": 100, "index": 1, "label": "otro", "ignored": False},
            ],
        )
        self.assertFalse(result["ignored"])
        self.assertEqual(result["priority_label"], "otro")
        self.assertEqual(result["word_labels"], [None, "otro"])

    def test_total_priority_wins_over_four_other_words(self):
        result = label_ocr_line(
            words=[
                {"text": "Total", "cx": 5, "cy": 5},
                {"text": "Sales", "cx": 15, "cy": 5},
                {"text": "Incl", "cx": 25, "cy": 5},
                {"text": "GST", "cx": 35, "cy": 5},
                {"text": "12.25", "cx": 45, "cy": 5},
            ],
            box_lines=[
                {"xmin": 0, "xmax": 40, "ymin": 0, "ymax": 10,
                 "area": 400, "index": 0, "label": "otro", "ignored": False},
                {"xmin": 40, "xmax": 50, "ymin": 0, "ymax": 10,
                 "area": 100, "index": 1, "label": "total", "ignored": False},
            ],
        )
        self.assertEqual(result["votes"], {"otro": 4, "total": 1})
        self.assertEqual(result["priority_label"], "total")


if __name__ == "__main__":
    unittest.main()
