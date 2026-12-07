import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from company_grouping import group_company_names


class CompanyGroupingTests(unittest.TestCase):
    def test_nine_tenths_joins_mrdiy_alias_but_not_similar_trade_names(self):
        names = [
            "MRDIY",
            "MRDIYM",
            "ASO ELECTRICAL TRADING",
            "KHEE ELECTRICAL TRADING",
        ]
        for method in ("components", "anchor"):
            with self.subTest(method=method):
                groups = group_company_names(names, threshold=0.9, method=method)
                owner = {name: i for i, group in enumerate(groups) for name in group}
                self.assertEqual(owner["MRDIY"], owner["MRDIYM"])
                self.assertNotEqual(
                    owner["ASOELECTRICALTRADING"],
                    owner["KHEEELECTRICALTRADING"],
                )


if __name__ == "__main__":
    unittest.main()
