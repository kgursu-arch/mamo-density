"""Unit tests for the exclusion logic in src/prepare_labels.py.

Each error type gets a tiny fake CSV row (or rows) with a known expected outcome.
Run: venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prepare_labels as pl  # noqa: E402

COLS = ["patient_id", "breast_density", "left or right breast", "image view", "abnormality id",
        "abnormality type", "image file path"]


def row(pid, density, side, view, path_id, abn=1):
    return {"patient_id": pid, "breast_density": density, "left or right breast": side, "image view": view,
            "abnormality id": abn, "abnormality type": "mass",
            "image file path": f"{path_id}/1.3.6.1/1.3.6.2/000000.dcm"}


# Fake official-train CSV: one block per case. Expected outcome per image_id below.
FAKE_TRAIN = [
    row("P_00001", "3", "LEFT", "CC", "Mass-Training_P_00001_LEFT_CC"),                 # ok, higher
    row("P_00002", "2", "RIGHT", "CC", "Mass-Training_P_00002_RIGHT_CC", abn=1),        # ok, 2 lesions
    row("P_00002", "2", "RIGHT", "CC", "Mass-Training_P_00002_RIGHT_CC", abn=2),
    row("P_00003", "", "LEFT", "CC", "Mass-Training_P_00003_LEFT_CC"),                  # missing
    row("P_00004", "5", "LEFT", "CC", "Mass-Training_P_00004_LEFT_CC"),                 # invalid (out of range)
    row("P_00005", "x", "LEFT", "CC", "Mass-Training_P_00005_LEFT_CC"),                 # invalid (non-numeric)
    row("P_00006", "2", "LEFT", "CC", "Mass-Training_P_00006_LEFT_CC", abn=1),          # conflicting 2 vs 3
    row("P_00006", "3", "LEFT", "CC", "Mass-Training_P_00006_LEFT_CC", abn=2),
    row("P_00070", "2", "LEFT", "CC", "Mass-Training_P_00007_LEFT_CC"),                 # inconsistent patient_id
    row("P_00008", "2", "LEFT", "CC", "Mass-Test_P_00008_LEFT_CC"),                     # inconsistent prefix
    row("P_00009", "2", "LEFT", "CC", "Mass-Training_P_00009_RIGHT_CC"),                # inconsistent side
    row("P_00010", "2", "LEFT", "CC", "Mass-Training_P_00010_LEFT_MLO"),                # inconsistent view
    row("P_00011", "1", "LEFT", "MLO", "Mass-Training_P_00011_LEFT_MLO"),               # MLO -> filtered out
    row("P_00012", "", "LEFT", "CC", "Mass-Training_P_00012_LEFT_CC", abn=1),           # missing in 1 of 2 rows
    row("P_00012", "2", "LEFT", "CC", "Mass-Training_P_00012_LEFT_CC", abn=2),
]
EXPECTED_REASON = {
    "Mass-Training_P_00003_LEFT_CC": "missing",
    "Mass-Training_P_00004_LEFT_CC": "invalid",
    "Mass-Training_P_00005_LEFT_CC": "invalid",
    "Mass-Training_P_00006_LEFT_CC": "conflicting",
    "Mass-Training_P_00007_LEFT_CC": "inconsistent",
    "Mass-Test_P_00008_LEFT_CC": "inconsistent",
    "Mass-Training_P_00009_RIGHT_CC": "inconsistent",
    "Mass-Training_P_00010_LEFT_MLO": "inconsistent",
    "Mass-Training_P_00012_LEFT_CC": "missing",
}
EXPECTED_KEPT = {"Mass-Training_P_00001_LEFT_CC": (3, 1), "Mass-Training_P_00002_RIGHT_CC": (2, 0)}


class TestDensityStatus(unittest.TestCase):
    def test_cases(self):
        s = lambda v: pl.density_status(pd.Series(v, dtype=object))  # noqa: E731
        self.assertEqual(s(["2", "2"]), ("ok", 2))
        self.assertEqual(s(["4"]), ("ok", 4))
        self.assertEqual(s(["2", "3"])[0], "conflicting")
        self.assertEqual(s(["5"])[0], "invalid")
        self.assertEqual(s(["0"])[0], "invalid")
        self.assertEqual(s(["x"])[0], "invalid")
        self.assertEqual(s([np.nan])[0], "missing")
        self.assertEqual(s([np.nan, "2"])[0], "missing")


class TestRowInconsistency(unittest.TestCase):
    def base(self, **kw):
        r = {"image_id": "Mass-Training_P_00001_LEFT_CC", "patient_id": "P_00001",
             "left_or_right_breast": "LEFT", "image_view": "CC"}
        r.update(kw)
        return pd.Series(r)

    def test_consistent(self):
        self.assertIsNone(pl.row_inconsistency(self.base(), "Mass-Training"))

    def test_patient_id(self):
        self.assertIn("pid", pl.row_inconsistency(self.base(patient_id="P_00002"), "Mass-Training"))

    def test_prefix(self):
        self.assertIn("prefix", pl.row_inconsistency(self.base(), "Mass-Test"))

    def test_side(self):
        self.assertIn("side", pl.row_inconsistency(self.base(left_or_right_breast="RIGHT"), "Mass-Training"))

    def test_view(self):
        self.assertIn("view", pl.row_inconsistency(self.base(image_view="MLO"), "Mass-Training"))

    def test_bad_format(self):
        self.assertIn("format", pl.row_inconsistency(self.base(image_id="garbage"), "Mass-Training"))


class TestProcessSource(unittest.TestCase):
    """End-to-end on a fake CSV: every case lands in the expected bucket."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        pd.DataFrame(FAKE_TRAIN, columns=COLS).to_csv(
            Path(cls.tmp.name) / pl.SOURCES["train"][0], index=False)
        cls._orig = pl.CSV_DIR
        pl.CSV_DIR = Path(cls.tmp.name)
        cls.kept, cls.excl, cls.flow = pl.process_source("train")

    @classmethod
    def tearDownClass(cls):
        pl.CSV_DIR = cls._orig
        cls.tmp.cleanup()

    def test_exclusion_reasons(self):
        got = {e["image_id"]: e["reason"] for e in self.excl}
        self.assertEqual(got, EXPECTED_REASON)

    def test_kept_images_and_labels(self):
        k = self.kept.set_index("image_id")
        self.assertEqual(set(k.index), set(EXPECTED_KEPT))
        for iid, (dens, lab) in EXPECTED_KEPT.items():
            self.assertEqual(k.loc[iid, "density"], dens)
            self.assertEqual(k.loc[iid, "label"], lab)
        self.assertEqual(k.loc["Mass-Training_P_00002_RIGHT_CC", "n_lesion_rows"], 2)

    def test_mlo_filtered_not_excluded(self):
        ids = set(self.kept.image_id) | {e["image_id"] for e in self.excl}
        self.assertNotIn("Mass-Training_P_00011_LEFT_MLO", ids)

    def test_flow_counts(self):
        f = self.flow
        self.assertEqual(f["raw_rows"], len(FAKE_TRAIN))
        self.assertEqual(f["cc_rows"], len(FAKE_TRAIN) - 1)
        self.assertEqual(f["cc_images"], 11)
        self.assertEqual(f["excluded_inconsistent"], 4)
        self.assertEqual(f["excluded_missing"], 2)
        self.assertEqual(f["excluded_invalid"], 2)
        self.assertEqual(f["excluded_conflicting"], 1)
        self.assertEqual(f["after_label_filter"], 2)
        self.assertEqual(f["raw_rows_view_vs_id_mismatch"], 1)


class TestRealSplitInvariants(unittest.TestCase):
    """Invariants of the committed splits/split.csv."""

    def test_split(self):
        s = pd.read_csv(Path(pl.SPLITS_DIR) / "split.csv")
        self.assertTrue(s.image_id.is_unique)
        self.assertTrue((s.groupby("participant_id").split.nunique() == 1).all())
        self.assertEqual(set(s.label), {0, 1})
        self.assertTrue(((s.density <= 2) == (s.label == 0)).all())
        self.assertTrue(s.image_id.str.endswith("_CC").all())


if __name__ == "__main__":
    unittest.main()
