"""Unit tests for the crop selection rule in src/download_crops.py (no network, no idc-index needed).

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
import download_crops as dc  # noqa: E402


def series(*items):
    return pd.DataFrame([{"SeriesInstanceUID": u, "SeriesDescription": d, "instanceCount": n} for u, d, n in items])


class TestLayout(unittest.TestCase):
    def test_ayri_seri(self):
        self.assertEqual(dc.classify_layout(series(("a", dc.CROP_DESC, 1), ("b", dc.MASK_DESC, 1))), "ayri_seri")

    def test_tek_seri_cropped(self):
        self.assertEqual(dc.classify_layout(series(("a", dc.CROP_DESC, 2))), "tek_seri_cropped")

    def test_tek_seri_roi(self):
        self.assertEqual(dc.classify_layout(series(("a", dc.MASK_DESC, 2))), "tek_seri_roi")

    def test_unexpected_layouts_raise(self):
        bad = [
            series(("a", dc.CROP_DESC, 1)),                              # crop only, no mask
            series(("a", dc.CROP_DESC, 2), ("b", dc.MASK_DESC, 1)),      # extra file
            series(("a", dc.CROP_DESC, 1), ("b", dc.CROP_DESC, 1)),      # two crop series
            series(("a", dc.MASK_DESC, 3)),                              # three files
            series(("a", "full mammogram images", 2)),
        ]
        for s in bad:
            with self.assertRaises(ValueError):
                dc.classify_layout(s)


class TestSelect(unittest.TestCase):
    def test_ayri_seri_takes_crop_series_even_if_larger(self):
        objs = {"c": [(900, "s3://x/c/1.dcm")]}
        uid, size, url = dc.select_object("ayri_seri", objs, {"c": dc.CROP_DESC})
        self.assertEqual((uid, size, url), ("c", 900, "s3://x/c/1.dcm"))

    def test_tek_seri_takes_smaller_file(self):
        for layout in ("tek_seri_cropped", "tek_seri_roi"):
            objs = {"s": [(14_000_000, "s3://x/s/mask.dcm"), (300_000, "s3://x/s/crop.dcm")]}
            uid, size, url = dc.select_object(layout, objs, {"s": dc.MASK_DESC})
            self.assertEqual((uid, size, url), ("s", 300_000, "s3://x/s/crop.dcm"))

    def test_tek_seri_wrong_file_count_raises(self):
        with self.assertRaises(AssertionError):
            dc.select_object("tek_seri_roi", {"s": [(1, "u")]}, {"s": dc.MASK_DESC})


class TestPixelFlags(unittest.TestCase):
    def test_binary_mask(self):
        m = np.zeros((50, 40), np.uint8); m[10:20, 10:20] = 255
        self.assertEqual(dc.pixel_flags(m, (3000, 2000)), (True, False))

    def test_grayscale_crop(self):
        c = np.arange(50 * 40, dtype=np.uint16).reshape(50, 40)
        self.assertEqual(dc.pixel_flags(c, (3000, 2000)), (False, False))

    def test_full_size(self):
        f = np.arange(30 * 20, dtype=np.uint16).reshape(30, 20)
        self.assertEqual(dc.pixel_flags(f, (30, 20)), (False, True))


class TestLoadKeys(unittest.TestCase):
    def test_cc_only_and_key_format(self):
        def r(pid, view, folder, abn, path="MALIGNANT"):
            return {"patient_id": pid, "image view": view, "abnormality id": abn, "pathology": path,
                    "image file path": f"{folder}/1.2/1.3/000000.dcm"}
        train = [r("P_00001", "CC", "Mass-Training_P_00001_LEFT_CC", 1),
                 r("P_00001", "CC", "Mass-Training_P_00001_LEFT_CC", 2, "BENIGN"),
                 r("P_00001", "MLO", "Mass-Training_P_00001_LEFT_MLO", 1)]
        test = [r("P_00016", "CC", "Mass-Test_P_00016_LEFT_CC", 1, "BENIGN_WITHOUT_CALLBACK")]
        with tempfile.TemporaryDirectory() as td:
            pd.DataFrame(train).to_csv(Path(td) / dc.SOURCES["train"][0], index=False)
            pd.DataFrame(test).to_csv(Path(td) / dc.SOURCES["test"][0], index=False)
            k = dc.load_cc_keys(Path(td))
        self.assertEqual(list(k["key"]), ["Mass-Training_P_00001_LEFT_CC_1", "Mass-Training_P_00001_LEFT_CC_2",
                                          "Mass-Test_P_00016_LEFT_CC_1"])
        self.assertEqual(list(k["split"]), ["train", "train", "test"])


if __name__ == "__main__":
    unittest.main()
