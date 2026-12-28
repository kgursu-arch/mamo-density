r"""Stage A tests. Run: venv\Scripts\python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mass"))
import mass_common as mc  # noqa: E402
import mass_features as mf  # noqa: E402
import mass_images as mi  # noqa: E402
import mass_labels as ml  # noqa: E402

RNG = np.random.default_rng(0)


def fake_csv(**over):
    base = {"patient_id": ["P_1", "P_1", "P_2", "P_3"], "breast_density": [1, 2, 3, 4],
            "left or right breast": ["LEFT", "RIGHT", "LEFT", "LEFT"], "image view": ["CC", "CC", "CC", "MLO"],
            "abnormality id": [2, 1, 1, 1], "subtlety": [1, 2, 3, 4],
            "pathology": ["MALIGNANT", "BENIGN", "BENIGN_WITHOUT_CALLBACK", "MALIGNANT"],
            "image file path": ["A_P_1_LEFT_CC/x", "A_P_1_RIGHT_CC/x", "A_P_2_LEFT_CC/x", "A_P_3_LEFT_MLO/x"]}
    return pd.DataFrame({**base, **over})


class TestLabels(unittest.TestCase):
    def test_mapping_view_filter_density(self):
        t = ml.lesion_table(fake_csv(), "train")
        self.assertEqual(t.label.tolist(), [1, 0, 0])
        self.assertEqual(t.density_group.tolist(), ["low", "low", "high"])
        self.assertEqual(t.key.tolist(), ["A_P_1_LEFT_CC_2", "A_P_1_RIGHT_CC_1", "A_P_2_LEFT_CC_1"])

    def test_unknown_pathology_raises(self):
        with self.assertRaises(ValueError):
            ml.lesion_table(fake_csv(pathology=["MALIGNANT", "BENIGN", "???", "BENIGN"]), "train")

    def test_first_per_patient_smallest_id_then_csv_order(self):
        t = ml.lesion_table(fake_csv(), "train")
        self.assertEqual(ml.first_per_patient(t).tolist(), [False, True, True])
        t = ml.lesion_table(fake_csv(**{"abnormality id": [1, 1, 1, 1]}), "train")
        self.assertEqual(ml.first_per_patient(t).tolist(), [True, False, True])


class TestSplitFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(mc.SPLIT_CSV)

    @unittest.skipUnless((mc.CSV_DIR / "mass_case_description_train_set.csv").exists(), "data/csv not downloaded")
    def test_reproducible(self):
        pd.testing.assert_frame_equal(self.df, ml.build())

    def test_counts(self):
        self.assertEqual(ml.counts(self.df), ml.EXPECTED)

    def test_no_patient_leakage(self):
        self.assertEqual(self.df.groupby("patient_id").split.nunique().max(), 1)

    def test_one_per_patient_counts(self):
        o = self.df[self.df.one_per_patient]
        for s, exp in {"cal": (84, 42), "test": (162, 64)}.items():
            g = o[o.split == s]
            self.assertEqual((len(g), int(g.label.sum())), exp)
            self.assertTrue(g.patient_id.is_unique)
        t = o[o.split == "test"].groupby("density_group").label.agg(["size", "sum"])
        self.assertEqual(t.loc["low"].tolist() + t.loc["high"].tolist(), [92, 41, 70, 23])


class TestImages(unittest.TestCase):
    def test_saturated_pixels_excluded_and_white(self):
        raw = RNG.integers(1000, 2000, (100, 100)).astype(np.uint16)
        clean_hi = np.percentile(raw, 99.5)
        raw[:10] = mi.SATURATED
        img, _, hi = mi.normalize(raw)
        self.assertLess(abs(hi - clean_hi), 10)
        self.assertTrue((img[:10] == 1).all())
        self.assertTrue(0 <= img.min() and img.max() <= 1)

    def test_pad_square_centered_black(self):
        p = mi.pad_square(np.ones((4, 10), np.float32))
        self.assertEqual(p.shape, (10, 10))
        self.assertTrue((p[3:7] == 1).all() and p[:3].sum() == 0 and p[7:].sum() == 0)

    def test_resize_method(self):
        big, small = (RNG.random((n, n), dtype=np.float32) for n in (448, 100))
        np.testing.assert_allclose(mi.resize(big, 224), big.reshape(224, 2, 224, 2).mean((1, 3)), atol=1e-6)
        exp = np.asarray(Image.fromarray(small).resize((224, 224), Image.Resampling.BICUBIC)).clip(0, 1)
        np.testing.assert_allclose(mi.resize(small, 224), exp)

    def test_constant_image_unchanged(self):
        x = np.full((224, 224), 0.4, np.float32)
        for c in mc.CONDITIONS:
            np.testing.assert_allclose(mi.degrade(x, c), x, atol=1e-5, err_msg=c)

    def test_degraded_shape_range_and_input_untouched(self):
        x = RNG.random((224, 224), dtype=np.float32)
        x0 = x.copy()
        for c in mc.CONDITIONS:
            y = mi.degrade(x, c)
            self.assertEqual((y.shape, y.dtype), ((224, 224), np.float32))
            self.assertTrue(y.min() >= 0 and y.max() <= 1 + 1e-6)
            self.assertEqual(np.array_equal(y, x), c == "clean")
        np.testing.assert_array_equal(x, x0)

    def test_blur_matches_scipy(self):
        x = RNG.random((224, 224), dtype=np.float32)
        for s in (1, 2):  # independent implementation: radius 3 sigma, reflection padding
            np.testing.assert_allclose(mi.degrade(x, f"blur{s}"), gaussian_filter(x, s, mode="mirror", truncate=3.0), atol=1e-5)

    def test_lowres_is_block_mean_then_bicubic(self):
        x = RNG.random((224, 224), dtype=np.float32)
        for n in (112, 56):
            f = 224 // n
            small = x.reshape(n, f, n, f).mean((1, 3))
            exp = np.asarray(Image.fromarray(small).resize((224, 224), Image.Resampling.BICUBIC)).clip(0, 1)
            np.testing.assert_allclose(mi.degrade(x, f"res{n}"), exp, atol=1e-5)


@unittest.skipUnless((mc.FEAT_DIR / f"{mc.FLIP_NAME}.npz").exists(), "feature cache not built")
class TestFeatureCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(mc.SPLIT_CSV)
        cls.model = mf.backbone("cpu")

    def test_manifest_hashes(self):
        for r in pd.read_csv(mc.OUT_DIR / "features_manifest.csv").itertuples():
            self.assertEqual(mc.sha256(mc.FEAT_DIR / f"{r.name}.npz"), r.sha256)

    def test_cache_equals_direct_computation(self):
        """Recompute 4 lesions one by one on CPU, straight from the DICOM, for every cached set."""
        import pydicom
        for name in (*mc.CONDITIONS, mc.FLIP_NAME):
            flip = name == mc.FLIP_NAME
            with np.load(mc.FEAT_DIR / f"{name}.npz") as z:
                keys, x = z["keys"], z["x"]
            self.assertEqual(keys.tolist(), (self.df[self.df.split == "train"] if flip else self.df).key.tolist())
            for i in np.linspace(0, len(keys) - 1, 4).astype(int):
                path = self.df.set_index("key").crop_path[keys[i]]
                png, _ = mi.to_input(pydicom.dcmread(mc.CROPS_DIR / path).pixel_array)
                img = mi.degrade(png.astype(np.float32) / 255, "clean" if flip else name)
                img = img[:, ::-1].copy() if flip else img
                direct = mf.extract(self.model, img[None], "cpu")[0]
                np.testing.assert_allclose(x[i], direct, atol=1e-4, err_msg=f"{name} {keys[i]}")


if __name__ == "__main__":
    unittest.main()
