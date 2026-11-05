"""Сквозная проверка на маленькой синтетической записи с известным ответом."""
import os
import tempfile
import unittest

import pandas as pd

from spatter.config import load_config
from spatter.pipeline import run
from spatter.plots.figures import apply_selection, make_all, read_selection
from spatter.synth import generate
from spatter.validate import REGIMES, assign_truth, match_truth, report, tracking_report


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = cls.tmp.name
        cls.frames = os.path.join(d, "frames")
        cls.out = os.path.join(d, "results")
        cls.truth = generate(cls.frames, n_frames=320, seed=5, rate_per_frame=0.15, birth_spread_px=30)
        cfg = load_config(None, frames=cls.frames, output=cls.out, workers=1, chunk_frames=160)
        cfg.camera.fps = 525.0
        cls.cfg = cfg
        cls.summary = run(cfg, verbose=False)
        cls.P = pd.read_csv(os.path.join(cls.out, "particles.csv"))
        cls.M = match_truth(cls.P, cls.truth, 525.0, cfg.camera.mm_per_px, 0.9, 5000)
        cls.rep = report(cls.P, cls.truth, cls.M)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_found_most(self):
        self.assertGreater(self.rep["matched"], 0.55 * self.rep["truth"])
        self.assertGreater(self.rep["purity"], 0.85)

    def test_speed_accuracy(self):
        self.assertLess(abs(self.rep["speed_rel_err_median"]), 0.02)
        self.assertLess(self.rep["speed_rel_err_iqr"], 0.05)

    def test_angle_accuracy(self):
        self.assertLess(abs(self.rep["angle_err_median_deg"]), 0.5)

    def test_width_accuracy(self):
        self.assertLess(abs(self.rep["width_rel_err_median"]), 0.08)

    def test_outputs_and_plots(self):
        for f in ("particles.csv", "summary.json", "detections.csv.gz", "links.csv.gz", "valid_mask.png",
                  "stack_max.npy", "background.npy", "stack.png"):
            self.assertTrue(os.path.exists(os.path.join(self.out, f)), f)
        files = make_all(self.out, self.cfg)
        for f in files:
            self.assertTrue(os.path.exists(f), f)
        for f in ("speed.pdf", "stack.png", "stack.pdf"):
            self.assertTrue(os.path.exists(os.path.join(self.out, "figures", f)), f)

    def test_sharpness_selection(self):
        self.assertTrue(self.P["blur_px"].notna().mean() > 0.95)
        t = float(self.P["blur_px"].median())
        P = apply_selection(self.out, t)
        self.assertEqual(int(P["selected"].sum()), int((self.P["blur_px"].round(2) <= round(t, 2)).sum()))
        self.assertEqual(read_selection(self.out)["max_blur_px"], t)
        make_all(self.out, self.cfg)
        P = apply_selection(self.out, None, source=None)
        self.assertTrue(P["selected"].all())
        self.assertIsNone(read_selection(self.out)["max_blur_px"])

    def test_source_selection(self):
        """Источник у монетки (синтетика: x = 38, y ≈ 150) — почти все частицы; в углу кадра — почти никто."""
        P = apply_selection(self.out, None, source=[20, 90, 60, 210])
        self.assertGreater(P["from_source"].mean(), 0.9)
        self.assertEqual(read_selection(self.out)["source"], [20.0, 90.0, 60.0, 210.0])
        P = apply_selection(self.out, 1.5)                       # источник остаётся прежним
        self.assertEqual(read_selection(self.out)["source"], [20.0, 90.0, 60.0, 210.0])
        self.assertTrue((P["selected"] <= P["from_source"]).all())
        P = apply_selection(self.out, None, source=[650, 0, 719, 40])
        self.assertLess(P["from_source"].mean(), 0.1)
        apply_selection(self.out, None, source=None)


class TestDotsRegime(unittest.TestCase):
    """Короткая выдержка: траектория — цепочка точек на десятки кадров, в кадре плотно.

    Корреляция круглые точки не различает; раньше одна частица распадалась в среднем
    на 2–3 «частицы», а половина треков перескакивала на соседей.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = cls.tmp.name
        frames, out = os.path.join(d, "frames"), os.path.join(d, "results")
        reg = REGIMES["dots"]
        truth = generate(frames, n_frames=260, seed=7, duty=reg["duty"], rate_per_frame=reg["rate"], **reg["gen"])
        cfg = load_config(None, frames=frames, output=out, workers=1, chunk_frames=130)
        cfg.camera.fps = 525.0
        run(cfg, verbose=False)
        P = pd.read_csv(os.path.join(out, "particles.csv"))
        D = pd.read_csv(os.path.join(out, "detections.csv.gz"))
        cls.rep = tracking_report(D, P, assign_truth(D, truth, 525.0, cfg.camera.mm_per_px, reg["duty"], 5000))
        M = match_truth(P, truth, 525.0, cfg.camera.mm_per_px, reg["duty"], 5000)
        cls.speed_err = (M.speed_m_s_found / M.speed_m_s_true - 1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_few_duplicates(self):
        self.assertLess(self.rep["duplicate_share"], 0.15, self.rep)

    def test_few_mixed(self):
        self.assertLess(self.rep["mixed_share"], 0.15, self.rep)

    def test_speed(self):
        self.assertLess(abs(self.speed_err.median()), 0.01)


if __name__ == "__main__":
    unittest.main()
