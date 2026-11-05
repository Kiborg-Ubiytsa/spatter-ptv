"""Быстрые проверки отдельных частей. Запуск: python -m unittest discover -s tests (или pytest)."""
import os
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from spatter.acceptance import acceptance_one
from spatter.detect import cross_profile
from spatter.io import list_frames, read_frame, zip_folders
from spatter.link import ncc_shift
from spatter.scale import measure_scale


def gaussian_streak(shape, x0, y0, length, angle_deg, sigma, amp=50.0):
    img = np.zeros(shape)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    a = np.radians(angle_deg)
    for t in np.linspace(0, length, int(length * 2) + 2):
        x, y = x0 + t * np.cos(a), y0 - t * np.sin(a)
        img += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return amp * img / img.max()


class TestScale(unittest.TestCase):
    def test_ruler_period(self):
        px_per_mm = 7.76
        w, h = 720, 120
        img = np.full((h, w), 180.0)
        x = np.arange(w)
        ticks = np.zeros(w)
        for k in range(int(w / px_per_mm)):
            c = 20 + k * px_per_mm
            ticks += np.exp(-((x - c) ** 2) / (2 * 0.8 ** 2))
        img[50:70] -= 120 * ticks[None, :]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            p = os.path.join(d, "ruler.png")
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(p)
            r = measure_scale(p)
        self.assertAlmostEqual(r["px_per_mm"], px_per_mm, delta=0.01 * px_per_mm)


class TestNCC(unittest.TestCase):
    def test_subpixel_shift(self):
        shape = (120, 400)
        a = gaussian_streak(shape, 60, 60, 80, 10, 3.0)
        dx, dy = 137.3, -4.6
        b = gaussian_streak(shape, 60 + dx, 60 + dy, 80, 10, 3.0)
        box = (35, 45, 90, 160)
        res = ncc_shift(a, b, box, (dx + 2.0, dy - 1.0), pad=6)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[0], dx, delta=0.15)
        self.assertAlmostEqual(res[1], dy, delta=0.15)
        self.assertGreater(res[2], 0.99)


class TestIO(unittest.TestCase):
    def test_order_by_frame_number_and_zip(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            names = ["cam_2026_10.bmp", "cam_2026_9.bmp", "cam_2026_100.bmp"]
            for i, n in enumerate(names):
                Image.fromarray(np.full((4, 5), i, np.uint8)).save(os.path.join(d, n))
            refs = list_frames(d)
            self.assertEqual([r.number for r in refs], [9, 10, 100])
            zp = os.path.join(d, "z.zip")
            with zipfile.ZipFile(zp, "w") as z:
                for n in names:
                    z.write(os.path.join(d, n), n)
            zr = list_frames(zp)
            self.assertEqual([r.number for r in zr], [9, 10, 100])
            self.assertEqual(read_frame(zr[0]).shape, (4, 5))


class TestZipFolders(unittest.TestCase):
    def test_inner_folders_and_junk(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            zp = os.path.join(d, "rec.zip")
            buf = os.path.join(d, "f.bmp")
            Image.fromarray(np.zeros((4, 5), np.uint8)).save(buf)
            with zipfile.ZipFile(zp, "w") as z:
                for i in range(3):
                    z.write(buf, f"day1/a/cam_{i}.bmp")
                    z.write(buf, f"__MACOSX/day1/a/._cam_{i}.bmp")       # мусор macOS
                for i in range(2):
                    z.write(buf, f"day1/b/cam_{i + 10}.bmp")
                z.write(buf, "day1/.DS_Store.bmp")
            groups = {g["inner"]: g["frames"] for g in zip_folders(zp)}
            self.assertEqual(groups, {"day1/a/": 3, "day1/b/": 2})
            self.assertEqual([r.number for r in list_frames(zp + "|day1/a")], [0, 1, 2])
            self.assertEqual([r.number for r in list_frames(zp + "|day1/b/")], [10, 11])
            self.assertEqual(len(list_frames(zp)), 5)                     # весь архив без мусора


class TestEdgeBlur(unittest.TestCase):
    def test_blur_grows_with_defocus(self):
        """Размытие края растёт с шириной размытия и почти не зависит от яркости."""
        out = []
        for sigma, amp in ((1.0, 40.0), (1.0, 120.0), (3.0, 40.0)):
            img = gaussian_streak((60, 120), 30, 30, 50, 0, sigma, amp)
            valid = np.ones(img.shape, bool)
            fwhm, edge = cross_profile(img, 55, 30, 1.0, 0.0, 50, 6 * sigma, valid)
            out.append((fwhm, edge))
        (f1, e1), (f2, e2), (f3, e3) = out
        self.assertAlmostEqual(f1, 2.355, delta=0.4)
        self.assertAlmostEqual(e1, e2, delta=0.15)
        self.assertGreater(e3, 2.2 * e1)


class TestAcceptance(unittest.TestCase):
    def test_limits(self):
        valid = np.zeros((300, 720), bool)
        valid[2:-2, 50:-2] = True
        fast_normal = acceptance_one(52, 150, 200.0, 0.0, 0.9, valid, 4, True, 10)
        fast_steep = acceptance_one(52, 150, 200 * np.cos(np.radians(80)), -200 * np.sin(np.radians(80)),
                                    0.9, valid, 4, True, 10)
        self.assertGreater(fast_normal, 0.95)
        self.assertLess(fast_steep, 0.3)


if __name__ == "__main__":
    unittest.main()
