"""Быстрые проверки отдельных частей. Запуск: python -m unittest discover -s tests (или pytest)."""
import os
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

import pandas as pd

from spatter.acceptance import _eroded, acceptance_one
from spatter.config import Config
from spatter.detect import cross_profile, is_ring, split_merged
from spatter.io import list_frames, read_frame, zip_folders
from spatter.link import ncc_shift
from spatter.scale import measure_scale
from spatter.source import from_source, ray_hits_rect
from spatter.tracks import _assign, build_tracks, merge_twins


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


class TestRings(unittest.TestCase):
    """Частица не в фокусе — кольцо; его нельзя резать на дуги-«частицы»."""

    def setUp(self):
        yy, xx = np.mgrid[0:40, 0:40]
        self.r = np.hypot(xx - 20, yy - 20)
        self.phi = np.arctan2(yy - 20, xx - 20)
        self.xx, self.yy = xx, yy

    def test_ring_vs_merged_pair(self):
        ring = 18 * (1 + 0.45 * np.cos(2 * self.phi)) * np.exp(-(self.r - 7) ** 2 / (2 * 1.8 ** 2))
        broken = ring.copy()
        broken[np.abs(self.phi - np.pi / 2) < 0.3] = 0          # ободок разомкнут — всё равно кольцо
        pair = sum(20 * np.exp(-((self.xx - c) ** 2 + (self.yy - 20) ** 2) / (2 * 2.5 ** 2)) for c in (15, 25))
        self.assertTrue(is_ring(ring > 0.6, ring, ring.max()))
        self.assertTrue(is_ring(broken > 0.6, broken, broken.max()))
        self.assertFalse(is_ring(pair > 0.6, pair, pair.max()))

    def test_ring_not_split_pair_split(self):
        ring = 18 * (1 + 0.45 * np.cos(2 * self.phi)) * np.exp(-(self.r - 7) ** 2 / (2 * 1.8 ** 2))
        pair = sum(20 * np.exp(-((self.xx - c) ** 2 + (self.yy - 20) ** 2) / (2 * 2.5 ** 2)) for c in (14, 26))
        for img, n in ((ring, 1), (pair, 2)):
            labels = (img > 0.6).astype(int)
            out, split_ids, parent = split_merged(labels, img, 3.0, Config())
            self.assertEqual(len(np.unique(out[out > 0])), n)
            self.assertEqual(len(set(parent.values())), 1)


class TestAssign(unittest.TestCase):
    def test_no_forced_pairs(self):
        """Хорошая пара не жертвуется ради того, чтобы связать побольше частиц."""
        B = 1e6
        # частица 0 точно продолжается в 0; связать обе можно только «накрест» плохими парами —
        # прежний алгоритм так и делал, потому что связывал как можно больше пар
        cost = np.array([[0.05, 0.7], [0.8, B]])
        self.assertEqual(_assign(cost, 0.5), [(0, 0)])
        self.assertEqual(_assign(np.array([[1.5]]), 0.5), [])        # дороже, чем «нет пары»


def _dets_links(tracks, n_frames, gap_at=None):
    """Детекции и все попарные кандидаты для нескольких прямых траекторий: (x0, y0, vx, vy)."""
    rows, links = [], []
    for f in range(n_frames):
        if gap_at is not None and f == gap_at:
            continue
        for k, (x0, y0, vx, vy) in enumerate(tracks):
            x, y = x0 + vx * f, y0 + vy * f
            rows.append(dict(idx=f, frame=1000 + f, k=k, x=x, y=y, split=False, parent=k, flux=100.0,
                             truncated=False, trunc_front=False, ext_major=6.0, aspect=1.2,
                             front_x=x + 2.0, front_y=y))
    D = pd.DataFrame(rows)
    fr = sorted(D.idx.unique())
    for a, b in zip(fr[:-1], fr[1:]):
        if b - a != 1:
            continue
        A, Bf = D[D.idx == a], D[D.idx == b]
        for ra in A.itertuples():
            for rb in Bf.itertuples():
                if rb.x > ra.x:
                    links.append(dict(idx_a=a, k_a=ra.k, idx_b=b, k_b=rb.k, gap=1,
                                      dx=rb.x - ra.x, dy=rb.y - ra.y, ncc=0.97))
    return D, pd.DataFrame(links)


class TestTracking(unittest.TestCase):
    def test_parallel_dots_not_mixed(self):
        """Плотные одинаковые точки: корреляция их не различает, траектория — различает."""
        tracks = [(10, 50, 12, 0.0), (10, 62, 12, 0.5), (20, 40, 14, 1.0), (15, 80, 10, -0.8)]
        D, L = _dets_links(tracks, 25)
        T = build_tracks(D, L, Config())
        for k in range(len(tracks)):
            self.assertEqual(T[T.k == k].track.nunique(), 1, f"частица {k} разрезана")
        self.assertEqual(T.groupby("track").k.nunique().max(), 1)

    def test_gap_is_stitched(self):
        """Частица пропала на кадре — трек не рвётся."""
        D, L = _dets_links([(10, 50, 12, 0.3)], 20, gap_at=9)
        T = build_tracks(D, L, Config())
        self.assertEqual(T.track.nunique(), 1)
        row = T[T.idx == 10].iloc[0]
        self.assertAlmostEqual(row.dx_in, 24.0, delta=1e-6)          # сдвиг за два кадра

    def test_twins_merged(self):
        """Пятно, разрезанное на два куска, летящих вместе, — одна частица."""
        rows = []
        for f in range(10):
            for k, dy in enumerate((-4.0, 4.0)):
                rows.append(dict(idx=f, frame=f, k=k, x=10 + 11.0 * f, y=50 + dy, split=True, parent=1,
                                 flux=50.0, track=k, area=20, peak=10.0, snr=30.0, saturated=0.0,
                                 truncated=False, trunc_front=False, trunc_rear=False, fwhm_minor_px=3.0,
                                 edge_px=1.2, front_x=12 + 11.0 * f, front_y=50 + dy, dx_in=11.0, dy_in=0.0,
                                 ncc_in=0.95, y0=40, x0=0, y1=60, x1=30))
        M = merge_twins(pd.DataFrame(rows))
        self.assertEqual(M.track.nunique(), 1)
        self.assertEqual(len(M), 10)
        self.assertAlmostEqual(M.y.mean(), 50.0)


class TestSource(unittest.TestCase):
    """Частица из источника: траектория, продлённая назад от первого положения, проходит через него."""

    R = [10, 140, 40, 160]

    def test_ray(self):
        hit = lambda *a: bool(ray_hits_rect(*a, self.R))
        self.assertTrue(hit(200, 150, -100, 0))          # летит вправо от источника
        self.assertFalse(hit(200, 150, 100, 0))          # источник впереди, а не позади
        self.assertFalse(hit(200, 50, -100, 0))          # мимо по высоте
        self.assertTrue(hit(25, 150, 5, 5))              # первое положение уже в источнике
        self.assertTrue(hit(200, 250, -175, -100))       # наклонная траектория
        self.assertFalse(hit(200, 150, 0, 0))
        self.assertFalse(hit(np.nan, 150, -1, 0))

    def test_ricochet_rejected(self):
        """Рикошет от верхней стенки летит вниз-вправо: его продолжение назад уходит в стенку."""
        P = pd.DataFrame(dict(x_first_px=[100.0, 300.0], y_first_px=[150.0, 20.0],
                              vx_px_s=[5000.0, 3000.0], vy_px_s=[0.0, 4000.0],
                              vx0_px_s=[5000.0, 3000.0], vy0_px_s=[0.0, 4000.0]))
        self.assertEqual(from_source(P, self.R).tolist(), [True, False])
        self.assertEqual(from_source(P, None).tolist(), [True, True])

    def test_js_matches_python(self):
        """Окно отбирает частицы той же проверкой, что и графики (rayHitsRect в app.js)."""
        import json
        import re
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("нет node")
        js = open(os.path.join(os.path.dirname(__file__), "..", "src", "spatter", "app", "web", "app.js"),
                  encoding="utf-8").read()
        fn = re.search(r"function rayHitsRect\(.*?\n}\n", js, re.S).group(0)
        margin = re.search(r"const SOURCE_MARGIN_PX = ([0-9.]+);", js).group(1)
        rng = np.random.default_rng(0)
        cases = np.column_stack([rng.uniform(-50, 750, 400), rng.uniform(-50, 350, 400),
                                 rng.normal(0, 50, 400), rng.normal(0, 50, 400)])
        cases[::17, 2] = 0.0                                 # вертикальные и горизонтальные лучи
        cases[::19, 3] = 0.0
        out = subprocess.run([node, "-e", fn + f"; const C = {json.dumps(cases.tolist())};"
                              f"console.log(JSON.stringify(C.map(c => rayHitsRect(c[0], c[1], c[2], c[3], "
                              f"{json.dumps(self.R)}, {margin}))));"], capture_output=True, text=True, check=True)
        js_res = json.loads(out.stdout)
        py_res = ray_hits_rect(cases[:, 0], cases[:, 1], cases[:, 2], cases[:, 3], self.R).tolist()
        self.assertEqual(js_res, py_res)
        self.assertGreater(sum(py_res), 5)


class TestErodeCache(unittest.TestCase):
    def test_new_mask_not_mixed_with_old(self):
        for _ in range(5):
            v1 = np.ones((60, 80), bool)
            v1[:, :10] = False
            _eroded(v1, 3)
            del v1
            v2 = np.ones((60, 80), bool)
            v2[:, :40] = False
            from scipy import ndimage as ndi
            self.assertTrue(np.array_equal(_eroded(v2, 3), ndi.binary_erosion(v2, iterations=3)))
            del v2


if __name__ == "__main__":
    unittest.main()
