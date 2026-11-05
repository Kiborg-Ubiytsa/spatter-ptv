"""Связывание частиц между соседними кадрами с помощью кросс-корреляции.

Для частицы i на кадре t вырезается окно (шаблон) вокруг её следа. Для каждой
кандидатки j на кадре t+1 шаблон сдвигается на ожидаемое смещение и в небольшой
окрестности ищется сдвиг с максимальной нормированной кросс-корреляцией

    R(Δx, Δy) = Σ (I₁ − Ī₁)(I₂ − Ī₂) / √(Σ (I₁ − Ī₁)² · Σ (I₂ − Ī₂)²),

где I₁ — яркость шаблона, I₂ — яркость сдвинутого окна на следующем кадре,
Ī — их средние. R = 1 — полное совпадение формы, 0 — сходства нет. Максимум R
уточняется до долей пикселя двумерной параболой по соседним точкам. Значение R в максимуме —
мера надёжности связи.
"""
from __future__ import annotations

import numpy as np
from skimage.feature import match_template

from .config import Config
from .detect import FrameData


def _angle_between(ax, ay, bx, by) -> float:
    na = np.hypot(ax, ay)
    nb = np.hypot(bx, by)
    if na == 0 or nb == 0:
        return 0.0
    c = (ax * bx + ay * by) / (na * nb)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def normal_vector(normal_deg: float) -> tuple[float, float]:
    """Единичная нормаль в координатах кадра (x вправо, y вниз)."""
    a = np.radians(normal_deg)
    return float(np.cos(a)), float(-np.sin(a))


def _parabolic(v_m, v_0, v_p) -> float:
    den = v_m - 2.0 * v_0 + v_p
    if not np.isfinite(den) or den >= 0:
        return 0.0
    off = 0.5 * (v_m - v_p) / den
    return float(np.clip(off, -0.5, 0.5))


def _subpixel_2d(r: np.ndarray, py: int, px: int) -> tuple[float, float]:
    """Уточнение максимума по окрестности 3×3 двумерной параболой.

    f(x, y) = a + b·x + c·y + d·x² + e·x·y + g·y²; вершина — где обе производные
    равны нулю. В отличие от двух отдельных парабол по x и y, это верно и для
    наклонного «хребта» корреляции, который дают вытянутые следы.
    """
    h, w = r.shape
    if 0 < py < h - 1 and 0 < px < w - 1:
        yy, xx = np.mgrid[-1:2, -1:2]
        A = np.column_stack([np.ones(9), xx.ravel(), yy.ravel(), xx.ravel() ** 2,
                             (xx * yy).ravel(), yy.ravel() ** 2])
        a, b, c, d, e, g = np.linalg.lstsq(A, r[py - 1:py + 2, px - 1:px + 2].ravel(), rcond=None)[0]
        H = np.array([[2 * d, e], [e, 2 * g]])
        if np.linalg.det(H) > 0 and H[0, 0] < 0:
            ox, oy = np.linalg.solve(H, [-b, -c])
            if abs(ox) <= 1.0 and abs(oy) <= 1.0:
                return float(ox), float(oy)
    fy = _parabolic(r[py - 1, px], r[py, px], r[py + 1, px]) if 0 < py < h - 1 else 0.0
    fx = _parabolic(r[py, px - 1], r[py, px], r[py, px + 1]) if 0 < px < w - 1 else 0.0
    return fx, fy


def ncc_shift(img_a: np.ndarray, img_b: np.ndarray, box: tuple[int, int, int, int],
              d0: tuple[float, float], pad: int, flux_mask: np.ndarray | None = None,
              min_flux: float = 0.6) -> tuple[float, float, float] | None:
    """Сдвиг (dx, dy) содержимого box с кадра a на кадр b и корреляция в максимуме.

    box = (y0, x0, y1, x1) на кадре a; d0 — ожидаемый сдвиг (dx, dy).
    Если частица уходит за край кадра, шаблон обрезается так, чтобы при любом сдвиге
    в пределах ±pad он оставался внутри кадра b.
    """
    h, w = img_b.shape
    y0, x0, y1, x1 = box
    dx0, dy0 = int(round(d0[0])), int(round(d0[1]))
    # допустимая часть шаблона: после сдвига на d0 ± pad остаётся в кадре
    ay0 = max(y0, pad - dy0, 0)
    ax0 = max(x0, pad - dx0, 0)
    ay1 = min(y1, h - pad - dy0, img_a.shape[0])
    ax1 = min(x1, w - pad - dx0, img_a.shape[1])
    if ay1 - ay0 < 5 or ax1 - ax0 < 5:
        return None
    if flux_mask is not None:
        total = flux_mask[y0:y1, x0:x1].sum()
        kept = flux_mask[ay0:ay1, ax0:ax1].sum()
        if total <= 0 or kept / total < min_flux:
            return None
    tpl = img_a[ay0:ay1, ax0:ax1]
    if tpl.std() <= 1e-6:
        return None
    sy0, sx0 = ay0 + dy0 - pad, ax0 + dx0 - pad
    sy1, sx1 = ay1 + dy0 + pad, ax1 + dx0 + pad
    search = img_b[sy0:sy1, sx0:sx1]
    if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
        return None
    r = match_template(search, tpl)
    r = np.nan_to_num(r, nan=-1.0)
    py, px = np.unravel_index(np.argmax(r), r.shape)
    peak = float(r[py, px])
    fx, fy = _subpixel_2d(r, py, px)
    dy = (sy0 + py + fy) - ay0
    dx = (sx0 + px + fx) - ax0
    return float(dx), float(dy), peak


def link_pair(a: FrameData, b: FrameData, cfg: Config) -> list[dict]:
    """Все допустимые пары (частица на кадре a → частица на кадре b) с их корреляцией.

    Это только кандидаты: какая пара — продолжение какого трека, решает сборка
    треков (tracks.build_tracks) по согласию с траекторией. Корреляция здесь даёт
    точный сдвиг и отсеивает явно непохожие пятна (R < ncc_min). Если посчитать её
    нельзя (у края кадра шаблон не помещается в окно поиска), пара остаётся
    кандидатом со сдвигом по центроидам и R = NaN: иначе траектории вдоль верхнего
    и нижнего края рвались бы на каждом кадре.
    """
    t = cfg.tracking
    if not a.detections or not b.detections:
        return []
    gap = max(b.number - a.number, 1)
    nx, ny = normal_vector(cfg.geometry.normal_deg)
    max_disp = t.max_disp_px * gap
    flux_a = np.clip(a.smooth, 0, None)
    out = []
    for da in a.detections:
        pad = t.template_pad_px
        box = (max(da["y0"] - pad, 0), max(da["x0"] - pad, 0),
               min(da["y1"] + pad, a.smooth.shape[0]), min(da["x1"] + pad, a.smooth.shape[1]))
        for db in b.detections:
            ddx, ddy = db["x"] - da["x"], db["y"] - da["y"]
            dist = np.hypot(ddx, ddy)
            if dist > max_disp or dist < t.min_disp_px * gap:
                continue
            if _angle_between(ddx, ddy, nx, ny) > t.max_angle_from_normal_deg:
                continue
            # ось — только у настоящего штриха; у разрезанного или слипшегося пятна она случайна
            if da["aspect"] >= t.elongated_aspect and not da.get("split", False):
                ang = _angle_between(ddx, ddy, np.cos(da["theta"]), np.sin(da["theta"]))
                ang = min(ang, 180.0 - ang)          # ось следа без направления
                if ang > t.axis_tol_deg:
                    continue
            ratio = db["flux"] / max(da["flux"], 1e-9)
            if not (1.0 / t.flux_ratio_max <= ratio <= t.flux_ratio_max):
                continue
            pad_s = int(max(t.search_pad_px, 0.05 * dist))
            res = ncc_shift(a.smooth, b.smooth, box, (ddx, ddy), pad_s,
                            flux_mask=flux_a, min_flux=t.min_template_flux)
            if res is None:
                dx, dy, r = ddx, ddy, float("nan")   # корреляцию не посчитать — решит сборка треков
            else:
                dx, dy, r = res
                if r < t.ncc_min:
                    continue
            out.append(dict(idx_a=a.idx, k_a=da["k"], idx_b=b.idx, k_b=db["k"],
                            gap=gap, dx=dx, dy=dy, dx_centroid=ddx, dy_centroid=ddy, ncc=r))
    return out
