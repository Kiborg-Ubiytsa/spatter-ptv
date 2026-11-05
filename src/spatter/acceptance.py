"""Поправка на поле зрения.

Кадр узкий (300 пикс ≈ 39 мм по высоте), поэтому быстрые частицы, летящие под
большим углом, успевают выйти за край, прежде чем их удастся измерить. Без
поправки в гистограммах их меньше, чем на самом деле.

Для каждой измеренной частицы считается вероятность A быть измеренной, если бы
она влетела в поле зрения в ту же точку с той же скоростью, но в случайный момент
относительно кадров. Условия измерения те же, что в конвейере:
* трек: на двух соседних кадрах передний край следа внутри рабочей области;
* след: на одном кадре весь след внутри области (если включены частицы с одного кадра).
Каждая частица входит в гистограмму с весом w = 1/A (оценка Хорвица — Томпсона):
одна измеренная частица «представляет» 1/A таких же частиц, из которых измерить
удалось бы только долю A. Вес ограничен сверху (max_weight), чтобы редкие
частицы с крошечной A не раздували гистограмму.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def entry_point(x, y, vx, vy, valid: np.ndarray, step: float = 1.0, max_steps: int = 2000):
    """Точка, где траектория входит в рабочую область: идём от первого положения назад."""
    h, w = valid.shape
    sp = np.hypot(vx, vy)
    if sp == 0:
        return x, y
    ux, uy = vx / sp, vy / sp
    px, py = x, y
    for _ in range(max_steps):
        nx_, ny_ = px - ux * step, py - uy * step
        ix, iy = int(round(nx_)), int(round(ny_))
        if not (0 <= ix < w and 0 <= iy < h) or not valid[iy, ix]:
            return px, py
        px, py = nx_, ny_
    return px, py


def _inside(mask: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    ix = np.round(x).astype(int)
    iy = np.round(y).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    out = np.zeros(x.shape, bool)
    out[ok] = mask[iy[ok], ix[ok]]
    return out


_ERODE_CACHE: dict = {}


def _eroded(valid: np.ndarray, m: int) -> np.ndarray:
    # ключ — содержимое маски, а не id(): после обработки одной записи её маска
    # освобождается, и у маски следующей записи часто оказывается тот же id —
    # тогда поправка считалась бы по чужой маске
    key = (valid.shape, hash(np.packbits(valid).tobytes()), m)
    if key not in _ERODE_CACHE:
        if len(_ERODE_CACHE) > 64:
            _ERODE_CACHE.clear()
        _ERODE_CACHE[key] = ndi.binary_erosion(valid, iterations=m) if m >= 1 else valid
    return _ERODE_CACHE[key]


def acceptance_one(ex, ey, vx_f, vy_f, duty, valid: np.ndarray, margin: float,
                   use_single: bool, min_path_px: float, n_phase: int = 64) -> float:
    """Доля моментов влёта, при которых частица была бы измерена.

    vx_f, vy_f — скорость в пикселях за кадр; время — в периодах кадра.
    """
    sp = np.hypot(vx_f, vy_f)
    if sp <= 0:
        return 1.0
    h, w = valid.shape
    er = _eroded(valid, int(round(margin)))
    k_max = int(np.ceil(np.hypot(h, w) / sp)) + 3
    phase = (np.arange(n_phase) + 0.5) / n_phase          # момент влёта внутри периода 0
    k = np.arange(k_max)
    tf = k[None, :] + duty                                 # конец экспозиции кадра k
    dt_f = tf - phase[:, None]
    fx = ex + vx_f * dt_f
    fy = ey + vy_f * dt_f
    front_ok = (dt_f >= 0) & _inside(er, fx, fy)
    track_ok = (front_ok[:, :-1] & front_ok[:, 1:]).any(axis=1)
    ok = track_ok
    if use_single and sp * duty >= min_path_px:
        dt_r = k[None, :] - phase[:, None]                 # начало экспозиции кадра k
        rx = ex + vx_f * dt_r
        ry = ey + vy_f * dt_r
        full = (dt_r >= 0) & _inside(er, rx, ry) & front_ok
        ok = ok | full.any(axis=1)
    return float(ok.mean())


def add_weights(P: pd.DataFrame, valid: np.ndarray, fps: float, duty: float | None,
                use_single: bool, single_min_aspect: float, max_weight: float = 10.0) -> pd.DataFrame:
    duty = duty if duty else 1.0
    P = P.copy()
    acc, exs, eys = [], [], []
    w_all = P["width_px"].to_numpy(float)
    w_fill = float(np.nanmedian(w_all)) if np.isfinite(w_all).any() else 2.0
    for r in P.itertuples():
        width = r.width_px if np.isfinite(r.width_px) else w_fill
        vx_f, vy_f = r.vx_px_s / fps, r.vy_px_s / fps
        ex, ey = entry_point(r.x_first_px, r.y_first_px, vx_f, vy_f, valid)
        exs.append(ex)
        eys.append(ey)
        margin = 2.0 + 0.75 * width
        min_path = (single_min_aspect - 1.0) * 1.5 * width
        acc.append(acceptance_one(ex, ey, vx_f, vy_f, duty, valid, margin, use_single, min_path))
    P["entry_x"], P["entry_y"] = exs, eys
    P["acceptance"] = acc
    P["weight"] = 1.0 / np.maximum(P["acceptance"].to_numpy(), 1.0 / max_weight)
    return P
