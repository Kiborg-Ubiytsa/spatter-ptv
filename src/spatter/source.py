"""Отбор частиц, прилетевших из источника (пятна плавления), — без рикошетов от стенок.

Источник — прямоугольник на кадре [x0, y0, x1, y1] в пикселях, его выделяют на
вкладке «Наложение» (или `spatter plot --source x0 y0 x1 y1`). Частица считается
вылетевшей из источника, если её траектория, продлённая назад от первого положения
по начальному направлению полёта, проходит через этот прямоугольник. Рикошет от
стенки камеры летит со стороны стенки, и продолжение его траектории назад источник
минует.

Та же проверка повторена в окне (app.js, rayHitsRect), чтобы отбор было видно сразу;
тест сверяет обе реализации.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MARGIN_PX = 2.0          # запас вокруг выделенной области на шум направления, пикс


def normalize_rect(rect) -> list[float] | None:
    """[x0, y0, x1, y1] с x0 ≤ x1, y0 ≤ y1; None — источник не задан."""
    if rect is None:
        return None
    vals = [float(v) for v in rect]
    if len(vals) != 4 or not all(np.isfinite(vals)):
        raise ValueError("Область источника — четыре числа: x0 y0 x1 y1 в пикселях.")
    x0, y0, x1, y1 = vals
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError("Область источника слишком мала.")
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


def ray_hits_rect(x, y, dx, dy, rect, margin: float = MARGIN_PX) -> np.ndarray:
    """Проходит ли луч (x, y) + t·(dx, dy), t ≥ 0, через прямоугольник rect (с запасом margin).

    Метод «плит»: по каждой оси находится отрезок t, на котором луч внутри полосы
    прямоугольника; луч попадает, если отрезки по двум осям пересекаются.
    """
    x, y, dx, dy = (np.asarray(a, float) for a in (x, y, dx, dy))
    x0, y0, x1, y1 = rect
    lo = (x0 - margin, y0 - margin)
    hi = (x1 + margin, y1 + margin)
    tmin = np.zeros(np.broadcast(x, y, dx, dy).shape)
    tmax = np.full_like(tmin, np.inf)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(dx) & np.isfinite(dy) & ((dx != 0) | (dy != 0))
    for p, d, a, b in ((x, dx, lo[0], hi[0]), (y, dy, lo[1], hi[1])):
        flat = np.abs(d) < 1e-12
        ok &= ~flat | ((p >= a) & (p <= b))          # луч параллелен полосе — должен быть внутри неё
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (a - p) / d
            t2 = (b - p) / d
        near = np.where(flat, -np.inf, np.minimum(t1, t2))
        far = np.where(flat, np.inf, np.maximum(t1, t2))
        tmin = np.maximum(tmin, near)
        tmax = np.minimum(tmax, far)
    return ok & (tmin <= tmax)


def initial_velocity(P: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Начальное направление полёта: по первым кадрам трека; у старых запусков — средняя скорость."""
    vx = P["vx0_px_s"].to_numpy(float) if "vx0_px_s" in P else np.full(len(P), np.nan)
    vy = P["vy0_px_s"].to_numpy(float) if "vy0_px_s" in P else np.full(len(P), np.nan)
    bad = ~(np.isfinite(vx) & np.isfinite(vy))
    vx = np.where(bad, P["vx_px_s"].to_numpy(float), vx)
    vy = np.where(bad, P["vy_px_s"].to_numpy(float), vy)
    return vx, vy


def from_source(P: pd.DataFrame, rect) -> np.ndarray:
    """True — частица прилетела из области rect (траектория назад проходит через неё)."""
    rect = normalize_rect(rect)
    if rect is None or P.empty:
        return np.ones(len(P), bool)
    vx, vy = initial_velocity(P)
    return ray_hits_rect(P["x_first_px"].to_numpy(float), P["y_first_px"].to_numpy(float), -vx, -vy, rect)
