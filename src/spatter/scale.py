"""Масштаб по фотографии линейки.

Миллиметровые деления — периодический узор. Его период в пикселях находится
по спектру Фурье яркости вдоль линейки (максимум спектра на частоте 1/период),
затем уточняется подгонкой прямой к положениям отдельных делений:
положение k-го деления = x₀ + k·p, где p — пикселей на миллиметр.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.signal import find_peaks


def _period_fft(s: np.ndarray, pmin: float, pmax: float) -> tuple[float, float]:
    s = s - np.convolve(s, np.ones(31) / 31, mode="same")
    s = s[20:-20]
    n = len(s) * 16
    F = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))
    f = np.fft.rfftfreq(n)
    m = (f > 1 / pmax) & (f < 1 / pmin)
    idx = np.nonzero(m)[0]
    # максимум ищется только среди разрешённых частот: у однотонной строки спектр
    # почти нулевой, и argmax по всему массиву мог бы указать на нулевую частоту
    i = int(np.clip(idx[np.argmax(F[idx])], 1, len(F) - 2))
    y0, y1, y2 = np.log(F[i - 1:i + 2] + 1e-12)
    den = y0 - 2 * y1 + y2
    d = 0.5 * (y0 - y2) / den if den < 0 else 0.0         # вершина параболы по трём точкам
    fr = f[i] + d * (f[1] - f[0])
    power = F[i] / (np.median(F[m]) + 1e-12)
    return 1.0 / fr, power


def measure_scale(path: str, rows: tuple[int, int] | None = None, pmin: float = 3.0,
                  pmax: float = 40.0, vertical: bool = False) -> dict:
    a = np.asarray(Image.open(path).convert("L"), dtype=float)
    if vertical:
        a = a.T
    h = a.shape[0]
    if rows is None:
        best = None
        for y in range(0, h - 12, 4):
            p, pw = _period_fft(a[y:y + 12].mean(0), pmin, pmax)
            if best is None or pw > best[2]:
                best = (y, p, pw)
        rows = (best[0], best[0] + 12)
    s = a[rows[0]:rows[1]].mean(0)
    p_fft, _ = _period_fft(s, pmin, pmax)
    d = s - np.convolve(s, np.ones(31) / 31, mode="same")
    peaks, _ = find_peaks(-d, distance=max(int(p_fft * 0.6), 2), prominence=np.std(d) * 0.5)
    peaks = peaks[(peaks > 2) & (peaks < len(d) - 3)]
    pc = []
    for i in peaks:
        y0, y1, y2 = d[i - 1], d[i], d[i + 1]
        den = y0 - 2 * y1 + y2
        pc.append(i + (0.5 * (y0 - y2) / den if den != 0 else 0.0))
    pc = np.array(pc)
    if len(pc) < 3:
        raise ValueError("Не нашёл деления линейки. Нужна чёткая фотография миллиметровых делений поперёк кадра.")
    k = np.round((pc - pc[0]) / p_fft)
    A = np.vstack([k, np.ones_like(k)]).T
    (px_per_mm, x0), *_ = np.linalg.lstsq(A, pc, rcond=None)
    resid = pc - A @ np.array([px_per_mm, x0])
    thirds = []
    for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)):
        m = (pc >= lo * len(s)) & (pc < hi * len(s))
        if m.sum() >= 5:
            thirds.append(float(np.polyfit(k[m], pc[m], 1)[0]))
    return dict(px_per_mm=float(px_per_mm), mm_per_px=float(1 / px_per_mm), rows=list(rows),
                ticks=int(len(pc)), resid_rms_px=float(resid.std()),
                px_per_mm_by_third=thirds,
                nonuniformity=float((max(thirds) - min(thirds)) / px_per_mm) if thirds else None,
                period_fft=float(p_fft))
