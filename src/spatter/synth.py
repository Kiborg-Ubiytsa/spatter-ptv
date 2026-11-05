"""Синтетическая съёмка с известным ответом — для проверки конвейера.

Похожа на реальные кадры Basler acA720-520um: 720×300, 8 бит, тёмный фон,
обрезанный в нуле шум, яркая мерцающая монетка слева, блик кольца окна справа.
Частицы вылетают из монетки, летят по прямой с постоянной скоростью и за время
экспозиции рисуют размытый след («комету» с более ярким концом).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image


def _add_spot(img, x, y, sigma, amp):
    r = int(np.ceil(3 * sigma))
    xi, yi = int(round(x)), int(round(y))
    y0, y1 = max(yi - r, 0), min(yi + r + 1, img.shape[0])
    x0, x1 = max(xi - r, 0), min(xi + r + 1, img.shape[1])
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1] += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


def generate(out_dir: str, n_frames: int = 600, fps: float = 525.0, duty: float = 0.9,
             mm_per_px: float = 0.1288, rate_per_frame: float = 0.35, seed: int = 1,
             speed_median: float = 12.0, speed_sigma_log: float = 0.45,
             angle_sigma_deg: float = 25.0, width=(1.0, 3.0), shape=(300, 720),
             coin_x: float = 38.0, noise: float = 1.0, start_number: int = 5000,
             birth_spread_px: float = 18.0, depth_blur_px_per_mm: float | None = None) -> pd.DataFrame:
    """Пишет кадры *.bmp и truth.csv; возвращает таблицу настоящих параметров частиц.

    width — (медиана, разброс) ширины следа на полувысоте, мм (lognormal).

    depth_blur_px_per_mm — если задано, вылет трёхмерный: направления — конус вокруг
    нормали (угол от нормали θ = |N(0, angle_sigma_deg)|, азимут ψ равномерно), фокальная
    плоскость проходит через пятно. Частица, уходящая из плоскости на |z| мм, размывается:
    σ = √(σ₀² + (k·z)²) пикс, k = depth_blur_px_per_mm; полный сигнал при этом сохраняется,
    так что размытая частица ещё и тусклее. В truth: angle_deg и speed_m_s — проекция на
    кадр (то, что видит камера), theta_signed_deg — угол от нормали со знаком (такой
    спектр дал бы срез ровно по плоскости кадра), speed3d_m_s — полная скорость.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    h, w = shape
    dt = 1.0 / fps
    t_exp = duty * dt
    n_p = rng.poisson(rate_per_frame * n_frames)
    births = np.sort(rng.uniform(0, (n_frames - 2) * dt, n_p))
    speed = speed_median * np.exp(rng.normal(0, speed_sigma_log, n_p))          # м/с
    y_birth = h / 2 + rng.normal(0, birth_spread_px, n_p)
    fwhm_mm = width[0] * np.exp(rng.normal(0, np.log(width[1]) / 2, n_p))
    sig_px = fwhm_mm / mm_per_px / 2.3548
    peak = np.exp(rng.normal(np.log(20), 0.8, n_p))                            # отсчёты
    extra = {}
    if depth_blur_px_per_mm:
        theta = np.radians(np.clip(np.abs(rng.normal(0, angle_sigma_deg, n_p)), 0, 85))
        psi = rng.uniform(0, 2 * np.pi, n_p)
        dx, dy, dz = np.cos(theta), np.sin(theta) * np.cos(psi), np.sin(theta) * np.sin(psi)
        inplane = np.hypot(dx, dy)
        angle = np.degrees(np.arctan2(dy, dx))                                 # что видит камера
        speed3d = speed
        speed = speed3d * inplane
        vz_mm = speed3d * 1000 * dz                                            # мм/с, к камере
        extra = dict(speed3d_m_s=speed3d, theta_signed_deg=np.degrees(theta) * np.sign(np.cos(psi)),
                     out_of_plane_deg=np.degrees(np.arcsin(dz)))
    else:
        angle = np.clip(rng.normal(0, angle_sigma_deg, n_p), -80, 80)          # к нормали, + вверх
        vz_mm = np.zeros(n_p)
    v_px = speed * 1000 / mm_per_px                                            # пикс/с
    vx = v_px * np.cos(np.radians(angle))
    vy = -v_px * np.sin(np.radians(angle))                                     # y вниз

    truth = pd.DataFrame(dict(particle=np.arange(n_p), t_birth_s=births, speed_m_s=speed,
                              angle_deg=angle, width_mm=fwhm_mm, peak=peak,
                              x_birth=coin_x, y_birth=y_birth, **extra))
    yy, xx = np.mgrid[0:h, 0:w]
    ring = np.exp(-((np.hypot(xx - 40, (yy - 150) * 1.0) - 690) ** 2) / (2 * 6 ** 2))
    for f in range(n_frames):
        t0 = f * dt
        img = np.zeros(shape, np.float64)
        flick = 1.0 + 0.15 * np.sin(2 * np.pi * f / 37.0) + 0.05 * rng.normal()
        img[:, : int(coin_x)] = 255.0 * flick
        img[:, int(coin_x): int(coin_x) + 4] = 120.0 * flick
        img += 6.0 * flick * ring
        alive = np.nonzero((births < t0 + t_exp) & (births + 0.2 > t0))[0]
        for p in alive:
            ts = max(t0, births[p])
            te = t0 + t_exp
            if te <= ts:
                continue
            xs0 = coin_x + vx[p] * (ts - births[p])
            if xs0 > w + 50:
                continue
            path = v_px[p] * (te - ts)
            k = max(int(path / 0.7) + 1, 6)
            tt = np.linspace(ts, te, k)
            ramp = 0.35 + 0.65 * (tt - t0) / t_exp                 # конец следа ярче
            for ti, rm in zip(tt, ramp):
                x = coin_x + vx[p] * (ti - births[p])
                y = y_birth[p] + vy[p] * (ti - births[p])
                if -20 < x < w + 20 and -20 < y < h + 20:
                    sg, amp = sig_px[p], peak[p]
                    if depth_blur_px_per_mm:
                        z = vz_mm[p] * (ti - births[p])
                        sg = np.hypot(sig_px[p], depth_blur_px_per_mm * z)
                        amp = peak[p] * (sig_px[p] / sg) ** 2          # тот же полный сигнал
                        if amp < 0.05 * noise:
                            continue
                    _add_spot(img, x, y, sg, amp * rm * (1.0 / k) * max(path / (2.5 * sg), 1.0))
        img += rng.normal(0, noise, shape)
        img = np.clip(np.round(img), 0, 255).astype(np.uint8)
        name = f"Basler_acA720-520um__SYNTH__20261021_000000000_{start_number + f}.bmp"
        Image.fromarray(img, "L").save(os.path.join(out_dir, name))
    truth.to_csv(os.path.join(out_dir, "truth.csv"), index=False)
    return truth
