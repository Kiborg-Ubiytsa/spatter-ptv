"""Наложение всех кадров: максимум остатка (кадр − фон) по записи.

Каждый пиксель берёт самое яркое значение, которое в нём было за всю запись,
поэтому на одной картинке видны следы всех частиц — весь веер разлёта.
Там, где частицы не ищутся (монетка, блики), показывается сам фон, чтобы было
видно, откуда летят частицы.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

STACK_MAX = "stack_max.npy"
BACKGROUND = "background.npy"
PREVIEW = "stack.png"


def display_array(smax: np.ndarray, bg: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Яркость 0…1 для показа: корень из нормированного сигнала (слабые следы тоже видны)."""
    sig = np.clip(smax, 0, None).astype(np.float64)
    vals = sig[valid] if valid.any() else sig.ravel()
    hi = np.percentile(vals, 99.95) if vals.size else 1.0
    floor = np.percentile(vals, 50) if vals.size else 0.0
    scale = max(hi - floor, 1e-6)
    a = np.clip((sig - floor) / scale, 0, 1)
    b = np.clip(bg.astype(np.float64) / max(float(bg.max()), 1e-6), 0, 1) * 0.55
    out = np.where(valid, a, np.maximum(b, a * 0.3))
    return np.sqrt(out)


def colorize(a: np.ndarray) -> np.ndarray:
    from matplotlib import colormaps
    rgb = colormaps["inferno"](a)[..., :3]
    return (rgb * 255).astype(np.uint8)


def save_stack(out_dir: str, smax: np.ndarray, bg: np.ndarray, valid: np.ndarray) -> str:
    np.save(os.path.join(out_dir, STACK_MAX), smax.astype(np.float32))
    np.save(os.path.join(out_dir, BACKGROUND), bg.astype(np.float32))
    path = os.path.join(out_dir, PREVIEW)
    Image.fromarray(colorize(display_array(smax, bg, valid))).save(path)
    return path


def load_stack(run_dir: str):
    p = os.path.join(run_dir, STACK_MAX)
    if not os.path.exists(p):
        return None
    smax = np.load(p)
    bp = os.path.join(run_dir, BACKGROUND)
    bg = np.load(bp) if os.path.exists(bp) else np.zeros_like(smax)
    vp = os.path.join(run_dir, "valid_mask.png")
    valid = (np.asarray(Image.open(vp)) > 0) if os.path.exists(vp) else np.ones(smax.shape, bool)
    return smax, bg, valid
