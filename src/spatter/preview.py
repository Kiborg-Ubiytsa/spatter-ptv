"""Проверочная картинка: что конвейер видит на паре соседних кадров.

Помогает подобрать пороги и маску на настоящих данных: серым затемнена область,
где частицы не ищутся (монетка, блики, края); рамками обведены найденные частицы,
стрелками показаны связи с соседним кадром и их корреляция R.
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from .config import Config
from .detect import FrameSource
from .io import list_frames
from .link import link_pair


def preview(cfg: Config, index: int, out, frame_number: int | None = None, refs=None) -> dict:
    """Рисует пару кадров с найденными частицами и связями.

    out — путь к PNG или файловый объект (например, io.BytesIO).
    """
    refs = refs if refs is not None else list_frames(cfg.frames)
    if len(refs) < 2:
        raise ValueError("в наборе меньше двух кадров")
    if frame_number is not None:
        nums = [r.number for r in refs]
        index = nums.index(frame_number)
    index = min(max(index, 0), len(refs) - 2)
    src = FrameSource(refs, cfg)
    a = src.process(index)
    b = src.process(index + 1)
    links = link_pair(a, b, cfg)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10.5), dpi=110)
    for ax, fd, title in ((axes[0], a, "кадр"), (axes[1], b, "следующий кадр")):
        raw = src.frame(fd.idx)
        img = np.log1p(np.clip(raw, 0, None)) / np.log1p(255)
        ax.imshow(img, cmap="gray", vmin=0, vmax=0.6, interpolation="nearest")
        shade = np.zeros(raw.shape + (4,))
        shade[~fd.valid] = (0.35, 0.2, 0.45, 0.45)
        ax.imshow(shade, interpolation="nearest")
        for d in fd.detections:
            col = "#ffb000" if not d["truncated"] else "#ff5d50"
            ax.add_patch(Rectangle((d["x0"] - 0.5, d["y0"] - 0.5), d["x1"] - d["x0"], d["y1"] - d["y0"],
                                   fill=False, ec=col, lw=1))
            ax.plot(d["x"], d["y"], "+", color=col, ms=6)
            if np.isfinite(d["front_x"]):
                ax.plot(d["front_x"], d["front_y"], "o", mfc="none", mec="#42d9c8", ms=5)
            ax.text(d["x0"], d["y0"] - 3, f"{d['k']}: SNR {d['snr']:.0f}", color=col, fontsize=7)
        ax.set_title(f"{title} № {refs[fd.idx].number}: частиц {len(fd.detections)}, "
                     f"шум σ = {fd.noise:.2f} отсч.", fontsize=10, loc="left")
        ax.set_axis_off()
    for l in links:
        da = a.detections[l["k_a"]]
        axes[0].add_patch(FancyArrowPatch((da["x"], da["y"]), (da["x"] + l["dx"], da["y"] + l["dy"]),
                                          arrowstyle="->", color="#42d9c8", lw=1.2, mutation_scale=10))
        r_txt = f"R={l['ncc']:.2f}" if np.isfinite(l["ncc"]) else "R —"
        axes[0].text(da["x"] + l["dx"] / 2, da["y"] + l["dy"] / 2 - 4, r_txt, color="#42d9c8", fontsize=7)
    fig.text(0.01, 0.005, "жёлтое — частица целиком в рабочей области, красное — касается маски или края; "
             "кружок — передний край следа; стрелка — связь по кросс-корреляции",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, format="png")
    plt.close(fig)
    return dict(frame=refs[index].number, index=index, frames=len(refs),
                detections=[len(a.detections), len(b.detections)],
                links=len(links), noise=[float(a.noise), float(b.noise)],
                ncc=[round(float(l["ncc"]), 3) if np.isfinite(l["ncc"]) else None for l in links])
