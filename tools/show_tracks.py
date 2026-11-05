"""Рисует поверх наложения, как программа собрала частицы: у каждой частицы свой цвет.

    python tools/show_tracks.py <папка результатов> --frames 5400 5440 [--box x0 y0 x1 y1]

--frames — номера кадров (из имён файлов): за всю запись линий слишком много, бери
окно в 30–50 кадров. --box — участок кадра в пикселях, чтобы рассмотреть поближе.

Нужны stack.png, detections.csv.gz и particles.csv из папки результатов. Пишет рядом
tracks_by_particle.png и ничего больше не меняет.

Как читать: одна цепочка бусин должна быть одного цвета от начала до конца.
Цвет меняется посреди цепочки — траекторию разрезали на несколько частиц.
Линия перескакивает с одной цепочки на соседнюю — программа перепутала частицы.
Кружок — первая точка частицы.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

COLORS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
          "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#fffac8"]


def draw(ax, img, groups, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255 * 2.2, interpolation="nearest")
    for n, (_, g) in enumerate(groups):
        g = g.sort_values("frame")
        c = COLORS[n % len(COLORS)]
        ax.plot(g.x, g.y, "-", color=c, lw=0.9)
        ax.plot(g.x, g.y, "o", color=c, ms=1.6)
        ax.plot(g.x.iloc[0], g.y.iloc[0], "o", mfc="none", mec=c, ms=5, mew=0.9)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_axis_off()


def main(run_dir, box=None, truth_tracks=None, frames=None):
    D = pd.read_csv(os.path.join(run_dir, "detections.csv.gz"))
    P = pd.read_csv(os.path.join(run_dir, "particles.csv"))
    img = np.asarray(Image.open(os.path.join(run_dir, "stack.png")).convert("L"), float)
    D = D[D.track.isin(set(P.particle))]
    if frames:
        D = D[(D.frame >= frames[0]) & (D.frame < frames[1])]
    if box:
        x0, y0, x1, y1 = box
        D = D[(D.x >= x0) & (D.x < x1) & (D.y >= y0) & (D.y < y1)]
    rng = np.random.default_rng(0)
    order = rng.permutation(D.track.unique())          # соседние частицы — разные цвета
    groups = [(t, D[D.track == t]) for t in order]
    panels = [(groups, f"как собрала программа: {len(groups)} частиц")]
    if truth_tracks is not None:
        T = truth_tracks[truth_tracks.set_index(["frame", "k"]).index.isin(D.set_index(["frame", "k"]).index)]
        tg = [(t, g) for t, g in T.groupby("truth")]
        panels.append((tg, f"на самом деле: {len(tg)} частиц"))
    h, w = img.shape
    fig, axs = plt.subplots(len(panels), 1, figsize=(12, 5.2 * len(panels) * h / w * 2.4), dpi=170)
    axs = np.atleast_1d(axs)
    for ax, (g, title) in zip(axs, panels):
        draw(ax, img, g, title)
        if box:
            ax.set_xlim(box[0], box[2])
            ax.set_ylim(box[3], box[1])
    fig.tight_layout()
    out = os.path.join(run_dir, "tracks_by_particle.png")
    fig.savefig(out)
    plt.close(fig)
    print(out)
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--frames", type=int, nargs=2)
    p.add_argument("--box", type=int, nargs=4)
    a = p.parse_args()
    main(a.run_dir, a.box, frames=a.frames)
