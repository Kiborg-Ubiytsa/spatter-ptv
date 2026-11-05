"""Графики для диплома: распределения скоростей, углов (гистограмма и роза), размеров и карта видимости.

Каждый график сохраняется в PNG (200 dpi) и PDF (вектор, для LaTeX), а числа,
по которым он построен, — в figures/tables/*.csv.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Rectangle, Wedge

from ..acceptance import acceptance_one, entry_point
from ..source import from_source, normalize_rect
from .style import STYLE as S, ru_number

NICE = np.array([0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50])
FIGURES = ("stack", "speed", "angle", "rose", "size", "visibility")
SELECTION = "selection.json"


# --------------------------------------------------------------------------- общие детали
def _angle_edges(angles, b: float) -> np.ndarray:
    """Края бинов углов: от −90° до 90°, шире — если есть частицы, летящие чуть назад
    (трекер пропускает до max_angle_from_normal_deg), иначе они молча выпали бы из графика."""
    a = np.asarray(angles, float)
    a = a[np.isfinite(a)]
    lo = min(-90.0, float(np.floor(a.min() / b) * b)) if a.size else -90.0
    hi = max(90.0, float(np.ceil(a.max() / b) * b)) if a.size else 90.0
    return np.arange(lo, hi + b / 2, b)


def _nice(x: float) -> float:
    return float(NICE[np.argmin(np.abs(np.log(NICE / max(x, 1e-9))))])


def _ticks(lo: float, hi: float, n: int = 6) -> np.ndarray:
    step = _nice((hi - lo) / n)
    return np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)


def _fmt(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return ru_number(v, 0)
    return ru_number(v, 1 if abs(v * 10 - round(v * 10)) < 1e-9 else 2)


def _figure(size=(8.0, 5.0)):
    fig = plt.figure(figsize=size, dpi=200)
    fig.patch.set_facecolor(S.bg)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.17)
    return fig, ax


def _style_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(S.axis)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", colors=S.axis, length=3, width=0.8, labelcolor=S.ink_dim, pad=3)
    ax.tick_params(axis="y", length=0, labelcolor=S.ink_dim, pad=4)
    ax.grid(axis="y", color=S.grid, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(S.tick_font)


def _labels(ax, xlabel: str, ylabel: str = "Число частиц"):
    ax.set_xlabel(xlabel, fontproperties=S.label_font, color=S.ink, labelpad=4)
    ax.set_ylabel(ylabel, fontproperties=S.label_font, color=S.ink, labelpad=4)


def _y_ticks(ax, ymax: float):
    """Деления по счёту частиц: только «круглые» шаги."""
    steps = np.array([1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000])
    step = steps[np.argmin(np.abs(np.log(steps / max(ymax / 5, 1e-9))))]
    yt = np.arange(0, ymax + step * 0.5, step)
    ax.set_ylim(0, max(ymax, yt[-1]) * 1.02)
    ax.set_yticks(yt, [_fmt(v) for v in yt])


def _bars(ax, edges, counts, color):
    """Столбики с зазором 2 px цвета фона между соседними."""
    x0, x1 = ax.get_xlim()
    px_per_unit = ax.get_window_extent().width / (x1 - x0)
    gap = 2.0 * 200 / 72 / 2 / px_per_unit
    for left, right, c in zip(edges[:-1], edges[1:], counts):
        if c > 0:
            ax.add_patch(Rectangle((left + gap / 2, 0), (right - left) - gap, c, facecolor=color,
                                   edgecolor="none", zorder=2))


def _step(ax, edges, counts, color):
    xs = np.concatenate([[edges[0]], np.repeat(edges, 2)[1:-1], [edges[-1]]])
    ys = np.concatenate([[0], np.repeat(counts, 2), [0]])
    ax.plot(xs, ys, color=color, lw=1.6, solid_joinstyle="miter", zorder=3)


def _legend(fig, items):
    """Легенда над графиком: цветной квадрат или линия + подпись цветом текста."""
    handles = []
    for kind, color, text in items:
        if kind == "bar":
            handles.append(plt.Rectangle((0, 0), 1, 1, color=color, label=text))
        else:
            handles.append(plt.Line2D([0], [0], color=color, lw=1.6, label=text))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.995), ncol=len(handles),
               frameon=False, prop=S.label_font, labelcolor=S.ink, handlelength=1.4, columnspacing=1.6)


def _note(fig, text: str, y: float = 0.015, va: str = "bottom"):
    fig.text(0.015, y, text, fontproperties=S.label_font, fontsize=S.note_size, color=S.ink_dim,
             ha="left", va=va)


def _median_line(ax, x, label):
    ax.axvline(x, color=S.ink_dim, lw=0.9, ls=(0, (4, 3)), zorder=4)
    ax.text(x, ax.get_ylim()[1] * 0.97, " " + label, color=S.ink, ha="left", va="top",
            fontproperties=S.label_font, fontsize=S.note_size, zorder=5)


def _save(fig, out_base: str):
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    fig.savefig(out_base + ".png", dpi=200)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)


def _weights(P: pd.DataFrame, use: bool) -> np.ndarray:
    return P["weight"].to_numpy() if use and "weight" in P else np.ones(len(P))


def _wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def _subtitle(n: int, summary: dict, weighted: bool, extra: str = "") -> str:
    parts = [f"N = {n}"]
    if summary.get("fps"):
        parts.append(f"{ru_number(summary['fps'], 0)} кадр/с")
    parts.append(f"{ru_number(summary.get('mm_per_px', 0), 3)} мм/пикс")
    if weighted:
        parts.append("с поправкой на поле зрения")
    if summary.get("selection_max_blur_px") is not None:
        parts.append(f"резкие: размытие края ≤ {ru_number(summary['selection_max_blur_px'], 2)} пикс")
    if summary.get("selection_source"):
        parts.append("только из источника")
    if extra:
        parts.append(extra)
    return " · ".join(parts)


# --------------------------------------------------------------------------- скорости
def fig_speed(P, summary, out, cfg):
    weighted = cfg.analysis.acceptance_correction
    cone = cfg.plots.speed_cone_deg
    sel = P if cone is None else P[P.angle_deg.abs() <= cone]
    w = _weights(sel, weighted)
    sp, vn = sel.speed_m_s.to_numpy(), sel.v_normal_m_s.to_numpy()
    hi = cfg.plots.speed_max_m_s or (float(np.quantile(sp, 0.995)) * 1.08 if len(sp) else 10)
    width = _nice(max(hi / 25, 0.1))
    edges = np.arange(0, hi + width, width)
    c_sp, _ = np.histogram(sp, edges, weights=w)
    c_vn, _ = np.histogram(vn, edges, weights=w)
    extra = f"конус ±{ru_number(cone, 0)}° от нормали" if cone is not None else ""
    fig, ax = _figure()
    ax.set_xlim(0, edges[-1])
    _y_ticks(ax, max(c_sp.max(initial=0), c_vn.max(initial=0)) * 1.15 + 1e-9)
    xt = _ticks(0, edges[-1])
    ax.set_xticks(xt, [_fmt(v) for v in xt])
    _bars(ax, edges, c_sp, S.series[0])
    _step(ax, edges, c_vn, S.series[1])
    if len(sp):
        med = _wmedian(sp, w)
        _median_line(ax, med, "медиана " + ru_number(med, 1) + " м/с")
    _labels(ax, "Скорость, м/с")
    _style_axes(ax)
    _legend(fig, [("bar", S.series[0], "скорость в плоскости кадра"),
                  ("line", S.series[1], "вдоль нормали (точно)")])
    _note(fig, _subtitle(len(sel), summary, weighted, extra))
    _save(fig, os.path.join(out, "speed"))
    return pd.DataFrame(dict(left=edges[:-1], right=edges[1:], speed=c_sp, v_normal=c_vn))


# --------------------------------------------------------------------------- углы
def reliable_angle_limits(P, summary, cfg, valid) -> tuple[float, float] | None:
    """Углы, за которыми частицу медианной скорости видно меньше чем в половине случаев."""
    if valid is None or P.empty:
        return None
    fps = summary["fps"]
    duty = summary.get("duty_used") or 1.0
    v = float(np.nanmedian(np.hypot(P.vx_px_s, P.vy_px_s))) / fps
    ex, ey = float(np.nanmedian(P.entry_x)), float(np.nanmedian(P.entry_y))
    wpx = float(np.nanmedian(P.width_px))
    a0 = np.radians(cfg.geometry.normal_deg)
    angs = np.arange(-89, 90, 1.0)
    acc = np.array([acceptance_one(ex, ey, v * np.cos(a0 + np.radians(a)), -v * np.sin(a0 + np.radians(a)),
                                   duty, valid, 2 + 0.75 * wpx, cfg.analysis.use_single_frame,
                                   (cfg.analysis.single_min_aspect - 1) * 1.5 * wpx) for a in angs])
    ok = acc >= 0.5
    if not ok.any():
        return None
    return float(angs[ok].min()), float(angs[ok].max())


def fig_angle(P, summary, out, cfg, lim):
    weighted = cfg.analysis.acceptance_correction
    w = _weights(P, weighted)
    b = cfg.plots.angle_bin_deg
    edges = _angle_edges(P.angle_deg, b)
    c, _ = np.histogram(P.angle_deg, edges, weights=w)
    c_raw, _ = np.histogram(P.angle_deg, edges)
    fig, ax = _figure()
    ax.set_xlim(edges[0], edges[-1])
    _y_ticks(ax, max(c.max(initial=0), c_raw.max(initial=0)) * 1.15 + 1e-9)
    xt = np.arange(np.ceil(edges[0] / 30) * 30, edges[-1] + 1e-9, 30)
    ax.set_xticks(xt, [f"{int(v)}" for v in xt])
    if lim is not None:
        for a, bb in ((edges[0], lim[0]), (lim[1], edges[-1])):
            if bb > a:
                ax.axvspan(a, bb, facecolor=S.shade, edgecolor="none", lw=0, zorder=1, alpha=0.7)
    _bars(ax, edges, c, S.series[0])
    if weighted:
        _step(ax, edges, c_raw, S.series[1])
    _labels(ax, "Угол к нормали, °  (+ вверх по кадру)")
    _style_axes(ax)
    items = [("bar", S.series[0], "с поправкой" if weighted else "частицы")]
    if weighted:
        items.append(("line", S.series[1], "как измерено"))
    if lim is not None:
        items.append(("bar", S.shade, "мало видно"))
    _legend(fig, items)
    _note(fig, _subtitle(len(P), summary, weighted))
    _save(fig, os.path.join(out, "angle"))
    return pd.DataFrame(dict(left=edges[:-1], right=edges[1:], weighted=c, raw=c_raw))


def _nice_count(v: float) -> float:
    if v <= 0:
        return 0.0
    e = 10 ** np.floor(np.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * e * 1.25:
            return float(m * e)
    return float(10 * e)


def fig_rose(P, summary, out, cfg):
    """Роза-диаграмма (полярная гистограмма) углов вылета.

    Нормаль смотрит вверх, положительные углы — против часовой стрелки. Радиус
    лепестка пропорционален √N (N — число частиц в секторе), поэтому площадь
    лепестка пропорциональна N и широкие лепестки не преувеличиваются.
    """
    weighted = cfg.analysis.acceptance_correction
    w = _weights(P, weighted)
    b = cfg.plots.rose_bin_deg
    edges = _angle_edges(P.angle_deg, b)
    c, _ = np.histogram(P.angle_deg, edges, weights=w)
    below = max(edges[-1] - 90.0, -90.0 - edges[0], 0.0)   # лепестки ниже горизонта (частицы летят назад)
    fig, ax = _figure(size=(8.0, 4.8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.04)
    r = np.sqrt(c)
    R = max(r.max(initial=1), 1)
    gap = 0.6                                         # зазор между лепестками, градусы
    for lo, hi, rr in zip(edges[:-1], edges[1:], r):
        if rr > 0:
            ax.add_patch(Wedge((0, 0), rr, 90 + lo + gap / 2, 90 + hi - gap / 2, facecolor=S.series[0],
                               edgecolor="none", zorder=3))
    levels = sorted({_nice_count((R * k / 3) ** 2) for k in (1, 2, 3)})
    for v in [v for v in levels if 0 < np.sqrt(v) <= R * 1.1]:
        rv = np.sqrt(v)
        ax.add_patch(Arc((0, 0), 2 * rv, 2 * rv, theta1=0, theta2=180, color=S.grid, lw=0.6, zorder=1))
        ax.text(rv, -0.035 * R, _fmt(v), ha="center", va="top", color=S.ink_dim,
                fontproperties=S.tick_font, zorder=4)
    for a in range(-90, 91, 30):
        ang = np.radians(90 + a)
        ax.plot([0, R * 1.06 * np.cos(ang)], [0, R * 1.06 * np.sin(ang)], color=S.grid, lw=0.6,
                zorder=1, solid_capstyle="butt")
        rl = R * (1.18 if abs(a) == 90 else 1.13)
        ax.text(rl * np.cos(ang), rl * np.sin(ang), f"{a}°", ha="center", va="center",
                color=S.ink_dim, fontproperties=S.tick_font, zorder=4)
    ax.plot([-R * 1.04, R * 1.04], [0, 0], color=S.axis, lw=0.8, zorder=2, solid_capstyle="butt")
    ax.set_aspect("equal")
    ax.set_xlim(-R * 1.3, R * 1.3)
    ax.set_ylim(-R * max(0.14, np.sin(np.radians(below)) + 0.06), R * 1.2)
    ax.axis("off")
    _note(fig, _subtitle(len(P), summary, weighted), y=0.975, va="top")
    _note(fig, "радиус ~ √N: площадь лепестка = число частиц · нормаль вверх, + углы против часовой")
    _save(fig, os.path.join(out, "rose"))
    return pd.DataFrame(dict(left=edges[:-1], right=edges[1:], weighted=c))


# --------------------------------------------------------------------------- размеры
def fig_size(P, summary, out, cfg):
    weighted = cfg.analysis.acceptance_correction
    w = _weights(P, weighted)
    x = P.width_mm.to_numpy()
    s = summary.get("mm_per_px", 0.1288)
    hi = float(np.quantile(x, 0.995)) * 1.1 if len(x) else 1
    width = _nice(max(hi / 30, s / 2))
    edges = np.arange(0, hi + width, width)
    c, _ = np.histogram(x, edges, weights=w)
    fig, ax = _figure()
    ax.set_xlim(0, edges[-1])
    _y_ticks(ax, c.max(initial=0) * 1.15 + 1e-9)
    xt = _ticks(0, edges[-1])
    ax.set_xticks(xt, [_fmt(v) for v in xt])
    limit = 2 * s
    ax.axvspan(0, limit, facecolor=S.shade, edgecolor="none", lw=0, zorder=1)
    _bars(ax, edges, c, S.series[0])
    if len(x):
        med = _wmedian(x, w)
        _median_line(ax, med, "медиана " + ru_number(med, 2) + " мм")
    _labels(ax, "Видимая ширина следа на полувысоте, мм")
    _style_axes(ax)
    _legend(fig, [("bar", S.series[0], "частицы"),
                  ("bar", S.shade, f"меньше 2 пикселей ({ru_number(limit, 2)} мм)")])
    _note(fig, _subtitle(len(P), summary, weighted))
    _save(fig, os.path.join(out, "size"))
    return pd.DataFrame(dict(left=edges[:-1], right=edges[1:], weighted=c))


# --------------------------------------------------------------------------- карта видимости
def fig_visibility(P, summary, out, cfg, valid):
    """Доля частиц, которые удалось бы измерить, в зависимости от скорости и угла."""
    if valid is None or P.empty:
        return None
    fps = summary["fps"]
    duty = summary.get("duty_used") or 1.0
    s = summary["mm_per_px"]
    ex, ey = float(np.median(P.entry_x)), float(np.median(P.entry_y))
    wpx = float(np.nanmedian(P.width_px))
    vmax = float(np.quantile(P.speed_m_s, 0.99)) * 1.5
    speeds = np.linspace(vmax / 40, vmax, 40)
    angs = np.arange(-88, 89, 4.0)
    A = np.zeros((len(speeds), len(angs)))
    a0 = cfg.geometry.normal_deg
    for i, v in enumerate(speeds):
        vf = v * 1000 / s / fps
        for j, a in enumerate(angs):
            t = np.radians(a0 + a)
            A[i, j] = acceptance_one(ex, ey, vf * np.cos(t), -vf * np.sin(t), duty, valid,
                                     2 + 0.75 * wpx, cfg.analysis.use_single_frame,
                                     (cfg.analysis.single_min_aspect - 1) * 1.5 * wpx, n_phase=32)
    fig, ax = _figure()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", S.sequential)
    da, dv = angs[1] - angs[0], speeds[1] - speeds[0]
    im = ax.imshow(A, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1,
                   extent=[angs[0] - da / 2, angs[-1] + da / 2, speeds[0] - dv / 2, speeds[-1] + dv / 2],
                   interpolation="nearest", zorder=1)
    ax.scatter(P.angle_deg, P.speed_m_s, s=6, facecolors=S.bg, edgecolors=S.ink, linewidths=0.4, zorder=3)
    ax.set_xlim(-90, 90)
    ax.set_ylim(0, speeds[-1])
    xt = np.arange(-90, 91, 30)
    ax.set_xticks(xt, [f"{int(v)}" for v in xt])
    yt = _ticks(0, speeds[-1], 5)
    ax.set_yticks(yt, [_fmt(v) for v in yt])
    _labels(ax, "Угол к нормали, °", "Скорость, м/с")
    _style_axes(ax)
    ax.grid(False)
    ax.contour(np.linspace(angs[0], angs[-1], len(angs)), speeds, A, levels=[0.5], colors=[S.ink_dim],
               linewidths=0.9, linestyles="dashed", zorder=2)
    fig.subplots_adjust(right=0.86)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("доля измеримых частиц", fontproperties=S.label_font, color=S.ink)
    cb.outline.set_visible(False)
    _note(fig, "пунктир — половина частиц измерима; точки — измеренные частицы")
    _save(fig, os.path.join(out, "visibility"))
    return pd.DataFrame(A, index=np.round(speeds, 3), columns=angs)


# --------------------------------------------------------------------------- наложение
def fig_stack(results_dir, summary, out):
    """Наложение всех кадров — веер разлёта целиком, оси в миллиметрах."""
    from ..stack import colorize, display_array, load_stack
    st = load_stack(results_dir)
    if st is None:
        return None
    smax, bg, valid = st
    s = summary.get("mm_per_px", 0.1288)
    h, w = smax.shape
    img_w = 7.1                                      # ширина картинки, дюймы
    img_h = img_w * h / w
    fig_h = img_h + 1.05
    fig = plt.figure(figsize=(8.0, fig_h), dpi=200)
    fig.patch.set_facecolor(S.bg)
    ax = fig.add_axes([0.09, 0.8 / fig_h, img_w / 8.0, img_h / fig_h])
    ax.imshow(colorize(display_array(smax, bg, valid)), extent=[0, w * s, h * s, 0], interpolation="nearest")
    src = summary.get("selection_source")
    if src:
        x0, y0, x1, y1 = src
        ax.add_patch(Rectangle((x0 * s, y0 * s), (x1 - x0) * s, (y1 - y0) * s, fill=False, ec="#ffffff",
                               lw=1.0, ls=(0, (3, 2)), zorder=3))
        ax.text(x1 * s, y0 * s, " источник", color="#ffffff", fontproperties=S.tick_font, fontsize=8,
                ha="left", va="bottom", zorder=3)
    ax.set_xlabel("x, мм", fontproperties=S.label_font, color=S.ink, labelpad=2)
    ax.set_ylabel("y, мм", fontproperties=S.label_font, color=S.ink, labelpad=2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=S.axis, labelcolor=S.ink_dim, length=3)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(S.tick_font)
    _note(fig, f"наложение {summary.get('frames', '')} кадров: в каждом пикселе — максимум (кадр − фон) за запись")
    _save(fig, os.path.join(out, "stack"))
    return pd.DataFrame(dict(width_px=[w], height_px=[h], mm_per_px=[s]))


def read_selection(results_dir: str) -> dict:
    p = os.path.join(results_dir, SELECTION)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f) or {}


KEEP = "keep"          # apply_selection(..., source=KEEP) — оставить прежнюю область источника


def apply_selection(results_dir: str, max_blur_px: float | None, source=KEEP) -> pd.DataFrame:
    """Отмечает в particles.csv отобранные частицы (столбец selected) и запоминает отбор.

    max_blur_px — допустимое размытие края, пикс (частицы из фокального слоя); None — без
    отбора по резкости. source — область источника [x0, y0, x1, y1] в пикселях: остаются
    частицы, чья траектория, продлённая назад, проходит через неё (без рикошетов от стенок);
    None — без отбора по источнику; KEEP — как было в selection.json.
    """
    path = os.path.join(results_dir, "particles.csv")
    P = pd.read_csv(path)
    if isinstance(source, str) and source == KEEP:
        source = read_selection(results_dir).get("source")
    source = normalize_rect(source)
    if max_blur_px is None:
        sharp = np.ones(len(P), bool)
    else:
        # сравнение с точностью 0,01 пикс — так же, как считает окно приложения
        sharp = (P["blur_px"].fillna(np.inf).round(2) <= round(float(max_blur_px), 2)).to_numpy()
    src_ok = from_source(P, source)
    P["from_source"] = src_ok
    P["selected"] = sharp & src_ok
    P.to_csv(path, index=False)
    with open(os.path.join(results_dir, SELECTION), "w", encoding="utf-8") as f:
        json.dump(dict(max_blur_px=max_blur_px, source=source, kept=int(P["selected"].sum()),
                       from_source=int(src_ok.sum()), total=int(len(P))), f, ensure_ascii=False, indent=2)
    return P


# --------------------------------------------------------------------------- всё сразу
def make_all(results_dir: str, cfg, progress=None) -> list[str]:
    """Строит все графики в results_dir/figures и возвращает пути к PNG.

    Если задан отбор по резкости (selection.json), распределения строятся только
    по отобранным частицам; наложение — по всем кадрам.
    """
    from PIL import Image
    P = pd.read_csv(os.path.join(results_dir, "particles.csv"))
    with open(os.path.join(results_dir, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    sel = read_selection(results_dir)
    if sel and "selected" not in P:
        # обработку перезапустили в той же папке: прежний отбор применяется к новым частицам
        P = apply_selection(results_dir, sel.get("max_blur_px"), source=sel.get("source"))
        sel = read_selection(results_dir)
    summary["selection_max_blur_px"] = sel.get("max_blur_px")
    summary["selection_source"] = sel.get("source")
    if "selected" in P:
        P = P[P["selected"].astype(bool)].copy()
    out = os.path.join(results_dir, "figures")
    stack_table = fig_stack(results_dir, summary, out)
    if P.empty:
        return [os.path.join(out, "stack.png")] if stack_table is not None else []
    vp = os.path.join(results_dir, "valid_mask.png")
    valid = (np.asarray(Image.open(vp)) > 0) if os.path.exists(vp) else None
    if valid is not None and "entry_x" not in P:
        fps = summary["fps"]
        e = [entry_point(r.x_first_px, r.y_first_px, r.vx_px_s / fps, r.vy_px_s / fps, valid) for r in P.itertuples()]
        P["entry_x"], P["entry_y"] = [a for a, _ in e], [b for _, b in e]
    lim = reliable_angle_limits(P, summary, cfg, valid) if cfg.analysis.acceptance_correction else None
    steps = [
        ("speed", lambda: fig_speed(P, summary, out, cfg)),
        ("angle", lambda: fig_angle(P, summary, out, cfg, lim)),
        ("rose", lambda: fig_rose(P, summary, out, cfg)),
        ("size", lambda: fig_size(P, summary, out, cfg)),
        ("visibility", lambda: fig_visibility(P, summary, out, cfg, valid)),
    ]
    tables, written = {}, []
    if stack_table is not None:
        written.append(os.path.join(out, "stack.png"))
    for k, (name, fn) in enumerate(steps):
        t = fn()
        if t is not None:
            tables[name] = t
            written.append(os.path.join(out, f"{name}.png"))
        if progress:
            progress("plots", k + 1, len(steps))
    tdir = os.path.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)
    for k, t in tables.items():
        t.to_csv(os.path.join(tdir, f"{k}.csv"), index=(k == "visibility"))
    if lim is not None:
        with open(os.path.join(results_dir, "summary.json"), encoding="utf-8") as f:
            stored = json.load(f)
        stored["reliable_angle_deg"] = list(lim)
        with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(stored, f, ensure_ascii=False, indent=2)
    return written
