"""Сравнение результата конвейера с известным ответом синтетической съёмки."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp


def match_truth(P: pd.DataFrame, truth: pd.DataFrame, fps: float, mm_per_px: float,
                duty: float, start_number: int, coin_x: float = 38.0, tol_px: float = 30.0) -> pd.DataFrame:
    """Сопоставляет найденные частицы настоящим.

    Передний край первого следа найденной частицы — это её положение в конце
    экспозиции первого кадра; сравнивается с положением настоящей частицы в тот же
    момент. К расстоянию добавляется штраф за несовпадение вектора скорости.
    """
    dt = 1.0 / fps
    v_px = truth.speed_m_s.to_numpy() * 1000 / mm_per_px
    vx = v_px * np.cos(np.radians(truth.angle_deg.to_numpy()))
    vy = -v_px * np.sin(np.radians(truth.angle_deg.to_numpy()))
    born = truth.t_birth_s.to_numpy()
    cost = np.full((len(P), len(truth)), 1e6)
    for i, r in enumerate(P.itertuples()):
        t_end = (r.frame_first - start_number) * dt + duty * dt
        tt = t_end - born
        x = coin_x + vx * np.maximum(tt, 0)
        y = truth.y_birth.to_numpy() + vy * np.maximum(tt, 0)
        fx = r.x_front_first_px if np.isfinite(r.x_front_first_px) else r.x_first_px
        fy = r.y_front_first_px if np.isfinite(r.y_front_first_px) else r.y_first_px
        d = np.hypot(x - fx, y - fy)
        dv = np.hypot(vx - r.vx_px_s, vy - r.vy_px_s) / np.maximum(v_px, 1.0)
        c = d + 60.0 * dv
        ok = (tt > 0) & (d < tol_px + 0.15 * v_px * dt) & (dv < 0.5)
        cost[i, ok] = c[ok]
    ri, ci = linear_sum_assignment(cost)
    keep = cost[ri, ci] < 1e6
    M = P.iloc[ri[keep]].reset_index(drop=True).add_suffix("_found")
    T = truth.iloc[ci[keep]].reset_index(drop=True).add_suffix("_true")
    return pd.concat([M, T], axis=1)


def _wmedian(x, w) -> float:
    o = np.argsort(x)
    cw = np.cumsum(np.asarray(w, float)[o])
    return float(np.asarray(x)[o][np.searchsorted(cw, cw[-1] / 2)])


def ks_weighted(x, wx, y) -> float:
    """Расстояние Колмогорова — Смирнова между взвешенной выборкой x и выборкой y."""
    x, wx, y = np.asarray(x, float), np.asarray(wx, float), np.asarray(y, float)
    grid = np.sort(np.concatenate([x, y]))
    ox = np.argsort(x)
    cx = np.concatenate([[0.0], np.cumsum(wx[ox])]) / wx.sum()
    Fx = cx[np.searchsorted(x[ox], grid, side="right")]
    Fy = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    return float(np.max(np.abs(Fx - Fy)))


def assign_truth(dets: pd.DataFrame, truth: pd.DataFrame, fps: float, mm_per_px: float, duty: float,
                 start_number: int, coin_x: float = 38.0, tol_px: float = 5.0) -> np.ndarray:
    """Для каждой детекции — номер настоящей частицы, чей путь за экспозицию этого кадра
    проходит ближе tol_px от центра пятна (−1, если такой нет)."""
    dt = 1.0 / fps
    v_px = truth.speed_m_s.to_numpy() * 1000 / mm_per_px
    vx = v_px * np.cos(np.radians(truth.angle_deg.to_numpy()))
    vy = -v_px * np.sin(np.radians(truth.angle_deg.to_numpy()))
    born = truth.t_birth_s.to_numpy()
    yb = truth.y_birth.to_numpy()
    out = np.full(len(dets), -1)
    pos = {n: i for i, n in enumerate(dets.index)}
    for f, g in dets.groupby("frame"):
        t0 = (f - start_number) * dt
        te = t0 + duty * dt
        ts = np.maximum(t0, born)
        ii = np.nonzero((te > ts) & (born + 0.2 > t0))[0]
        if not len(ii):
            continue
        ax = coin_x + vx[ii] * (ts[ii] - born[ii])
        ay = yb[ii] + vy[ii] * (ts[ii] - born[ii])
        ex = vx[ii] * (te - ts[ii])
        ey = vy[ii] * (te - ts[ii])
        L2 = np.maximum(ex * ex + ey * ey, 1e-9)
        for n, x, y in zip(g.index, g.x.to_numpy(), g.y.to_numpy()):
            u = np.clip(((x - ax) * ex + (y - ay) * ey) / L2, 0, 1)
            d = np.hypot(ax + u * ex - x, ay + u * ey - y)
            j = int(np.argmin(d))
            if d[j] < tol_px:
                out[pos[n]] = ii[j]
    return out


def tracking_report(dets: pd.DataFrame, P: pd.DataFrame, truth_of_det: np.ndarray) -> dict:
    """Насколько верно собраны треки.

    duplicates — лишние строки particles.csv: одна настоящая частица дала несколько;
    mixed — строки, собранные из детекций двух и более настоящих частиц (перепутаны).
    """
    D = dets.assign(truth=truth_of_det)
    D = D[D.truth >= 0]
    if D.empty or P.empty:
        return dict(duplicates=0, duplicate_share=0.0, mixed=0, mixed_share=0.0, split_truths=0)
    major = D.groupby("track").truth.agg(lambda x: x.value_counts().index[0])
    n_truth = D.groupby("track").truth.nunique()
    t_of_p = P.particle.map(major)
    per_truth = t_of_p.dropna().value_counts()
    dup = int((per_truth - 1).clip(lower=0).sum())
    mixed = int(P.particle.map(n_truth).fillna(1).ge(2).sum())
    return dict(duplicates=dup, duplicate_share=dup / len(P), mixed=mixed, mixed_share=mixed / len(P),
                split_truths=int((per_truth >= 2).sum()))


def report(P: pd.DataFrame, truth: pd.DataFrame, M: pd.DataFrame) -> dict:
    rel = M.speed_m_s_found / M.speed_m_s_true - 1
    dang = M.angle_deg_found - M.angle_deg_true
    wr = M.width_mm_found / M.width_mm_true - 1
    out = dict(
        truth=len(truth), found=len(P), matched=len(M),
        completeness=len(M) / max(len(truth), 1), purity=len(M) / max(len(P), 1),
        speed_rel_err_median=float(rel.median()), speed_rel_err_iqr=float(rel.quantile(.75) - rel.quantile(.25)),
        angle_err_median_deg=float(dang.median()), angle_err_iqr_deg=float(dang.quantile(.75) - dang.quantile(.25)),
        width_rel_err_median=float(wr.median()), width_rel_err_iqr=float(wr.quantile(.75) - wr.quantile(.25)),
        ks_speed=float(ks_2samp(P.speed_m_s, truth.speed_m_s).statistic),
        ks_angle=float(ks_2samp(P.angle_deg, truth.angle_deg).statistic),
        ks_width=float(ks_2samp(P.width_mm, truth.width_mm).statistic),
    )
    if "weight" in P:
        out.update(
            weighted_total=float(P.weight.sum()),
            ks_speed_weighted=ks_weighted(P.speed_m_s, P.weight, truth.speed_m_s),
            ks_angle_weighted=ks_weighted(P.angle_deg, P.weight, truth.angle_deg),
            ks_width_weighted=ks_weighted(P.width_mm, P.weight, truth.width_mm),
        )
    for m in ("track", "streak"):
        sub = M[M.method_found == m]
        if len(sub):
            r = sub.speed_m_s_found / sub.speed_m_s_true - 1
            out[f"speed_rel_err_median_{m}"] = float(r.median())
            out[f"n_{m}"] = int(len(sub))
    return out


REGIMES = {
    # длинная выдержка: частица рисует штрих, видна 3–5 кадров
    "streaks": dict(duty=0.9, rate=0.1, gen=dict(birth_spread_px=30)),
    # короткая выдержка, медленные частицы: траектория — цепочка точек-бус на десятки кадров,
    # в кадре одновременно десятки частиц (как на настоящих записях лазерного плавления)
    "dots": dict(duty=0.1, rate=0.5, gen=dict(birth_spread_px=40, speed_median=1.0, speed_sigma_log=0.35,
                                             angle_sigma_deg=35)),
}


def run_validation(out_dir: str, n_frames: int = 2500, seed: int = 21, rate: float | None = None,
                   fps: float = 525.0, duty: float | None = None, workers: int = 0,
                   regime: str = "streaks") -> dict:
    """Синтетика → конвейер → сравнение с ответом; пишет report.json и validation.png.

    regime — «streaks» (штрихи) или «dots» (бусы), см. REGIMES.
    """
    import json
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .config import load_config
    from .pipeline import run
    from .synth import generate

    reg = REGIMES[regime]
    duty = reg["duty"] if duty is None else duty
    rate = reg["rate"] if rate is None else rate
    frames = os.path.join(out_dir, "frames")
    res = os.path.join(out_dir, "results")
    truth = generate(frames, n_frames=n_frames, fps=fps, duty=duty, seed=seed,
                     rate_per_frame=rate, **reg["gen"])
    cfg = load_config(None, frames=frames, output=res, workers=workers)
    cfg.camera.fps = fps
    summary = run(cfg, verbose=True)
    P = pd.read_csv(os.path.join(res, "particles.csv"))
    M = match_truth(P, truth, fps, cfg.camera.mm_per_px, duty, 5000)
    rep = report(P, truth, M)
    rep["regime"] = regime
    D = pd.read_csv(os.path.join(res, "detections.csv.gz"))
    rep.update(tracking_report(D, P, assign_truth(D, truth, fps, cfg.camera.mm_per_px, duty, 5000)))
    cone = cfg.plots.speed_cone_deg
    if cone is not None:
        t, p = truth[truth.angle_deg.abs() <= cone], P[P.angle_deg.abs() <= cone]
        rep["cone_deg"] = cone
        rep["cone_truth"] = int(len(t))
        rep["cone_weighted"] = float(p.weight.sum())
        rep["cone_ks_speed_weighted"] = ks_weighted(p.speed_m_s, p.weight, t.speed_m_s)
        rep["cone_speed_median_true"] = float(t.speed_m_s.median())
        rep["cone_speed_median_found"] = _wmedian(p.speed_m_s.to_numpy(), p.weight.to_numpy())
    rep["duty_true"] = duty
    rep["duty_est"] = summary.get("duty_used")
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150)
    specs = [
        ("speed_m_s", "Скорость, м/с", np.linspace(0, truth.speed_m_s.quantile(0.99) * 1.1, 26),
         truth if cone is None else truth[truth.angle_deg.abs() <= cone],
         P if cone is None else P[P.angle_deg.abs() <= cone]),
        ("angle_deg", "Угол к нормали, °", np.arange(-90, 95, 10), truth, P),
        ("width_mm", "Ширина следа, мм", np.linspace(0, truth.width_mm.quantile(0.99) * 1.1, 26), truth, P),
    ]
    for ax, (col, lab, bins, T, F) in zip(axs, specs):
        ax.hist(T[col], bins, color="#c3c2b7", label="заложено")
        ax.hist(F[col], bins, weights=F.weight, histtype="step", color="#2a78d6", lw=1.6, label="найдено, с поправкой")
        ax.hist(F[col], bins, histtype="step", color="#eb6834", lw=1.0, ls="--", label="найдено, без поправки")
        ax.set_xlabel(lab)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("Число частиц")
    if cone is not None:
        axs[0].set_title(f"частицы в конусе ±{cone:.0f}°", fontsize=9, loc="left")
    axs[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "validation.png"))
    plt.close(fig)
    return rep


def run_depth_validation(out_dir: str, n_frames: int = 6000, seed: int = 31, rate: float = 0.25,
                         blur_px_per_mm: float = 0.15, cone_deg: float = 35.0, fps: float = 525.0,
                         duty: float = 0.9, workers: int = 0, thresholds=None, slab_deg: float = 5.0) -> dict:
    """Проверка отбора по резкости: трёхмерный вылет, размытие растёт с удалением от фокальной плоскости.

    Настоящий «спектр в плоскости» — углы от нормали (со знаком) у частиц, которые летят
    почти в плоскости кадра: отклонение от неё меньше slab_deg. Такой спектр дал бы тонкий
    световой нож. Камера видит проекцию всех частиц; у летящих к камере или от неё
    проекция угла меньше настоящего, а скорость — меньше полной. Сравниваются спектры
    без отбора и с отбором по резкости.
    """
    import json
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .config import load_config
    from .pipeline import run
    from .synth import generate

    frames = os.path.join(out_dir, "frames")
    res = os.path.join(out_dir, "results")
    if not os.path.exists(os.path.join(frames, "truth.csv")):
        generate(frames, n_frames=n_frames, fps=fps, duty=duty, seed=seed, rate_per_frame=rate,
                 birth_spread_px=25, angle_sigma_deg=cone_deg, width=(0.3, 1.6),
                 depth_blur_px_per_mm=blur_px_per_mm)
    truth = pd.read_csv(os.path.join(frames, "truth.csv"))
    if not os.path.exists(os.path.join(res, "particles.csv")):
        cfg = load_config(None, frames=frames, output=res, workers=workers)
        cfg.camera.fps = fps
        run(cfg, verbose=True)
    P = pd.read_csv(os.path.join(res, "particles.csv"))
    P = P[np.isfinite(P.blur_px)]
    slab = truth[truth.out_of_plane_deg.abs() < slab_deg]
    target = slab.theta_signed_deg.to_numpy()
    thresholds = thresholds or [float(t) for t in np.round(np.quantile(P.blur_px, [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]), 2)]
    tgt_sd = float(np.std(target))
    tgt_speed = float(np.median(slab.speed3d_m_s))
    rows = []
    for t in [None] + list(thresholds):
        sel = P if t is None else P[P.blur_px <= t]
        if len(sel) < 10:
            continue
        sd = float(np.sqrt(np.cov(sel.angle_deg, aweights=sel.weight)))
        sp = float(np.median(sel.speed_m_s))
        rows.append(dict(max_blur_px=t, n=int(len(sel)),
                         ks_angle=ks_weighted(sel.angle_deg, sel.weight, target),
                         angle_sd=sd, angle_sd_err=sd / tgt_sd - 1,
                         speed_median=sp, speed_err=sp / tgt_speed - 1))
    # резкость против настоящего отклонения от плоскости (по сопоставленным частицам)
    M = match_truth(P, truth, fps, 0.1288, duty, 5000)
    rho = float(M[["blur_px_found", "out_of_plane_deg_true"]].abs().corr(method="spearman").iloc[0, 1])
    rep = dict(truth=len(truth), found=int(len(P)), matched=int(len(M)), blur_px_per_mm=blur_px_per_mm,
               cone_deg=cone_deg, slab_deg=slab_deg, slab_n=int(len(slab)),
               target_angle_sd=tgt_sd, target_speed_median=tgt_speed, spearman_blur_vs_out_of_plane=rho,
               sweep=rows)
    # лучший порог — где хуже из двух ошибок (разброс угла, медиана скорости) наименьшая
    best = min(rows[1:], key=lambda r: max(abs(r["angle_sd_err"]), abs(r["speed_err"]))) if len(rows) > 1 else None
    rep["best"] = best
    with open(os.path.join(out_dir, "report_depth.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), dpi=150)
    bins = np.arange(-90, 95, 10)
    axs[0].hist(target, bins, density=True, color="#c3c2b7", label=f"настоящий спектр в плоскости (±{slab_deg:g}°)")
    axs[0].hist(P.angle_deg, bins, weights=P.weight, density=True, histtype="step", color="#eb6834",
                lw=1.2, ls="--", label="все частицы")
    if best:
        b = P[P.blur_px <= best["max_blur_px"]]
        axs[0].hist(b.angle_deg, bins, weights=b.weight, density=True, histtype="step", color="#2a78d6",
                    lw=1.8, label=f"резкие (размытие ≤ {best['max_blur_px']:.2f} пикс)")
    axs[0].set_xlabel("Угол к нормали, °")
    axs[0].set_ylabel("Плотность")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    r2 = [r for r in rows if r["max_blur_px"] is not None]
    xs = [r["max_blur_px"] for r in r2]
    axs[1].axhline(0, color="#c3c2b7", lw=1)
    axs[1].plot(xs, [100 * r["speed_err"] for r in r2], "o-", color="#2a78d6", label="медиана скорости")
    axs[1].plot(xs, [100 * r["angle_sd_err"] for r in r2], "s-", color="#1baf7a", label="разброс угла")
    axs[1].axhline(100 * rows[0]["speed_err"], color="#2a78d6", ls=":", lw=1)
    axs[1].axhline(100 * rows[0]["angle_sd_err"], color="#1baf7a", ls=":", lw=1)
    axs[1].set_xlabel("Допустимое размытие края, пикс (пунктир — без отбора)")
    axs[1].set_ylabel("Отличие от настоящего, %")
    axs[1].legend(frameon=False, fontsize=8)
    for ax in axs:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "validation_depth.png"))
    plt.close(fig)
    return rep
