"""Сборка треков из попарных связей и расчёт величин для каждой частицы.

Каждая частица даёт одно значение скорости, угла и размера, независимо от того,
сколько кадров она видна. Иначе медленные частицы, дольше висящие в кадре,
попали бы в гистограмму много раз.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .config import Config
from .link import normal_vector

BIG = 1e6


def build_tracks(dets: pd.DataFrame, links: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Присваивает каждой детекции номер трека (столбец track).

    На каждой паре соседних кадров решается задача о назначениях (венгерский
    алгоритм): стоимость связи = (1 − R) + w · несогласие с прежней скоростью трека,
    где R — корреляция в максимуме, w — kinematic_weight.
    """
    w = cfg.tracking.kinematic_weight
    dets = dets.copy()
    dets["track"] = -1
    key = {(i, k): n for n, (i, k) in enumerate(zip(dets["idx"], dets["k"]))}
    track_of = np.full(len(dets), -1, dtype=np.int64)
    last_disp: dict[int, tuple[float, float]] = {}   # track -> смещение за кадр
    next_track = 0
    link_dx = {}
    if len(links):
        links = links.sort_values(["idx_a", "k_a", "idx_b", "k_b"])
        for idx_a, grp in links.groupby("idx_a", sort=True):
            a_keys = sorted(set(grp["k_a"]))
            b_keys = sorted(set(grp["k_b"]))
            ai = {k: n for n, k in enumerate(a_keys)}
            bi = {k: n for n, k in enumerate(b_keys)}
            cost = np.full((len(a_keys), len(b_keys)), BIG)
            payload = {}
            for row in grp.itertuples(index=False):
                c = 1.0 - row.ncc
                na = key[(row.idx_a, row.k_a)]
                tr = track_of[na]
                if tr >= 0 and tr in last_disp:
                    px, py = last_disp[tr]
                    vx, vy = row.dx / row.gap, row.dy / row.gap
                    ref = max(np.hypot(px, py), 10.0)
                    c += w * min(1.0, np.hypot(vx - px, vy - py) / ref)
                cost[ai[row.k_a], bi[row.k_b]] = c
                payload[(row.k_a, row.k_b)] = row
            r, cidx = linear_sum_assignment(cost)
            for ra, cb in zip(r, cidx):
                if cost[ra, cb] >= BIG:
                    continue
                row = payload[(a_keys[ra], b_keys[cb])]
                na = key[(row.idx_a, row.k_a)]
                nb = key[(row.idx_b, row.k_b)]
                tr = track_of[na]
                if tr < 0:
                    tr = next_track
                    next_track += 1
                    track_of[na] = tr
                track_of[nb] = tr
                last_disp[tr] = (row.dx / row.gap, row.dy / row.gap)
                link_dx[nb] = (row.dx, row.dy, row.ncc)
    for n in range(len(dets)):
        if track_of[n] < 0:
            track_of[n] = next_track
            next_track += 1
    dets["track"] = track_of
    dets["dx_in"] = [link_dx.get(n, (np.nan,) * 3)[0] for n in range(len(dets))]
    dets["dy_in"] = [link_dx.get(n, (np.nan,) * 3)[1] for n in range(len(dets))]
    dets["ncc_in"] = [link_dx.get(n, (np.nan,) * 3)[2] for n in range(len(dets))]
    return dets


def _streak_path(row) -> float:
    """Длина пути за экспозицию: длина следа минус его ширина (оба на одном пороге)."""
    return max(float(row["ext_major"] if isinstance(row, pd.Series) else row.ext_major)
               - float(row["ext_minor"] if isinstance(row, pd.Series) else row.ext_minor), 0.0)


def _track_velocity(g: pd.DataFrame, fps: float, min_ext_ratio: float):
    """Скорость трека в пикс/с по надёжным парам соседних кадров.

    Пара надёжна, если:
    * обе детекции целиком в кадре и следы одной длины — берётся сдвиг по
      кросс-корреляции (самый точный);
    * иначе, если у обоих следов цел передний край — берётся сдвиг переднего края
      (так спасается первый кадр, где частица вылетела посреди экспозиции).
    Пары, где частица уходит за край кадра или в маску, отбрасываются.
    Скорость = сумма сдвигов / сумма интервалов времени.
    """
    rows = g.to_dict("records")
    sx = sy = st = 0.0
    per = []
    kinds = []
    for a, b in zip(rows[:-1], rows[1:]):
        dt = (b["frame"] - a["frame"]) / fps
        if dt <= 0 or not np.isfinite(b["dx_in"]):
            continue
        lo, hi = sorted((a["ext_major"], b["ext_major"]))
        if not a["truncated"] and not b["truncated"] and lo / max(hi, 1e-9) >= min_ext_ratio:
            dx, dy, kind = b["dx_in"], b["dy_in"], "ncc"
        elif (not a["trunc_front"] and not b["trunc_front"]
              and np.isfinite(a["front_x"]) and np.isfinite(b["front_x"])):
            dx, dy, kind = b["front_x"] - a["front_x"], b["front_y"] - a["front_y"], "front"
        else:
            continue
        sx += dx
        sy += dy
        st += dt
        per.append((dx / dt, dy / dt))
        kinds.append(kind)
    if st <= 0:
        return None
    vx, vy = sx / st, sy / st
    per = np.array(per)
    rms = float(np.sqrt(np.mean(np.sum((per - [vx, vy]) ** 2, axis=1))) / fps) if len(per) > 1 else np.nan
    return vx, vy, rms, len(per), ",".join(kinds)


def particle_table(dets: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Одна строка на частицу: скорость, угол, размер и служебные величины."""
    fps = cfg.camera.fps
    if not fps:
        raise ValueError("не задана частота кадров camera.fps — без неё скорость не посчитать")
    s = cfg.camera.mm_per_px
    nx, ny = normal_vector(cfg.geometry.normal_deg)
    # касательная: нормаль, повёрнутая на 90° против часовой стрелки на экране.
    # В координатах кадра y направлен вниз, поэтому (a, b) переходит в (b, −a):
    # нормаль вправо (1, 0) даёт касательную вверх (0, −1).
    tx, ty = ny, -nx
    rows = []
    for tr, g in dets.groupby("track", sort=False):
        g = g.sort_values("idx")
        n = len(g)
        clean = ~g["truncated"] & ~g["split"]
        good = g[clean] if clean.any() else g
        width_px = float(np.median(good["fwhm_minor_px"]))
        # резкость: худшее (наибольшее) размытие края по кадрам трека — частица должна
        # оставаться в фокальном слое на всём измеренном участке
        edges = good["edge_px"].dropna() if "edge_px" in good else pd.Series(dtype=float)
        blur_px = float(edges.max()) if len(edges) else float("nan")
        path_px = float(np.median([_streak_path(r) for r in good.itertuples()]))
        base = dict(
            particle=int(tr), n_frames=n, frame_first=int(g["frame"].iloc[0]),
            t_first_s=float((g["frame"].iloc[0]) / fps),
            x_first_px=float(g["x"].iloc[0]), y_first_px=float(g["y"].iloc[0]),
            x_front_first_px=float(g["front_x"].iloc[0]), y_front_first_px=float(g["front_y"].iloc[0]),
            width_px=width_px, width_mm=width_px * s, blur_px=blur_px,
            streak_path_px=path_px,
            aspect=float(np.median(good["aspect"])),
            flux=float(g["flux"].mean()), snr_max=float(g["snr"].max()),
            saturated=float(g["saturated"].max()),
            truncated_all=bool(g["truncated"].all()),
        )
        vel = _track_velocity(g, fps, cfg.analysis.min_extent_ratio) if n >= 2 else None
        if vel is not None:
            vx_px, vy_px, rms, n_used, kinds = vel
            base.update(method="track", vx_px_s=float(vx_px), vy_px_s=float(vy_px),
                        fit_rms_px=rms, ncc_mean=float(g["ncc_in"].iloc[1:].mean()),
                        disp_per_frame_px=float(np.hypot(vx_px, vy_px) / fps),
                        links_used=n_used, link_kinds=kinds)
        else:
            # одна детекция или ни одной надёжной пары: кандидат на оценку по длине следа
            full = g[~g["truncated"] & ~g["split"]]
            r = full.iloc[int(np.argmax(full["snr"].to_numpy()))] if len(full) else g.iloc[0]
            base.update(method="single", vx_px_s=np.nan, vy_px_s=np.nan, fit_rms_px=np.nan,
                        ncc_mean=float(g["ncc_in"].iloc[1:].mean()) if n > 1 else np.nan,
                        disp_per_frame_px=np.nan, links_used=0, link_kinds="",
                        theta=float(r["theta"]), streak_path_px=_streak_path(r),
                        aspect=float(r["aspect"]),
                        truncated_all=bool(r["truncated"] or r["split"]),
                        blur_px=float(r["edge_px"]) if "edge_px" in r and np.isfinite(r["edge_px"]) else blur_px,
                        snr_max=float(r["snr"]))
        rows.append(base)
    P = pd.DataFrame(rows)
    info: dict = {}
    if P.empty:
        return P, info

    # доля экспозиции: длина пути за экспозицию / смещение за кадр (по надёжным трекам)
    a = cfg.analysis
    trk = P[(P.method == "track") & (P.aspect >= cfg.tracking.elongated_aspect)
            & P.link_kinds.fillna("").str.contains("ncc")]
    ratio = (trk.streak_path_px / trk.disp_per_frame_px).replace([np.inf, -np.inf], np.nan).dropna()
    ratio = ratio[(ratio > 0.02) & (ratio < 1.5)]
    duty = None
    if cfg.camera.exposure_s:
        duty = cfg.camera.exposure_s * fps
        info["duty_source"] = "camera.exposure_s"
    elif len(ratio) >= a.min_duty_tracks:
        duty = float(np.median(ratio))
        info["duty_source"] = "оценка по трекам"
    if len(ratio):
        info["duty_from_tracks"] = float(np.median(ratio))
        info["duty_from_tracks_iqr"] = [float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))]
        info["duty_tracks_used"] = int(len(ratio))
    info["duty_used"] = duty

    # частицы с одного кадра: скорость по длине следа
    single = P.method == "single"
    if a.use_single_frame and duty and single.any():
        ok = single & (P.aspect >= a.single_min_aspect) & (P.snr_max >= a.single_min_snr)
        if a.exclude_truncated:
            ok &= ~P.truncated_all
        sp_px_s = P.loc[ok, "streak_path_px"] / (duty / fps)
        th = P.loc[ok, "theta"]
        ux, uy = np.cos(th), np.sin(th)
        # ось следа уже направлена от монетки (см. detect.measure_regions)
        P.loc[ok, "vx_px_s"] = sp_px_s * ux
        P.loc[ok, "vy_px_s"] = sp_px_s * uy
        P.loc[ok, "method"] = "streak"
    P = P[P.method.isin(["track", "streak"])].copy()

    # в мм/с → м/с (1 мм/мс = 1 м/с)
    P["vx_m_s"] = P["vx_px_s"] * s / 1000.0
    P["vy_m_s"] = P["vy_px_s"] * s / 1000.0
    P["speed_m_s"] = np.hypot(P["vx_m_s"], P["vy_m_s"])
    P["v_normal_m_s"] = P["vx_m_s"] * nx + P["vy_m_s"] * ny
    P["v_tangent_m_s"] = P["vx_m_s"] * tx + P["vy_m_s"] * ty
    P["angle_deg"] = np.degrees(np.arctan2(P["v_tangent_m_s"], P["v_normal_m_s"]))
    if "theta" in P:
        P = P.drop(columns=["theta"])
    info["n_track"] = int((P.method == "track").sum())
    info["n_streak"] = int((P.method == "streak").sum())
    info["n_single_dropped"] = int(single.sum()) - info["n_streak"]
    return P.reset_index(drop=True), info
