"""Сборка треков из попарных связей и расчёт величин для каждой частицы.

Каждая частица даёт одно значение скорости, угла и размера, независимо от того,
сколько кадров она видна. Иначе медленные частицы, дольше висящие в кадре,
попали бы в гистограмму много раз.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .config import Config
from .link import normal_vector

BIG = 1e6


def _assign(cost: np.ndarray, miss: float) -> list[tuple[int, int]]:
    """Оптимальное назначение пар с вариантом «нет пары».

    cost[i, j] — цена связи i → j (BIG — связи нет). Каждая сторона может остаться
    без пары за цену miss, поэтому пара берётся, только если она дешевле 2·miss,
    и алгоритм не обязан связывать как можно больше пар ценой плохих связей.
    """
    m, n = cost.shape
    if m == 0 or n == 0:
        return []
    C = np.full((m + n, n + m), BIG)
    C[:m, :n] = cost
    C[np.arange(m), n + np.arange(m)] = miss
    C[m + np.arange(n), np.arange(n)] = miss
    C[m:, n:] = 0.0
    r, c = linear_sum_assignment(C)
    return [(int(i), int(j)) for i, j in zip(r, c) if i < m and j < n and cost[i, j] < BIG]


def build_tracks(dets: pd.DataFrame, links: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Присваивает каждой детекции номер трека (столбец track).

    Кандидаты в связи (link_pair) — все пары соседних кадров, которые прошли грубые
    проверки. Какая из них — продолжение трека, решается по траектории:

    * у трека уже есть скорость → предсказывается смещение (с поправкой на
      ускорение, траектории бывают изогнутыми); кандидат должен лечь в допуск
      max(pos_tol_px, pos_tol_rel·|смещение|) вокруг предсказания и лететь дальше со
      скоростью трека (иначе надбавка lookahead_cost);
    * трек только начинается → пара проверяется третьим и четвёртым кадрами: у
      кандидата должно найтись продолжение с тем же смещением. Пара без третьего кадра
      допустима, только если она единственная у обеих частиц и пятна похожи
      (R ≥ pair_only_min_ncc).

    Цена связи = (отклонение / допуск)² + appearance_weight·(1 − R)/(1 − ncc_min);
    на каждой паре кадров решается задача о назначениях с вариантом «нет пары»
    (miss_cost). Корреляция одна не различает круглые пятна — все точки похожи друг на
    друга, — поэтому главное слово за траекторией.

    Потом куски одной траектории, разорванные пропуском до max_gap_frames кадров,
    сшиваются, а двойники — куски одного пятна, разрезанного на два, — склеиваются.
    """
    t = cfg.tracking
    dets = dets.copy().reset_index(drop=True)
    n_det = len(dets)
    track_of = np.full(n_det, -1, dtype=np.int64)
    in_dx = np.full(n_det, np.nan)
    in_dy = np.full(n_det, np.nan)
    in_ncc = np.full(n_det, np.nan)
    next_track = 0
    if len(links) and n_det:
        key = {(i, k): n for n, (i, k) in enumerate(zip(dets["idx"].to_numpy(), dets["k"].to_numpy()))}
        L = links.sort_values(["idx_a", "k_a", "idx_b", "k_b"]).reset_index(drop=True)
        na = np.array([key[(i, k)] for i, k in zip(L["idx_a"], L["k_a"])], dtype=np.int64)
        nb = np.array([key[(i, k)] for i, k in zip(L["idx_b"], L["k_b"])], dtype=np.int64)
        gap = L["gap"].to_numpy(float)
        ncc = L["ncc"].to_numpy(float)
        # сдвиг для кинематики: по корреляции/центроидам, если оба следа целые и одной длины;
        # иначе по переднему краю (частица выходит из-за маски посреди экспозиции — первый след
        # короче, и его центр сдвинут). Если нет и его — сдвиг ненадёжен: скорость трека по нему
        # не обновляется, следующая связь проверяется как у нового трека.
        link_dx, link_dy = L["dx"].to_numpy(float), L["dy"].to_numpy(float)
        dx, dy, reliable = _kinematic_shift(dets, na, nb, link_dx, link_dy, cfg.analysis.min_extent_ratio,
                                            t.elongated_aspect)
        nxt: dict[int, list[int]] = {}
        for j in range(len(L)):
            nxt.setdefault(int(na[j]), []).append(j)
        vel: dict[int, tuple[float, float]] = {}      # трек → смещение за единицу номера кадра
        acc: dict[int, tuple[float, float]] = {}      # трек → изменение этого смещения за кадр
        idx_a = L["idx_a"].to_numpy()
        bounds = np.flatnonzero(np.diff(idx_a)) + 1
        for rows in np.split(np.arange(len(L)), bounds):
            a_rows = sorted(set(na[rows].tolist()))
            b_rows = sorted(set(nb[rows].tolist()))
            ai = {v: p for p, v in enumerate(a_rows)}
            bi = {v: q for q, v in enumerate(b_rows)}
            cnt_a = pd.Series(na[rows]).value_counts().to_dict()
            cnt_b = pd.Series(nb[rows]).value_counts().to_dict()
            cost = np.full((len(a_rows), len(b_rows)), BIG)
            choice: dict[tuple[int, int], int] = {}
            for j in rows:
                A, B, g = int(na[j]), int(nb[j]), gap[j]
                app = 0.5 if not np.isfinite(ncc[j]) else float(np.clip((1 - ncc[j]) / max(1 - t.ncc_min, 1e-6), 0, 1))
                tr = track_of[A]
                if tr >= 0 and tr in vel:
                    (vx, vy), (ax, ay) = vel[tr], acc.get(tr, (0.0, 0.0))
                    px, py = (vx + ax) * g, (vy + ay) * g
                    e = math.hypot(dx[j] - px, dy[j] - py)
                    r = max(t.pos_tol_px, t.pos_tol_rel * math.hypot(px, py))
                    if e > r:
                        continue
                    K = (e / r) ** 2
                    if t.lookahead_cost > 0:
                        # кандидат должен лететь дальше со скоростью трека: соседняя точка, случайно
                        # оказавшаяся у предсказания (пока своя частица слилась с кем-то), уходит в сторону
                        vxn, vyn = dx[j] / g + ax, dy[j] / g + ay
                        cont = False
                        for j2 in nxt.get(B, ()):
                            px2, py2 = vxn * gap[j2], vyn * gap[j2]
                            if math.hypot(dx[j2] - px2, dy[j2] - py2) <= max(
                                    t.pos_tol_px, t.pos_tol_rel * math.hypot(px2, py2)):
                                cont = True
                                break
                        if not cont:
                            K += t.lookahead_cost
                else:
                    K = None
                    for j2 in nxt.get(B, ()):
                        sc = gap[j2] / g
                        px, py = dx[j] * sc, dy[j] * sc
                        e3 = math.hypot(dx[j2] - px, dy[j2] - py)
                        r3 = max(t.pos_tol_px, t.pos_tol_rel * math.hypot(px, py))
                        if e3 > r3:
                            continue
                        # и четвёртый кадр: у пятна, где частицы гуще всего, тройка совпадает случайно
                        v2x, v2y = dx[j2] / gap[j2], dy[j2] / gap[j2]
                        a2x, a2y = v2x - dx[j] / g, v2y - dy[j] / g
                        k4 = t.pair_only_cost
                        for j3 in nxt.get(int(nb[j2]), ()):
                            qx, qy = (v2x + a2x) * gap[j3], (v2y + a2y) * gap[j3]
                            e4 = math.hypot(dx[j3] - qx, dy[j3] - qy)
                            r4 = max(t.pos_tol_px, t.pos_tol_rel * math.hypot(qx, qy))
                            if e4 <= r4:
                                k4 = min(k4, (e4 / r4) ** 2)
                        k3 = (e3 / r3) ** 2 + k4
                        K = k3 if K is None else min(K, k3)
                    if K is None:
                        if (cnt_a[A] == 1 and cnt_b[B] == 1 and np.isfinite(ncc[j])
                                and ncc[j] >= t.pair_only_min_ncc):
                            K = t.pair_only_cost
                        else:
                            continue
                c = K + t.appearance_weight * app
                p, q = ai[A], bi[B]
                if c < cost[p, q]:
                    cost[p, q] = c
                    choice[(p, q)] = j
            for p, q in _assign(cost, t.miss_cost):
                j = choice[(p, q)]
                A, B, g = int(na[j]), int(nb[j]), gap[j]
                tr = track_of[A]
                if tr < 0:
                    tr = next_track
                    next_track += 1
                    track_of[A] = tr
                track_of[B] = tr
                in_dx[B], in_dy[B], in_ncc[B] = link_dx[j], link_dy[j], ncc[j]
                if not reliable[j]:
                    vel.pop(tr, None)
                    acc.pop(tr, None)
                    continue
                v_new = (dx[j] / g, dy[j] / g)
                if tr in vel:
                    a_new = ((v_new[0] - vel[tr][0]) / g, (v_new[1] - vel[tr][1]) / g)
                    a_old = acc.get(tr, a_new)
                    a_sm = (0.5 * (a_old[0] + a_new[0]), 0.5 * (a_old[1] + a_new[1]))
                    # правдоподобное ускорение (траектория гнётся плавно); скачок — шум измерения
                    acc[tr] = a_sm if math.hypot(*a_sm) <= 0.1 * math.hypot(*v_new) + 1.0 else (0.0, 0.0)
                vel[tr] = v_new
    for n in range(n_det):
        if track_of[n] < 0:
            track_of[n] = next_track
            next_track += 1
    if n_det:
        _stitch(dets["frame"].to_numpy(), dets["x"].to_numpy(float), dets["y"].to_numpy(float),
                track_of, in_dx, in_dy, in_ncc, t)
    dets["track"] = track_of
    dets["dx_in"] = in_dx
    dets["dy_in"] = in_dy
    dets["ncc_in"] = in_ncc
    if t.merge_twins and n_det and "parent" in dets:
        dets = merge_twins(dets)
    return dets


def _kinematic_shift(dets, na, nb, ldx, ldy, min_ext_ratio, elongated_aspect):
    """Сдвиг между кадрами для предсказания траектории и признак, что ему можно верить."""
    tr = dets["truncated"].to_numpy(bool)
    tf = dets["trunc_front"].to_numpy(bool)
    ext = dets["ext_major"].to_numpy(float)
    fx = dets["front_x"].to_numpy(float)
    fy = dets["front_y"].to_numpy(float)
    asp = dets["aspect"].to_numpy(float)
    # у круглого пятна (точка при короткой выдержке) нет ни длины, ни переднего края — верен сдвиг центра
    round_ = (asp[na] < elongated_aspect) & (asp[nb] < elongated_aspect)
    same_len = np.minimum(ext[na], ext[nb]) >= min_ext_ratio * np.maximum(ext[na], ext[nb])
    whole = ~tr[na] & ~tr[nb] & (same_len | round_)
    front = ~whole & ~round_ & ~tf[na] & ~tf[nb] & np.isfinite(fx[na]) & np.isfinite(fx[nb])
    dx = np.where(front, fx[nb] - fx[na], ldx)
    dy = np.where(front, fy[nb] - fy[na], ldy)
    return dx, dy, whole | front


def _track_ends(fr, x, y, track_of):
    """Начало и конец каждого трека: (кадр, x, y, смещение за кадр или None)."""
    order = np.lexsort((fr, track_of))
    tr_sorted = track_of[order]
    cuts = np.flatnonzero(np.diff(tr_sorted)) + 1
    starts, ends = {}, {}
    for rows in np.split(order, cuts):
        tid = int(track_of[rows[0]])
        f0, f1 = rows[0], rows[-1]
        v0 = v1 = None
        if len(rows) >= 2:
            s0, s1 = rows[1], rows[-2]
            v0 = ((x[s0] - x[f0]) / (fr[s0] - fr[f0]), (y[s0] - y[f0]) / (fr[s0] - fr[f0]))
            v1 = ((x[f1] - x[s1]) / (fr[f1] - fr[s1]), (y[f1] - y[s1]) / (fr[f1] - fr[s1]))
        starts[tid] = (int(fr[f0]), float(x[f0]), float(y[f0]), v0, int(f0))
        ends[tid] = (int(fr[f1]), float(x[f1]), float(y[f1]), v1, int(f1))
    return starts, ends


def _stitch(fr, x, y, track_of, in_dx, in_dy, in_ncc, t, passes: int = 3):
    """Сшивает куски одной траектории, разорванные пропуском до max_gap_frames кадров.

    Трек A кончился на кадре n, трек B начался на кадре n + Δn (Δn ≤ max_gap_frames + 1):
    если B начинается там, куда A долетел бы со своей скоростью (и наоборот — A
    кончается там, откуда B прилетел), и скорости совпадают, B — продолжение A.
    Частица пропадает, когда сливается с соседним пятном или ненадолго тускнеет;
    без сшивки она становилась бы двумя-тремя «частицами».
    """
    if t.max_gap_frames < 0:
        return
    for _ in range(passes):
        starts, ends = _track_ends(fr, x, y, track_of)
        by_start: dict[int, list[int]] = {}
        for tid, s in starts.items():
            by_start.setdefault(s[0], []).append(tid)
        cand = {}
        for ta, (n1, x1, y1, v1, _) in ends.items():
            for dn in range(1, t.max_gap_frames + 2):
                for tb in by_start.get(n1 + dn, ()):
                    if tb == ta:
                        continue
                    n0, x0, y0, v0, _ = starts[tb]
                    errs, speeds = [], []
                    if v1 is not None:
                        errs.append(math.hypot(x0 - (x1 + v1[0] * dn), y0 - (y1 + v1[1] * dn)))
                        speeds.append(math.hypot(*v1))
                    if v0 is not None:
                        errs.append(math.hypot(x1 - (x0 - v0[0] * dn), y1 - (y0 - v0[1] * dn)))
                        speeds.append(math.hypot(*v0))
                    if not errs:
                        continue
                    sp = max(speeds)
                    if v0 is not None and v1 is not None and \
                            math.hypot(v0[0] - v1[0], v0[1] - v1[1]) > t.pos_tol_rel * sp + 1.5:
                        continue
                    r = t.pos_tol_px + 0.15 * sp * dn
                    e = max(errs)
                    if e <= r:
                        c = (e / r) ** 2 + 0.1 * (dn - 1)
                        if c < cand.get((ta, tb), (BIG,))[0]:
                            cand[(ta, tb)] = (c, dn)
        if not cand:
            return
        A = sorted({a for a, _ in cand})
        B = sorted({b for _, b in cand})
        ai = {v: i for i, v in enumerate(A)}
        bi = {v: j for j, v in enumerate(B)}
        cost = np.full((len(A), len(B)), BIG)
        for (a, b), (c, _) in cand.items():
            cost[ai[a], bi[b]] = c
        pairs = _assign(cost, t.miss_cost)
        if not pairs:
            return
        # цепочки A→B→C склеиваются за один проход: каждый B переходит в корень своей цепочки
        to = {B[j]: A[i] for i, j in pairs}

        def root(u):
            while u in to:
                u = to[u]
            return u
        for b, a in to.items():
            n0, x0, y0, _, row0 = starts[b]
            n1, x1, y1, _, _ = ends[a]
            in_dx[row0], in_dy[row0], in_ncc[row0] = x0 - x1, y0 - y1, np.nan
        new_ids = {b: root(b) for b in to}
        for b, r in new_ids.items():
            track_of[track_of == b] = r


def _velocity_of(g: pd.DataFrame):
    if len(g) < 2:
        return None
    f = g["frame"].to_numpy()
    if f[-1] == f[0]:
        return None
    return ((g["x"].iloc[-1] - g["x"].iloc[0]) / (f[-1] - f[0]), (g["y"].iloc[-1] - g["y"].iloc[0]) / (f[-1] - f[0]))


def merge_twins(dets: pd.DataFrame, min_shared: int = 2, share: float = 0.6) -> pd.DataFrame:
    """Склеивает двойников: два трека из кусков одного пятна, разрезанного на два.

    Пятно частицы не в фокусе (диск с неровным ободком) или неровный след может
    распасться на два ядра; каждое ядро даёт свой трек, и одна частица считается
    дважды. Двойники узнаются по тому, что на большинстве общих кадров (и хотя бы на
    min_shared) их куски — части одной исходной области (общий parent), а скорости
    совпадают. На каждом кадре куски объединяются в одну детекцию.
    """
    S = dets[dets["split"].astype(bool)]
    if S.empty:
        return dets
    shared: dict[tuple[int, int], int] = {}
    for _, g in S.groupby(["idx", "parent"]):
        trs = sorted(set(g["track"].tolist()))
        for i in range(len(trs)):
            for j in range(i + 1, len(trs)):
                shared[(trs[i], trs[j])] = shared.get((trs[i], trs[j]), 0) + 1
    if not shared:
        return dets
    groups = {tr: g.sort_values("idx") for tr, g in
              dets[dets["track"].isin({t for p in shared for t in p})].groupby("track")}
    parent = {}

    def find(u):
        while parent.setdefault(u, u) != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    for (a, b), n_sh in shared.items():
        common = len(set(groups[a]["idx"]) & set(groups[b]["idx"]))
        if n_sh < min_shared or n_sh < share * common:
            continue
        va, vb = _velocity_of(groups[a]), _velocity_of(groups[b])
        if va is None or vb is None:
            continue
        sp = max(np.hypot(*va), np.hypot(*vb))
        if np.hypot(va[0] - vb[0], va[1] - vb[1]) > 0.2 * sp + 1.0:
            continue
        parent[find(a)] = find(b)
    if not parent:
        return dets
    dets = dets.copy()
    dets["track"] = [find(tr) if tr in parent else tr for tr in dets["track"]]
    dup = dets.duplicated(["track", "idx"], keep=False)
    if not dup.any():
        return dets
    merged = [_merge_rows(g) for _, g in dets[dup].groupby(["track", "idx"])]
    out = pd.concat([dets[~dup], pd.DataFrame(merged)], ignore_index=True)
    return out.sort_values(["idx", "k"]).reset_index(drop=True)


def _merge_rows(g: pd.DataFrame) -> dict:
    """Куски одного пятна на одном кадре → одна детекция."""
    w = g["flux"].to_numpy(float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(g), 1.0 / len(g))
    row = g.loc[g["flux"].idxmax()].to_dict()

    def wmean(col):
        v = g[col].to_numpy(float)
        ok = np.isfinite(v)
        return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() and w[ok].sum() > 0 else float("nan")
    xs, ys = g["x"].to_numpy(float), g["y"].to_numpy(float)
    sep = float(np.max(np.hypot(xs[:, None] - xs[None, :], ys[:, None] - ys[None, :])))
    row.update(
        x=wmean("x"), y=wmean("y"), flux=float(g["flux"].sum()), area=int(g["area"].sum()),
        peak=float(g["peak"].max()), snr=float(g["snr"].max()), saturated=float(g["saturated"].max()),
        truncated=bool(g["truncated"].any()), trunc_front=bool(g["trunc_front"].any()),
        trunc_rear=bool(g["trunc_rear"].any()), split=True,
        # видимый размер — всё пятно: расстояние между кусками плюс их ширина
        fwhm_minor_px=sep + float(np.nanmean(g["fwhm_minor_px"])) if g["fwhm_minor_px"].notna().any() else sep,
        edge_px=float(g["edge_px"].max()) if g["edge_px"].notna().any() else float("nan"),
        front_x=wmean("front_x"), front_y=wmean("front_y"),
        dx_in=wmean("dx_in"), dy_in=wmean("dy_in"),
        ncc_in=float(g["ncc_in"].mean()) if g["ncc_in"].notna().any() else float("nan"),
        y0=int(g["y0"].min()), x0=int(g["x0"].min()), y1=int(g["y1"].max()), x1=int(g["x1"].max()),
    )
    return row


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
            # сдвиг по корреляции; если её не было (у края кадра, сшитый пропуск) — по центроидам
            dx, dy = b["dx_in"], b["dy_in"]
            kind = "ncc" if np.isfinite(b.get("ncc_in", np.nan)) else "centroid"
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
        # начальное направление полёта — по первым (до трёх) кадрам: для отбора «из источника»
        # траектория продлевается назад отсюда; у изогнутых траекторий средняя скорость не годится
        k = min(3, n) - 1
        df0 = float(g["frame"].iloc[k] - g["frame"].iloc[0]) if k > 0 else 0.0
        vx0 = (g["x"].iloc[k] - g["x"].iloc[0]) / df0 * fps if df0 > 0 else np.nan
        vy0 = (g["y"].iloc[k] - g["y"].iloc[0]) / df0 * fps if df0 > 0 else np.nan
        base = dict(
            particle=int(tr), n_frames=n, frame_first=int(g["frame"].iloc[0]),
            vx0_px_s=float(vx0), vy0_px_s=float(vy0),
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
        P.loc[ok, "vx0_px_s"] = sp_px_s * ux          # видна на одном кадре: направление — ось следа
        P.loc[ok, "vy0_px_s"] = sp_px_s * uy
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
