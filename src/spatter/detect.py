"""Фон и поиск частиц на кадре.

1. Фон — медиана яркости каждого пикселя по соседним кадрам (частица быстро
   пролетает, поэтому в большинстве соседних кадров пиксель показывает фон).
2. Остаток = кадр − фон: остаются только летящие частицы.
3. Остаток сглаживается гауссовым фильтром (подавляет шум), порог берётся в
   единицах шума: «зёрна» ярче k_high·σ, граница частицы — до k_low·σ
   (порог с гистерезисом: слабый хвост следа сохраняется, если он соединён с ярким
   ядром).
4. Каждая связная область — одна частица (или её след за время экспозиции).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, segmentation

from .config import Config
from .io import FrameRef, read_frame

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))  # 2.3548


@dataclass
class FrameData:
    idx: int                 # порядковый номер кадра в списке
    number: int              # номер кадра из имени файла
    residual: np.ndarray     # кадр − фон (может быть отрицательным)
    smooth: np.ndarray       # сглаженный остаток
    valid: np.ndarray        # bool: где искать частицы
    noise: float             # σ шума сглаженного остатка, отсчёты
    detections: list[dict]


class FrameSource:
    """Читает кадры, считает фон и маску, ищет частицы."""

    def __init__(self, refs: list[FrameRef], cfg: Config):
        self.refs = refs
        self.cfg = cfg
        self._cache: dict[int, np.ndarray] = {}
        self._bg_key: int | None = None
        self._bg: np.ndarray | None = None
        self._valid: np.ndarray | None = None

    # --- кадры -----------------------------------------------------------
    def frame(self, i: int) -> np.ndarray:
        a = self._cache.get(i)
        if a is None:
            a = read_frame(self.refs[i])
            self._cache[i] = a
            if len(self._cache) > 96:
                for k in sorted(self._cache, key=lambda k: abs(k - i), reverse=True)[:32]:
                    del self._cache[k]
        return a

    def _bg_indices(self, center: int) -> list[int]:
        b = self.cfg.background
        n = len(self.refs)
        idx = [center + k * b.stride for k in range(-b.half_window, b.half_window + 1)]
        # у краёв записи окно сдвигается внутрь, чтобы кадров фона было столько же
        lo, hi = min(idx), max(idx)
        if lo < 0:
            idx = [i - lo for i in idx]
        if hi >= n:
            idx = [i - (hi - n + 1) for i in idx]
        return sorted({min(max(i, 0), n - 1) for i in idx})

    def background(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        b = self.cfg.background
        key = (i // max(b.update_every, 1)) * max(b.update_every, 1) + max(b.update_every, 1) // 2
        key = min(key, len(self.refs) - 1)
        if key != self._bg_key:
            stack = np.stack([self.frame(j) for j in self._bg_indices(key)])
            self._bg = np.median(stack, axis=0).astype(np.float32)
            self._valid = self._make_valid(self._bg)
            self._bg_key = key
        return self._bg, self._valid

    def _make_valid(self, bg: np.ndarray) -> np.ndarray:
        g = self.cfg.geometry
        h, w = bg.shape
        valid = np.ones((h, w), bool)
        bright = bg > g.mask_bright
        if bright.any() and g.mask_dilate_px > 0:
            bright = ndi.binary_dilation(bright, iterations=int(g.mask_dilate_px))
        valid &= ~bright
        if g.roi:
            x0, y0, x1, y1 = g.roi
            roi = np.zeros_like(valid)
            roi[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = True
            valid &= roi
        bp = int(g.border_px)
        if bp > 0:
            valid[:bp, :] = valid[-bp:, :] = False
            valid[:, :bp] = valid[:, -bp:] = False
        return valid

    # --- поиск частиц -----------------------------------------------------
    def process(self, i: int) -> FrameData:
        cfg = self.cfg
        d = cfg.detection
        raw = self.frame(i)
        bg, valid = self.background(i)
        residual = raw - bg
        smooth = ndi.gaussian_filter(residual, d.smooth_sigma_px) if d.smooth_sigma_px > 0 else residual
        noise = robust_noise(smooth[valid], d.noise_floor, d.smooth_sigma_px)
        hi, lo = d.k_high * noise, d.k_low * noise
        cand = smooth > lo
        cand &= valid
        if not cand.any():
            return FrameData(i, self.refs[i].number, residual, smooth, valid, noise, [])
        mask = filters.apply_hysteresis_threshold(np.where(valid, smooth, 0.0), lo, hi)
        labels = measure.label(mask, connectivity=2)
        sizes = np.bincount(labels.ravel())
        small = sizes < d.min_area_px
        small[0] = False
        if small.any():
            labels[small[labels]] = 0
            labels = measure.label(labels > 0, connectivity=2)
        labels, split_ids, parent = split_merged(labels, smooth, hi, cfg)
        dets = measure_regions(labels, residual, smooth, raw, valid, noise, cfg, split_ids, parent)
        for k, det in enumerate(dets):
            det["idx"] = i
            det["frame"] = self.refs[i].number
            det["k"] = k
        return FrameData(i, self.refs[i].number, residual, smooth, valid, noise, dets)


def robust_noise(values: np.ndarray, floor_raw: float, sigma_px: float) -> float:
    """σ шума по медианному абсолютному отклонению (MAD), без учёта ярких объектов.

    MAD = медиана |v − медиана(v)|; для нормального шума σ = 1.4826·MAD.
    Тёмные кадры 8-битной камеры обрезаны в нуле и почти целиком состоят из нулей,
    поэтому снизу оценка ограничена порогом, пересчитанным на сглаживание:
    гауссово сглаживание с σ_g уменьшает белый шум в 2·√π·σ_g раз.
    """
    if values.size == 0:
        return float(floor_raw)
    v = values[values < np.percentile(values, 95)] if values.size > 100 else values
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    sigma = 1.4826 * mad
    floor = floor_raw / (2.0 * np.sqrt(np.pi) * sigma_px) if sigma_px > 0 else floor_raw
    return float(max(sigma, floor))


def measure_regions(labels, residual, smooth, raw, valid, noise, cfg: Config,
                    split_ids: set | None = None, parent: dict | None = None) -> list[dict]:
    d = cfg.detection
    sat_level = cfg.camera.saturation
    invalid_near = ndi.binary_dilation(~valid, iterations=2)
    a = np.radians(cfg.geometry.normal_deg)
    nx, ny = np.cos(a), -np.sin(a)
    out = []
    for r in measure.regionprops(labels):
        sl = r.slice
        m = r.image
        # форма следа (центр, оси, длина) — по пикселям ярче доли rel_shape от пика:
        # тогда длина следа не зависит от яркости частицы
        pk = smooth[sl][m].max()
        mt = m & (smooth[sl] >= max(d.rel_shape * pk, 0.0))
        if mt.sum() >= 3:
            m = mt
        ys, xs = np.nonzero(m)
        ys = ys + sl[0].start
        xs = xs + sl[1].start
        w = np.clip(residual[ys, xs], 0, None).astype(np.float64)
        flux = w.sum()
        peak = float(smooth[ys, xs].max())
        if flux <= 0 or peak < d.min_peak:
            continue
        cx = float((w * xs).sum() / flux)
        cy = float((w * ys).sum() / flux)
        dx = xs - cx
        dy = ys - cy
        cxx = (w * dx * dx).sum() / flux
        cyy = (w * dy * dy).sum() / flux
        cxy = (w * dx * dy).sum() / flux
        ev, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        lam_min, lam_max = max(ev[0], 0.0), max(ev[1], 0.0)
        ux, uy = evec[0, 1], evec[1, 1]          # вдоль следа
        if ux * nx + uy * ny < 0:                 # ориентируем ось от монетки
            ux, uy = -ux, -uy
        theta = float(np.arctan2(uy, ux))         # угол оси в координатах кадра (y вниз)
        pm = (xs - cx) * ux + (ys - cy) * uy
        pn = -(xs - cx) * uy + (ys - cy) * ux
        ext_major = float(pm.max() - pm.min() + 1.0)
        ext_minor = float(pn.max() - pn.min() + 1.0)
        near = invalid_near[ys, xs]
        truncated = bool(near.any())
        trunc_front = bool(near[pm >= pm.max() - 3.0].any())
        trunc_rear = bool(near[pm <= pm.min() + 3.0].any())
        fwhm, edge_w = cross_profile(residual, cx, cy, ux, uy, ext_major, ext_minor, valid)
        if not np.isfinite(fwhm):
            fwhm = FWHM_PER_SIGMA * np.sqrt(lam_min)
        fa = front_edge(smooth, cx, cy, ux, uy, ext_major, fwhm, valid, float(pm.min()), float(pm.max()))
        out.append(dict(
            x=cx, y=cy, flux=float(flux), peak=peak, snr=peak / noise, area=int(m.sum()),
            sig_major=float(np.sqrt(lam_max)), sig_minor=float(np.sqrt(lam_min)),
            fwhm_minor_px=float(fwhm), edge_px=float(edge_w),
            theta=theta, ext_major=ext_major, ext_minor=ext_minor,
            aspect=ext_major / max(ext_minor, 1.0),
            saturated=float((raw[ys, xs] >= sat_level).mean()),
            truncated=truncated, trunc_front=trunc_front, trunc_rear=trunc_rear,
            split=bool(split_ids and r.label in split_ids),
            parent=int(parent.get(r.label, r.label)) if parent else int(r.label),
            front_x=cx + ux * fa, front_y=cy + uy * fa,
            y0=int(sl[0].start), x0=int(sl[1].start), y1=int(sl[0].stop), x1=int(sl[1].stop),
        ))
    return out


def cross_profile(res: np.ndarray, cx: float, cy: float, ux: float, uy: float,
                  ext_major: float, ext_minor: float, valid: np.ndarray | None = None,
                  bin_px: float = 0.5) -> tuple[float, float]:
    """Ширина следа на полувысоте (FWHM) и размытие края — по поперечному профилю яркости.

    Берётся средняя часть следа (без головы и хвоста), пиксели раскладываются по
    расстоянию от оси следа, в каждом бине усредняется яркость остатка. Фон —
    медиана профиля на краях, полувысота — середина между фоном и максимумом.
    Так ширина не зависит ни от порога, ни от слабого шумового «пьедестала».

    Размытие края — расстояние, на котором профиль спадает от 80 % до 20 % высоты,
    среднее по двум краям. Движение частицы поперёк следа ничего не размывает,
    поэтому размытие края задаёт оптика: у частицы в фокальной плоскости оно около
    пикселя, вне её растёт с расстоянием до плоскости. В отличие от ширины, оно
    почти не зависит от размера капли: у крупной резкой капли край тоже резкий.
    """
    nan2 = (float("nan"), float("nan"))
    h, w = res.shape
    half_len = 0.5 * ext_major
    reach = max(6.0, 1.5 * ext_minor)
    r = int(np.ceil(half_len + reach)) + 1
    y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, h)
    x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, w)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pm = (xx - cx) * ux + (yy - cy) * uy
    pn = -(xx - cx) * uy + (yy - cy) * ux
    core = np.abs(pm) <= max(0.6 * half_len, 2.0)
    sel = core & (np.abs(pn) <= reach)
    if valid is not None:
        sel &= valid[y0:y1, x0:x1]
    if sel.sum() < 20:
        return nan2
    b = np.round(pn[sel] / bin_px).astype(int)
    off = -b.min()
    cnt = np.bincount(b + off)
    tot = np.bincount(b + off, weights=res[y0:y1, x0:x1][sel])
    good = cnt > 0
    pos = (np.arange(len(cnt)) - off) * bin_px
    prof = np.where(good, tot / np.maximum(cnt, 1), np.nan)
    edge = good & (np.abs(pos) >= reach - 2.0)
    base = float(np.nanmedian(prof[edge])) if edge.any() else 0.0
    centre = good & (np.abs(pos) <= max(ext_minor / 2.0, 1.0) + 1.0)
    if not centre.any():
        return nan2
    ic = int(np.nanargmax(np.where(centre, prof, -np.inf)))
    peak = prof[ic]
    if not np.isfinite(peak) or peak - base <= 0:
        return nan2

    def cross(step, frac):
        """Где профиль, идя от максимума в сторону step, впервые опускается ниже уровня frac."""
        lvl = base + frac * (peak - base)
        i = j = ic
        while 0 <= j + step < len(prof):
            j += step
            if not np.isfinite(prof[j]):
                continue
            if prof[j] < lvl:
                f = (prof[i] - lvl) / (prof[i] - prof[j]) if prof[i] != prof[j] else 0.5
                return pos[i] + f * (pos[j] - pos[i])
            i = j
        return float("nan")

    left, right = cross(-1, 0.5), cross(+1, 0.5)
    fwhm = float(right - left) if np.isfinite(left) and np.isfinite(right) else float("nan")
    flanks = [abs(cross(st, 0.2) - cross(st, 0.8)) for st in (-1, +1)]
    flanks = [e for e in flanks if np.isfinite(e)]
    edge_w = float(np.mean(flanks)) if flanks else float("nan")
    return fwhm, edge_w


def front_edge(img: np.ndarray, cx: float, cy: float, ux: float, uy: float,
               ext_major: float, fwhm: float, valid: np.ndarray | None = None,
               pm_min: float | None = None, pm_max: float | None = None,
               bin_px: float = 0.5) -> float:
    """Положение переднего края следа вдоль оси (от центроида), пикс.

    Передний край — точка, где продольный профиль яркости падает до половины
    максимума по пути от максимума вперёд. Это положение частицы в конце
    экспозиции (плюс постоянная поправка на размытие), поэтому смещение переднего
    края между кадрами верно даже тогда, когда частица вылетела посреди
    экспозиции и её первый след короче.
    """
    h, w = img.shape
    reach = 0.5 * ext_major + max(6.0, 1.5 * fwhm)
    band = max(1.0, 0.35 * fwhm)
    r = int(np.ceil(reach)) + 1
    y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, h)
    x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, w)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pm = (xx - cx) * ux + (yy - cy) * uy
    pn = -(xx - cx) * uy + (yy - cy) * ux
    lo = (pm_min - 2.0) if pm_min is not None else -reach
    hi = (pm_max + max(6.0, 1.5 * fwhm)) if pm_max is not None else reach
    sel = (np.abs(pn) <= band) & (pm >= lo) & (pm <= hi)
    if valid is not None:
        sel &= valid[y0:y1, x0:x1]
    if sel.sum() < 10:
        return float("nan")
    b = np.round(pm[sel] / bin_px).astype(int)
    off = -b.min()
    cnt = np.bincount(b + off)
    tot = np.bincount(b + off, weights=img[y0:y1, x0:x1][sel])
    pos = (np.arange(len(cnt)) - off) * bin_px
    good = cnt > 0
    prof = np.where(good, tot / np.maximum(cnt, 1), np.nan)
    ip = int(np.nanargmax(prof))
    hm = 0.5 * prof[ip]
    i = ip
    for j in range(ip + 1, len(prof)):
        if not np.isfinite(prof[j]):
            continue
        if prof[j] < hm:
            f = (prof[i] - hm) / (prof[i] - prof[j]) if prof[i] != prof[j] else 0.5
            return float(pos[i] + f * (pos[j] - pos[i]))
        i = j
    return float("nan")


def is_ring(m: np.ndarray, sm: np.ndarray, pk: float, sectors: int = 12) -> bool:
    """Похожа ли область на кольцо — изображение частицы не в фокусе.

    Кольцо: центр (средневзвешенная точка) тёмный, а яркий ободок окружает его со
    всех сторон — яркие пиксели вдали от центра есть почти во всех секторах.
    У двух слипшихся частиц центр тоже тёмный (перемычка), но яркое только по оси,
    поэтому их кольцом не считаем. Проверка не зависит от того, сомкнулся ли ободок
    (у настоящих колец он рвётся и смыкается от кадра к кадру из-за шума).
    """
    w = np.where(m, np.clip(sm, 0, None), 0.0)
    tot = w.sum()
    if tot <= 0 or m.sum() < 40:
        return False
    yy, xx = np.nonzero(m)
    ww = w[yy, xx]
    cy, cx = (ww * yy).sum() / tot, (ww * xx).sum() / tot
    iy, ix = int(round(cy)), int(round(cx))
    if not (0 <= iy < m.shape[0] and 0 <= ix < m.shape[1]):
        return False
    if sm[iy, ix] >= 0.5 * pk:                       # центр яркий — не кольцо
        return False
    d = np.hypot(yy - cy, xx - cx)
    r_med = float(np.median(d[ww >= 0.5 * pk])) if (ww >= 0.5 * pk).any() else 0.0
    if r_med < 3.0:
        return False
    bright = (ww >= 0.25 * pk) & (d >= 0.5 * r_med)
    ang = np.arctan2(yy[bright] - cy, xx[bright] - cx)
    covered = np.unique(np.floor((ang + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors)
    return len(covered) >= 0.75 * sectors


def split_merged(labels: np.ndarray, smooth: np.ndarray, hi: float, cfg: Config):
    """Разделяет слипшиеся следы соседних частиц.

    Внутри области поднимается порог (доли 0.2, 0.35, 0.5 от её пика). Если на
    каком-то уровне область распадается на несколько ярких ядер, каждое ядро
    становится «семенем», и область делится по водоразделу яркости (watershed):
    каждый пиксель отходит к тому ядру, к которому ведёт подъём яркости.

    Кольцо (область с дыркой) не делится: так выглядит одна частица не в фокусе,
    а её яркий ободок часто распадается на дуги, которые иначе стали бы отдельными
    «частицами», летящими бок о бок.

    Возвращает новые метки, номера разделённых кусков и parent: метка → номер
    исходной области (у кусков одной области он общий).
    """
    d = cfg.detection
    out = np.zeros_like(labels)
    split_ids: set[int] = set()
    parent: dict[int, int] = {}
    nxt = 1
    for r in measure.regionprops(labels):
        sl = r.slice
        m = r.image
        sm = smooth[sl]
        pk = sm[m].max()
        markers = None
        levels = () if is_ring(m, sm, pk) else d.split_levels      # кольцо — одна частица
        for rel in levels:
            sub = m & (sm >= rel * pk)
            lab = measure.label(sub, connectivity=2)
            keep = []
            for q in measure.regionprops(lab, intensity_image=sm):
                if q.area >= d.min_area_px and q.intensity_max >= max(hi, d.split_min_peak * pk):
                    keep.append(q.label)
            if len(keep) >= 2:
                markers = np.zeros_like(lab)
                for n, q in enumerate(keep, 1):
                    markers[lab == q] = n
                break
        if markers is None:
            out[sl][m] = nxt
            parent[nxt] = r.label
            nxt += 1
            continue
        ws = segmentation.watershed(-sm, markers, mask=m)
        for n in range(1, int(ws.max()) + 1):
            sel = ws == n
            if sel.any():
                out[sl][sel] = nxt
                split_ids.add(nxt)
                parent[nxt] = r.label
                nxt += 1
    return out, split_ids, parent
