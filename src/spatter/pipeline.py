"""Полный прогон: кадры → детекции → связи → треки → таблица частиц."""
from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from PIL import Image

from .acceptance import add_weights
from .config import Config
from .detect import FrameSource
from .io import list_frames
from .link import link_pair
from .stack import save_stack
from .tracks import build_tracks, particle_table


class PipelineError(RuntimeError):
    """Обработка не может продолжаться (нет кадров, нет частот, нет частиц)."""


class Cancelled(Exception):
    """Обработку остановили по просьбе пользователя."""


def _chunk_job(cfg: Config, refs, start: int, stop: int):
    """Детекции на кадрах [start, stop) и связи для пар (t, t+1), где t в этом диапазоне.

    Попутно копит наложение: поэлементный максимум остатка (кадр − фон) по кадрам
    куска — так на одной картинке видны все следы за запись.
    """
    src = FrameSource(refs, cfg)
    dets, links = [], []
    valid_sum, valid_n = None, 0
    smax, bg_sample = None, None
    prev = None
    last = min(stop + 1, len(refs))
    mid = (start + stop) // 2
    for i in range(start, last):
        fd = src.process(i)
        if i < stop:
            dets.extend(fd.detections)
            smax = fd.residual.copy() if smax is None else np.maximum(smax, fd.residual)
            if (i - start) % 25 == 0:
                valid_sum = fd.valid.astype(np.int32) if valid_sum is None else valid_sum + fd.valid
                valid_n += 1
            if i == mid or bg_sample is None:
                bg_sample = src.background(i)[0].copy()
        if prev is not None:
            links.extend(link_pair(prev, fd, cfg))
        prev = fd
    return dict(start=start, dets=dets, links=links, vsum=valid_sum, vn=valid_n, smax=smax, bg=bg_sample)


def run(cfg: Config, limit: int | None = None, verbose: bool = True, progress=None,
        should_stop=None) -> dict:
    """Обрабатывает запись и пишет результаты в cfg.output.

    progress(stage, done, total) — вызывается по ходу работы (stage: "detect", "tracks");
    should_stop() — если вернёт True, обработка прерывается исключением Cancelled.
    """
    t0 = time.time()
    refs = list_frames(cfg.frames)
    if limit:
        refs = refs[:limit]
    if len(refs) < 2:
        raise PipelineError(f"кадров не найдено или их меньше двух: {cfg.frames}")
    if not cfg.camera.fps:
        raise PipelineError("не задана частота кадров (camera.fps)")
    os.makedirs(cfg.output, exist_ok=True)
    n = len(refs)
    gaps = np.diff([r.number for r in refs])
    if verbose:
        print(f"кадров: {n}; номера {refs[0].number}…{refs[-1].number}; "
              f"пропусков в нумерации: {int((gaps > 1).sum())}", flush=True)

    workers = cfg.workers or os.cpu_count() or 1
    chunk = max(int(cfg.chunk_frames), 50)
    bounds = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
    det_parts, link_parts = {}, {}
    acc = dict(vsum=None, vn=0, smax=None, bgs=[])
    done = 0

    def merge(r):
        det_parts[r["start"]], link_parts[r["start"]] = r["dets"], r["links"]
        acc["vsum"] = r["vsum"] if acc["vsum"] is None else acc["vsum"] + r["vsum"]
        acc["vn"] += r["vn"]
        acc["smax"] = r["smax"] if acc["smax"] is None else np.maximum(acc["smax"], r["smax"])
        acc["bgs"].append(r["bg"])

    def tick():
        if verbose:
            _progress(done, len(bounds), t0)
        if progress:
            progress("detect", done, len(bounds))

    def stop_requested():
        return bool(should_stop and should_stop())

    if progress:
        progress("detect", 0, len(bounds))
    if workers > 1 and len(bounds) > 1:
        # spawn на всех системах: fork из процесса с потоками (окно, фоновые задачи) ненадёжен,
        # а в собранном приложении дочерние процессы стартуют через freeze_support()
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        try:
            futs = [ex.submit(_chunk_job, cfg, refs, s, e) for s, e in bounds]
            for f in as_completed(futs):
                if stop_requested():
                    raise Cancelled()
                merge(f.result())
                done += 1
                tick()
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
    else:
        for s, e in bounds:
            if stop_requested():
                raise Cancelled()
            merge(_chunk_job(cfg, refs, s, e))
            done += 1
            tick()
    if stop_requested():
        raise Cancelled()
    if progress:
        progress("tracks", 0, 1)

    dets = pd.DataFrame([d for s in sorted(det_parts) for d in det_parts[s]])
    links = pd.DataFrame([l for s in sorted(link_parts) for l in link_parts[s]])
    if dets.empty:
        raise PipelineError("ни одной частицы не найдено — проверьте пороги и маску на просмотре кадров")
    dets = build_tracks(dets, links, cfg)
    particles, info = particle_table(dets, cfg)
    valid = (acc["vsum"] / max(acc["vn"], 1)) >= 0.5
    Image.fromarray((valid * 255).astype(np.uint8)).save(os.path.join(cfg.output, "valid_mask.png"))
    background = np.median(np.stack(acc["bgs"]), axis=0).astype(np.float32)
    save_stack(cfg.output, acc["smax"].astype(np.float32), background, valid)
    a = cfg.analysis
    if a.acceptance_correction and len(particles):
        particles = add_weights(particles, valid, cfg.camera.fps, info.get("duty_used"),
                                a.use_single_frame, a.single_min_aspect, a.max_weight)
        info["weight_capped"] = int((particles["acceptance"] < 1.0 / a.max_weight).sum())
        info["weighted_total"] = float(particles["weight"].sum())
    else:
        particles["acceptance"] = 1.0
        particles["weight"] = 1.0

    dets.to_csv(os.path.join(cfg.output, "detections.csv.gz"), index=False)
    links.to_csv(os.path.join(cfg.output, "links.csv.gz"), index=False)
    particles.to_csv(os.path.join(cfg.output, "particles.csv"), index=False)
    summary = dict(
        frames=n, detections=int(len(dets)), links=int(len(links)),
        particles=int(len(particles)), seconds=round(time.time() - t0, 1),
        fps=cfg.camera.fps, mm_per_px=cfg.camera.mm_per_px, **info,
        speed_m_s=_stats(particles.get("speed_m_s")),
        v_normal_m_s=_stats(particles.get("v_normal_m_s")),
        angle_deg=_stats(particles.get("angle_deg")),
        width_mm=_stats(particles.get("width_mm")),
        config=cfg.to_dict(),
    )
    with open(os.path.join(cfg.output, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    if verbose:
        print(f"готово за {summary['seconds']} с: частиц {len(particles)} "
              f"(по трекам {info.get('n_track', 0)}, по следу {info.get('n_streak', 0)})")
    if progress:
        progress("tracks", 1, 1)
    return summary


def _stats(x) -> dict:
    if x is None or len(x) == 0:
        return {}
    x = pd.Series(x).dropna()
    if x.empty:
        return {}
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(x.median()),
                std=float(x.std()), p10=float(x.quantile(0.1)), p90=float(x.quantile(0.9)))


def _progress(done: int, total: int, t0: float):
    el = time.time() - t0
    eta = el / done * (total - done)
    sys.stdout.write(f"\rчасть {done}/{total}  прошло {el:5.0f} с  осталось ≈{eta:5.0f} с")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")
