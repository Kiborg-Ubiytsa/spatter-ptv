"""Всё, что окно приложения может попросить у Python.

Каждый публичный метод Api возвращает {"ok": true, "data": …} или
{"ok": false, "error": "понятный текст"} — одинаково для окна (pywebview) и для
браузерного режима (server.py). Длинные дела — обработка и перестроение
графиков — идут фоновыми задачами; окно раз в полсекунды спрашивает их
состояние через poll().

Внутреннее состояние хранится только в полях с подчёркиванием: pywebview
показывает в JavaScript все публичные атрибуты объекта.
"""
from __future__ import annotations

import base64
import functools
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
import zipfile

import numpy as np
import yaml

from .. import __version__
from ..config import Config, load_config
from ..io import ZIP_SEP, close_archives, list_frames, zip_folders
from .library import Library


class UserError(Exception):
    """Ошибка, текст которой можно показать как есть."""


def _ok(data=None):
    return {"ok": True, "data": data}


def _err(msg: str):
    return {"ok": False, "error": msg}


def api_method(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return _ok(fn(self, *args, **kwargs))
        except (UserError, ValueError, FileNotFoundError) as e:
            return _err(str(e))
        except zipfile.BadZipFile:
            return _err("Архив повреждён или это не zip.")
        except Exception as e:  # неожиданное — в журнал и коротко пользователю
            traceback.print_exc()
            return _err(f"Что-то пошло не так: {type(e).__name__}: {e}")
    return wrapper


def _png_url(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def read_selection_safe(run_dir: str) -> dict:
    from ..plots import read_selection
    try:
        return read_selection(run_dir)
    except (OSError, ValueError):
        return {}


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- фоновые задачи
class Job:
    def __init__(self, kind: str, title: str):
        self.id = uuid.uuid4().hex[:8]
        self.kind = kind
        self.title = title
        self.state = "running"          # running | done | error | cancelled
        self.stage = ""
        self.done = 0.0
        self.total = 0.0
        self.unit = ""
        self.message = ""
        self.result = None
        self.error = None
        self.started = time.time()
        self.finished = None
        self.rate = 0.0
        self._stop = threading.Event()
        self._last = (time.time(), 0.0)

    def set(self, stage=None, done=None, total=None, unit=None, message=None):
        if stage is not None:
            self.stage = stage
        if total is not None:
            self.total = float(total)
        if unit is not None:
            self.unit = unit
        if message is not None:
            self.message = message
        if done is not None:
            now = time.time()
            t0, d0 = self._last
            if now - t0 >= 0.5:
                inst = (done - d0) / (now - t0)
                self.rate = inst if self.rate == 0 else 0.7 * self.rate + 0.3 * inst
                self._last = (now, done)
            self.done = float(done)

    def should_stop(self) -> bool:
        return self._stop.is_set()

    def to_dict(self):
        frac = (self.done / self.total) if self.total else 0.0
        eta = (self.total - self.done) / self.rate if self.rate > 0 and self.total else None
        return dict(id=self.id, kind=self.kind, title=self.title, state=self.state, stage=self.stage,
                    done=self.done, total=self.total, unit=self.unit, fraction=max(0.0, min(frac, 1.0)),
                    message=self.message, result=self.result, error=self.error, rate=self.rate, eta=eta,
                    elapsed=(self.finished or time.time()) - self.started)


class _Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- API
class Api:
    def __init__(self, cfg_dir: str | None = None):
        self._lib = Library(cfg_dir)
        self._jobs: dict[str, Job] = {}
        self._jobs_lock = threading.Lock()
        self._window = None          # окно pywebview; None в браузерном режиме
        self._frames_cache: dict[str, tuple[float, list]] = {}

    # ---- служебное
    def _start(self, kind: str, title: str, target, *args) -> Job:
        job = Job(kind, title)
        with self._jobs_lock:
            running = [j for j in self._jobs.values() if j.kind == kind and j.state == "running"]
            if running:
                raise UserError("Такое дело уже идёт — дождись конца или нажми «Отмена».")
            self._jobs[job.id] = job

        def runner():
            try:
                job.result = target(job, *args)
                job.state = "done"
            except _Cancelled:
                job.state = "cancelled"
                job.message = "Отменено."
            except (UserError, ValueError, FileNotFoundError) as e:
                job.state, job.error = "error", str(e)
            except Exception as e:
                traceback.print_exc()
                job.state, job.error = "error", f"{type(e).__name__}: {e}"
            job.finished = time.time()

        threading.Thread(target=runner, daemon=True, name=f"job-{kind}").start()
        return job

    def _frames(self, source: str):
        """Список кадров набора (кэшируется на 60 с)."""
        now = time.time()
        hit = self._frames_cache.get(source)
        if hit and now - hit[0] < 60:
            return hit[1]
        refs = list_frames(source)
        self._frames_cache[source] = (now, refs)
        return refs

    def _dataset(self, ds_id: str) -> dict:
        ds = self._lib.get(ds_id)
        if not ds:
            raise UserError("Набор не найден — возможно, его убрали из списка.")
        return ds

    @staticmethod
    def _dataset_view(ds: dict) -> dict:
        out = dict(ds)
        out["exists"] = os.path.exists(ds.get("path", ""))
        out["status"] = "ready" if out["exists"] else "missing"
        out.setdefault("params", {})
        return out

    # ---- состояние и настройки
    @api_method
    def state(self):
        """Всё, что нужно окну при запуске."""
        s = self._lib.settings
        return dict(
            version=__version__,
            settings=dict(library_dir=self._lib.library_dir, workers=s.workers),
            datasets=[self._dataset_view(d) for d in self._lib.datasets()],
            native=self._window is not None,
            cpu=os.cpu_count() or 1,
        )

    @api_method
    def save_settings(self, patch: dict):
        self._lib.update_settings(dict(patch or {}))
        return self.state()["data"]

    # ---- наборы кадров
    @api_method
    def add_source(self, path: str):
        """Добавляет zip-архив или папку с кадрами. В архиве может быть несколько записей
        (папок с кадрами) — каждая становится отдельным набором."""
        path = os.path.abspath(os.path.expanduser((path or "").strip().strip('"')))
        if os.path.isfile(path) and path.lower().endswith(".zip"):
            return self._add_zip(path)
        if os.path.isdir(path):
            return [self._add_folder(path)]
        if os.path.isfile(path):
            raise UserError("Это не zip-архив. Выбери zip с кадрами или папку с кадрами.")
        raise UserError("Такого файла или папки нет.")

    def _add_zip(self, path: str) -> list[dict]:
        groups = [g for g in zip_folders(path) if g["frames"] >= 2]
        if not groups:
            raise UserError("В архиве нет кадров (bmp, png, tif, jpg).")
        zname = os.path.splitext(os.path.basename(path))[0]
        size = os.path.getsize(path)
        added = []
        for g in groups:
            source = path + ZIP_SEP + g["inner"].rstrip("/")
            inner = g["inner"].rstrip("/")
            title = zname if len(groups) == 1 else f"{zname} / {inner or '(корень архива)'}"
            ds = self._lib.upsert(dict(id=Library.source_id(source), kind="zip", title=title, path=path,
                                       inner=inner, source=source, frames=g["frames"],
                                       bytes=g["bytes"], zip_bytes=size))
            self._frames_cache.pop(source, None)
            added.append(self._dataset_view(ds))
        return added

    def _add_folder(self, path: str) -> dict:
        refs = list_frames(path)
        if len(refs) < 2:
            raise UserError("В папке нет кадров (bmp, png, tif, jpg) или zip-архивов с ними.")
        size = sum(os.path.getsize(r.path) for r in refs if r.member is None)
        ds = self._lib.upsert(dict(id=Library.source_id(path), kind="folder",
                                   title=os.path.basename(path.rstrip(os.sep)) or path,
                                   path=path, inner="", source=path, frames=len(refs), bytes=size))
        self._frames_cache.pop(path, None)
        return self._dataset_view(ds)

    @api_method
    def remove_dataset(self, ds_id: str):
        ds = self._lib.get(ds_id)
        if ds:
            self._frames_cache.pop(ds.get("source", ""), None)
        close_archives()
        self._lib.remove(ds_id)
        return True

    @api_method
    def dataset_info(self, ds_id: str):
        ds = self._dataset(ds_id)
        v = self._dataset_view(ds)
        v["runs"] = self._lib.runs(ds_id)
        if v["status"] != "ready":
            return v
        refs = self._frames(ds["source"])
        nums = [r.number for r in refs]
        v["frames"] = len(refs)
        v["first"] = nums[0] if nums else None
        v["last"] = nums[-1] if nums else None
        v["gaps"] = sum(1 for a, b in zip(nums, nums[1:]) if b - a > 1)
        return v

    @api_method
    def save_params(self, ds_id: str, params: dict):
        self._dataset(ds_id)
        self._lib.set_params(ds_id, params)
        return True

    # ---- системные мелочи
    @api_method
    def pick_folder(self, start: str = ""):
        if self._window is None:
            return None
        import webview
        res = self._window.create_file_dialog(webview.FileDialog.FOLDER, directory=start or "")
        return res[0] if res else None

    @api_method
    def pick_file(self, kind: str = "image"):
        if self._window is None:
            return None
        import webview
        if kind == "zip":
            types = ("Zip-архивы (*.zip)", "Все файлы (*.*)")
        else:
            types = ("Изображения (*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff)", "Все файлы (*.*)")
        res = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=types)
        return res[0] if res else None

    @api_method
    def open_path(self, path: str):
        if not path or not os.path.exists(path):
            raise UserError("Папки или файла уже нет.")
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return True

    @api_method
    def open_url(self, url: str):
        if not str(url).startswith(("https://", "http://")):
            raise UserError("Это не ссылка.")
        webbrowser.open(url)
        return True

    # ---- масштаб
    @api_method
    def measure_scale(self, path: str):
        from ..scale import measure_scale
        path = (path or "").strip().strip('"')
        if not os.path.isfile(path):
            raise UserError("Файла с фотографией линейки нет.")
        r = measure_scale(path)
        if r["ticks"] < 10:
            raise UserError("Не нашёл деления линейки. Нужна чёткая фотография миллиметровых делений поперёк кадра.")
        return r

    # ---- обработка
    def _config(self, ds: dict, params: dict, output: str) -> Config:
        p = dict(params or {})
        workers = self._lib.settings.workers or os.cpu_count() or 1
        n = len(self._frames(ds["source"])) if output else 0
        chunk = int(min(1500, max(150, n / (workers * 6)))) if n else 600   # мелкие куски — плавный прогресс
        cfg = load_config(None, frames=ds["source"], output=output,
                          workers=self._lib.settings.workers, chunk_frames=chunk)

        def num(key, default=None, cast=float):
            v = p.get(key, default)
            if v in (None, ""):
                return default
            try:
                return cast(v)
            except (TypeError, ValueError):
                raise UserError(f"Поле «{key}»: нужно число.") from None

        cfg.camera.fps = num("fps")
        cfg.camera.exposure_s = num("exposure_s")
        cfg.camera.mm_per_px = num("mm_per_px", cfg.camera.mm_per_px)
        cfg.geometry.normal_deg = num("normal_deg", cfg.geometry.normal_deg)
        cfg.geometry.mask_bright = num("mask_bright", cfg.geometry.mask_bright)
        cfg.detection.k_high = num("k_high", cfg.detection.k_high)
        cfg.detection.k_low = num("k_low", cfg.detection.k_low)
        cfg.tracking.max_disp_px = num("max_disp_px", cfg.tracking.max_disp_px)
        cfg.tracking.ncc_min = num("ncc_min", cfg.tracking.ncc_min)
        cone = p.get("speed_cone_deg", 20)
        cfg.plots.speed_cone_deg = None if cone in (None, "", "all") else float(cone)
        if "acceptance_correction" in p:
            cfg.analysis.acceptance_correction = bool(p["acceptance_correction"])
        if "use_single_frame" in p:
            cfg.analysis.use_single_frame = bool(p["use_single_frame"])
        if not cfg.camera.fps or cfg.camera.fps <= 0:
            raise UserError("Укажи частоту кадров — без неё скорость не посчитать.")
        if cfg.camera.mm_per_px <= 0:
            raise UserError("Масштаб должен быть больше нуля.")
        if cfg.detection.k_low > cfg.detection.k_high:
            raise UserError("Порог края следа не может быть выше порога ядра.")
        return cfg

    def _ready(self, ds_id: str) -> dict:
        ds = self._dataset(ds_id)
        if not os.path.exists(ds.get("path", "")):
            raise UserError("Файла с кадрами нет на месте — его переместили или удалили. "
                            "Убери набор из списка и добавь заново.")
        return ds

    @api_method
    def preview(self, ds_id: str, params: dict, index: int = 0):
        from ..preview import preview
        ds = self._ready(ds_id)
        cfg = self._config(ds, dict(params or {}, fps=(params or {}).get("fps") or 1), output="")
        refs = self._frames(ds["source"])
        buf = io.BytesIO()
        info = preview(cfg, int(index or 0), buf, refs=refs)
        info["image"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        return info

    @api_method
    def find_busy_frame(self, ds_id: str, params: dict):
        """Ищет кадр, где частиц побольше, — чтобы просмотр не начинался с пустоты."""
        from ..detect import FrameSource
        ds = self._ready(ds_id)
        cfg = self._config(ds, dict(params or {}, fps=1), output="")
        refs = self._frames(ds["source"])
        src = FrameSource(refs, cfg)
        n = len(refs)
        best, best_n = 0, -1
        for i in sorted({int(n * k / 24) for k in range(1, 24)}):
            i = min(i, n - 2)
            k = len(src.process(i).detections)
            if k > best_n:
                best, best_n = i, k
        return dict(index=best, detections=best_n)

    @api_method
    def start_processing(self, ds_id: str, params: dict):
        ds = self._ready(ds_id)
        run_dir = os.path.join(self._lib.runs_dir(ds_id), time.strftime("%Y-%m-%d_%H%M%S"))
        cfg = self._config(ds, params, run_dir)
        self._lib.set_params(ds_id, params)
        job = self._start("process", f"Обработка: {ds['title']}", self._process_job, ds, cfg)
        return job.to_dict()

    def _process_job(self, job: Job, ds: dict, cfg: Config):
        from ..pipeline import Cancelled as PCancelled
        from ..pipeline import PipelineError, run
        from ..plots import apply_selection, make_all
        weights = {"detect": (0.0, 0.85), "tracks": (0.85, 0.92), "plots": (0.92, 1.0)}
        names = {"detect": "Поиск частиц", "tracks": "Треки и поправка", "plots": "Графики"}
        job.set(stage="detect", done=0, total=1000, unit="permille", message="Читаю кадры…")

        def prog(stage, done, total):
            a, b = weights[stage]
            frac = a + (b - a) * (done / total if total else 0)
            msg = f"{names[stage]}: {done}/{total}" if stage == "detect" else names[stage]
            job.set(stage=stage, done=frac * 1000, message=msg)

        os.makedirs(cfg.output, exist_ok=True)
        with open(os.path.join(cfg.output, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
        with open(os.path.join(cfg.output, "dataset.json"), "w", encoding="utf-8") as f:
            json.dump({k: ds.get(k) for k in ("id", "kind", "title", "path", "inner", "source")},
                      f, ensure_ascii=False, indent=2)
        try:
            run(cfg, verbose=False, progress=prog, should_stop=job.should_stop)
            # область источника запоминается для набора: новая обработка той же записи берёт её сразу
            apply_selection(cfg.output, None, source=ds.get("src_rect"))
            make_all(cfg.output, cfg, progress=prog)
        except PCancelled:
            raise _Cancelled() from None
        except PipelineError as e:
            raise UserError(str(e)) from None
        job.set(stage="done", done=1000, message="Готово.")
        return dict(run=cfg.output, dataset=ds["id"])

    # ---- результаты
    def _run_dir(self, run_dir: str) -> str:
        if not run_dir or not os.path.exists(os.path.join(run_dir, "summary.json")):
            raise UserError("Результатов этого запуска уже нет.")
        return run_dir

    @api_method
    def runs(self, ds_id: str | None = None):
        return self._lib.runs(ds_id or None)

    @api_method
    def run_results(self, run_dir: str):
        import pandas as pd
        from ..plots import FIGURES, read_selection
        run_dir = self._run_dir(run_dir)
        summary = _read_json(os.path.join(run_dir, "summary.json")) or {}
        summary.pop("config", None)
        figs = {}
        for name in FIGURES:
            url = _png_url(os.path.join(run_dir, "figures", name + ".png"))
            if url:
                figs[name] = url
        sel = read_selection(run_dir)
        # сводка по отобранным частицам (по ним построены графики)
        P = pd.read_csv(os.path.join(run_dir, "particles.csv"))
        if "selected" in P:
            P = P[P["selected"].astype(bool)]
        kept = dict(n=int(len(P)))
        for col, key in (("speed_m_s", "speed"), ("v_normal_m_s", "v_normal"), ("angle_deg", "angle"),
                         ("width_mm", "width")):
            if col in P and len(P):
                x = P[col].dropna()
                kept[key] = dict(median=float(x.median()), p10=float(x.quantile(0.1)),
                                 p90=float(x.quantile(0.9))) if len(x) else {}
        return dict(path=run_dir, summary=summary, figures=figs,
                    dataset=_read_json(os.path.join(run_dir, "dataset.json")) or {},
                    selection=sel, kept=kept,
                    files=dict(particles=os.path.join(run_dir, "particles.csv"),
                               figures=os.path.join(run_dir, "figures")))

    @api_method
    def stack_data(self, run_dir: str):
        """Наложение кадров и следы частиц поверх него — для вкладки «Наложение».

        Частицы — столбцы одинаковой длины (id, размытие края, угол, скорость, вес,
        способ измерения); tracks — для каждой частицы её положения по кадрам подряд,
        [x0, y0, x1, y1, …] в пикселях (траектория); segs — отрезки следов на отдельных
        кадрах [номер частицы, x0, y0, x1, y1] — ими рисуются частицы, видные на одном кадре.
        """
        import pandas as pd
        from ..plots import read_selection
        from ..stack import PREVIEW
        run_dir = self._run_dir(run_dir)
        img = _png_url(os.path.join(run_dir, PREVIEW))
        if img is None:
            raise UserError("Этот запуск сделан старой версией — наложения в нём нет. Запусти обработку заново.")
        from PIL import Image

        from ..stack import display_array, load_stack
        with Image.open(os.path.join(run_dir, PREVIEW)) as im:
            w, h = im.size
        gray = None
        st = load_stack(run_dir)
        if st is not None:                 # серое наложение — под цветные следы частиц
            buf = io.BytesIO()
            Image.fromarray((display_array(*st) * 255).astype(np.uint8), "L").save(buf, "PNG")
            gray = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        summary = _read_json(os.path.join(run_dir, "summary.json")) or {}
        cfg = summary.get("config") or {}
        P = pd.read_csv(os.path.join(run_dir, "particles.csv"))
        if "blur_px" not in P:
            raise UserError("В этом запуске нет оценки резкости — запусти обработку заново.")
        P = P.reset_index(drop=True)
        index = {int(pid): i for i, pid in enumerate(P["particle"])}
        segs = []
        tracks = [[] for _ in range(len(P))]
        dp = os.path.join(run_dir, "detections.csv.gz")
        if os.path.exists(dp):
            D = pd.read_csv(dp, usecols=["track", "frame", "x", "y", "theta", "ext_major"])
            D = D[D["track"].isin(index.keys())]
            for tr, g in D.sort_values("frame").groupby("track", sort=False):
                tracks[index[int(tr)]] = np.round(g[["x", "y"]].to_numpy(), 1).ravel().tolist()
            ux, uy = np.cos(D["theta"].to_numpy()), np.sin(D["theta"].to_numpy())
            half = np.maximum(D["ext_major"].to_numpy() - 1.0, 1.0) / 2
            x, y = D["x"].to_numpy(), D["y"].to_numpy()
            pi = D["track"].map(index).to_numpy()
            arr = np.column_stack([pi, x - ux * half, y - uy * half, x + ux * half, y + uy * half])
            segs = np.round(arr, 1).tolist()

        def col(name, digits=3):
            if name not in P:
                return [None] * len(P)
            v = P[name].astype(float).round(digits)
            return [None if not np.isfinite(a) else float(a) for a in v]

        sel = read_selection(run_dir)
        from ..source import initial_velocity
        v0x, v0y = initial_velocity(P)
        return dict(
            image=img, image_gray=gray or img, width=w, height=h, mm_per_px=summary.get("mm_per_px"),
            frames=summary.get("frames"), fps=summary.get("fps"),
            normal_deg=(cfg.get("geometry") or {}).get("normal_deg", 0.0),
            reliable_angle_deg=summary.get("reliable_angle_deg"),
            particles=dict(blur=col("blur_px", 2), angle=col("angle_deg", 2), speed=col("speed_m_s", 3),
                           weight=col("weight", 4) if "weight" in P else [1.0] * len(P),
                           width=col("width_mm", 3),
                           method=P["method"].astype(str).tolist() if "method" in P else [],
                           # для отбора «из источника» в окне: откуда и куда частица полетела сначала
                           x0=col("x_first_px", 2), y0=col("y_first_px", 2),
                           vx0=[None if not np.isfinite(v) else round(float(v), 2) for v in v0x],
                           vy0=[None if not np.isfinite(v) else round(float(v), 2) for v in v0y]),
            segs=segs, tracks=tracks, selection=sel,
        )

    @api_method
    def apply_selection(self, run_dir: str, max_blur_px=None, source="keep"):
        """Запоминает отбор (порог резкости и область источника) и перестраивает графики.

        source — [x0, y0, x1, y1] в пикселях кадра, None — без отбора по источнику,
        "keep" — оставить как было.
        """
        from ..source import normalize_rect
        run_dir = self._run_dir(run_dir)
        t = None if max_blur_px in (None, "", "all") else float(max_blur_px)
        if t is not None and t <= 0:
            raise UserError("Порог размытия должен быть больше нуля.")
        if source != "keep":
            source = normalize_rect(source)
        job = self._start("plots", "Перестраиваю графики", self._selection_job, run_dir, t, source)
        return job.to_dict()

    def _selection_job(self, job: Job, run_dir: str, t, source="keep"):
        from ..plots import apply_selection, make_all
        job.set(stage="plots", done=0, total=1, unit="steps", message="Отбираю частицы…")
        P = apply_selection(run_dir, t, source=source)
        if source != "keep":
            # область источника — свойство установки: следующая обработка этой записи возьмёт её же
            ds_id = (_read_json(os.path.join(run_dir, "dataset.json")) or {}).get("id")
            if ds_id and self._lib.get(ds_id):
                self._lib.upsert(dict(id=ds_id, src_rect=source))
        kept = int(P["selected"].sum())
        if kept == 0:
            raise UserError("С таким отбором не осталось ни одной частицы — сделай порог мягче "
                            "или выдели источник побольше.")
        cfg = load_config(os.path.join(run_dir, "config.yaml"))
        cfg.output = run_dir

        def prog(stage, done, total):
            job.set(done=done, total=total, message=f"Графики: {done}/{total}")
        make_all(run_dir, cfg, progress=prog)
        job.set(stage="done", message="Готово.")
        sel = read_selection_safe(run_dir)
        return dict(run=run_dir, kept=kept, total=int(len(P)), max_blur_px=t, source=sel.get("source"),
                    from_source=sel.get("from_source"))

    @api_method
    def delete_run(self, run_dir: str):
        import shutil
        root = os.path.join(self._lib.library_dir, "runs")
        if not os.path.abspath(run_dir).startswith(os.path.abspath(root) + os.sep):
            raise UserError("Удалять можно только запуски из папки результатов приложения.")
        shutil.rmtree(run_dir, ignore_errors=True)
        return True

    # ---- задачи
    @api_method
    def poll(self):
        with self._jobs_lock:
            now = time.time()
            for k in [k for k, j in self._jobs.items() if j.finished and now - j.finished > 600]:
                del self._jobs[k]
            return [j.to_dict() for j in sorted(self._jobs.values(), key=lambda j: j.started)]

    @api_method
    def cancel(self, job_id: str):
        j = self._jobs.get(job_id)
        if j and j.state == "running":
            j._stop.set()
            j.message = "Останавливаю…"
        return True

    @api_method
    def forget_job(self, job_id: str):
        with self._jobs_lock:
            j = self._jobs.get(job_id)
            if j and j.state != "running":
                del self._jobs[job_id]
        return True

