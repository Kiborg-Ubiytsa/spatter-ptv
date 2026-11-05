"""Настройки приложения и список наборов данных на этом компьютере.

Настройки лежат в папке пользователя:
  Windows — %APPDATA%\\Spatter\\settings.json
  macOS   — ~/Library/Application Support/Spatter/settings.json
  Linux   — ~/.config/spatter/settings.json
Сами кадры остаются там, где лежат (zip или папка); результаты обработки
складываются в «папку результатов» (по умолчанию ~/Spatter).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field


def config_dir() -> str:
    env = os.environ.get("SPATTER_HOME")
    if env:
        return env
    if sys.platform.startswith("win"):
        return os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "Spatter")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/Spatter")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "spatter")


def default_library_dir() -> str:
    env = os.environ.get("SPATTER_HOME")
    return os.path.join(env, "data") if env else os.path.join(os.path.expanduser("~"), "Spatter")


@dataclass
class Settings:
    library_dir: str = field(default_factory=default_library_dir)
    workers: int = 0
    datasets: list = field(default_factory=list)


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Library:
    def __init__(self, cfg_dir: str | None = None):
        self.cfg_dir = cfg_dir or config_dir()
        os.makedirs(self.cfg_dir, exist_ok=True)
        self.path = os.path.join(self.cfg_dir, "settings.json")
        self._lock = threading.RLock()
        data = _read_json(self.path) or {}
        known = {f for f in Settings.__dataclass_fields__}
        self.settings = Settings(**{k: v for k, v in data.items() if k in known})
        # наборы старых версий (скачанные из интернета) больше не поддерживаются
        self.settings.datasets = [d for d in self.settings.datasets if d.get("kind") in ("zip", "folder")]

    # ---- настройки
    def save(self):
        with self._lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(asdict(self.settings), f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)

    def update_settings(self, patch: dict):
        with self._lock:
            if patch.get("library_dir") is not None:
                v = str(patch["library_dir"]).strip()
                self.settings.library_dir = os.path.abspath(os.path.expanduser(v or default_library_dir()))
            if patch.get("workers") is not None:
                self.settings.workers = max(int(patch["workers"] or 0), 0)
            self.save()

    @property
    def library_dir(self) -> str:
        d = os.path.abspath(os.path.expanduser(self.settings.library_dir or default_library_dir()))
        os.makedirs(d, exist_ok=True)
        return d

    # ---- наборы
    def datasets(self) -> list[dict]:
        with self._lock:
            return [dict(d) for d in self.settings.datasets]

    def get(self, ds_id: str) -> dict | None:
        with self._lock:
            for d in self.settings.datasets:
                if d["id"] == ds_id:
                    return dict(d)
        return None

    def upsert(self, ds: dict) -> dict:
        with self._lock:
            ds = dict(ds)
            ds.setdefault("added", time.strftime("%Y-%m-%d %H:%M"))
            for i, d in enumerate(self.settings.datasets):
                if d["id"] == ds["id"]:
                    ds["added"] = d.get("added", ds["added"])
                    self.settings.datasets[i] = {**d, **ds}
                    break
            else:
                self.settings.datasets.insert(0, ds)
            self.save()
            return self.get(ds["id"])

    def set_params(self, ds_id: str, params: dict):
        """Параметры обработки набора (частота кадров, масштаб, пороги) — запоминаются между запусками."""
        with self._lock:
            for d in self.settings.datasets:
                if d["id"] == ds_id:
                    d["params"] = dict(params or {})
                    self.save()
                    return

    def remove(self, ds_id: str) -> bool:
        """Убирает набор из списка. Файлы с кадрами не трогает."""
        with self._lock:
            before = len(self.settings.datasets)
            self.settings.datasets = [d for d in self.settings.datasets if d["id"] != ds_id]
            self.save()
            return len(self.settings.datasets) != before

    def runs_dir(self, ds_id: str) -> str:
        return os.path.join(self.library_dir, "runs", ds_id)

    @staticmethod
    def source_id(source: str) -> str:
        return "ds-" + hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]

    # ---- запуски обработки
    def runs(self, ds_id: str | None = None) -> list[dict]:
        root = os.path.join(self.library_dir, "runs")
        out = []
        if not os.path.isdir(root):
            return out
        ids = [ds_id] if ds_id else sorted(os.listdir(root))
        for i in ids:
            d = os.path.join(root, i)
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d), reverse=True):
                rd = os.path.join(d, name)
                s = _read_json(os.path.join(rd, "summary.json"))
                if not isinstance(s, dict):
                    continue
                sel = _read_json(os.path.join(rd, "selection.json")) or {}
                out.append(dict(dataset=i, name=name, path=rd, particles=s.get("particles"),
                                frames=s.get("frames"), speed_median=(s.get("speed_m_s") or {}).get("median"),
                                fps=s.get("fps"), max_blur_px=sel.get("max_blur_px"), kept=sel.get("kept")))
        out.sort(key=lambda r: r["name"], reverse=True)
        return out
