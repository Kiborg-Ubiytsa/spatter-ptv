"""Чтение кадров: папка с bmp/png/tif, маска (glob) или zip-архивы с кадрами.

Источник — строка: папка, маска, путь к zip или «путь.zip|папка/внутри/архива»,
если в архиве лежит несколько записей. Служебный мусор архивов (__MACOSX, «._*»
от macOS, Thumbs.db) пропускается.

Кадры упорядочиваются по номеру в конце имени файла. У Basler pylon имя выглядит
так: ``Basler_acA720-520um__40252838__20261021_181108385_5477.bmp``, где 5477 —
номер кадра. По разнице номеров считается время между кадрами, поэтому
пропущенные кадры не ломают расчёт скорости.
"""
from __future__ import annotations

import glob
import io
import os
import re
import threading
import zipfile
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

IMAGE_EXT = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
_NUM_RE = re.compile(r"(\d+)(?=\.[A-Za-z0-9]+$)")


@dataclass(frozen=True)
class FrameRef:
    """Ссылка на один кадр: файл на диске или член zip-архива."""

    path: str            # файл кадра или zip-архив
    member: str | None   # имя внутри архива (None для обычного файла)
    number: int          # номер кадра из имени файла

    @property
    def name(self) -> str:
        return os.path.basename(self.member or self.path)


def frame_number(name: str, fallback: int) -> int:
    m = _NUM_RE.search(os.path.basename(name))
    return int(m.group(1)) if m else fallback


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


ZIP_SEP = "|"


def split_source(src: str) -> tuple[str, str | None]:
    """«архив.zip|папка» → (архив.zip, папка/); без разделителя — (src, None)."""
    if ZIP_SEP in src:
        path, inner = src.split(ZIP_SEP, 1)
        inner = inner.strip("/")
        return path, (inner + "/") if inner else ""
    return src, None


def _junk(name: str) -> bool:
    base = os.path.basename(name)
    return name.startswith("__MACOSX/") or "/__MACOSX/" in name or base.startswith("._") or base.startswith(".")


def list_frames(source: str | list[str]) -> list[FrameRef]:
    """Все кадры из источника, отсортированные по номеру кадра.

    source — папка, маска вида ``data/raw/*.bmp``, zip-архив, «архив.zip|папка»
    или список таких строк.
    """
    sources = [source] if isinstance(source, str) else list(source)
    entries: list[tuple[str, str | None]] = []
    for src in sources:
        zpath, inner = split_source(src)
        if inner is not None:
            entries += [e for e in _zip_members(zpath) if e[1].startswith(inner)
                        and "/" not in e[1][len(inner):]]
        elif os.path.isdir(src):
            for f in os.listdir(src):
                full = os.path.join(src, f)
                if f.lower().endswith(".zip"):
                    entries += _zip_members(full)
                elif f.lower().endswith(IMAGE_EXT):
                    entries.append((full, None))
        elif src.lower().endswith(".zip") and os.path.isfile(src):
            entries += _zip_members(src)
        else:
            for f in glob.glob(src):
                if f.lower().endswith(".zip"):
                    entries += _zip_members(f)
                elif f.lower().endswith(IMAGE_EXT):
                    entries.append((f, None))
    entries.sort(key=lambda e: _natural_key(e[1] or e[0]))
    refs = [FrameRef(p, m, frame_number(m or p, i)) for i, (p, m) in enumerate(entries)]
    refs.sort(key=lambda r: (r.number, _natural_key(r.name)))
    nums = [r.number for r in refs]
    if len(set(nums)) != len(nums):
        # номера повторяются (например, две записи в одной папке) — берём порядок имён
        refs = [FrameRef(r.path, r.member, i) for i, r in
                enumerate(sorted(refs, key=lambda r: _natural_key(r.member or r.path)))]
    return refs


def _zip_members(path: str) -> list[tuple[str, str]]:
    with zipfile.ZipFile(path) as z:
        return [(path, n) for n in z.namelist() if n.lower().endswith(IMAGE_EXT) and not _junk(n)]


def zip_folders(path: str) -> list[dict]:
    """Папки внутри архива, где лежат кадры: [{"inner": "rec1/", "frames": 28000, "bytes": …}]."""
    groups: dict[str, dict] = {}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            n = info.filename
            if info.is_dir() or _junk(n) or not n.lower().endswith(IMAGE_EXT):
                continue
            d = n.rsplit("/", 1)[0] + "/" if "/" in n else ""
            g = groups.setdefault(d, dict(inner=d, frames=0, bytes=0))
            g["frames"] += 1
            g["bytes"] += info.file_size
    return sorted(groups.values(), key=lambda g: _natural_key(g["inner"]))


_OPEN: dict[str, zipfile.ZipFile] = {}
_ZIP_LOCK = threading.Lock()


@lru_cache(maxsize=8)
def _open_zip(path: str) -> zipfile.ZipFile:
    z = zipfile.ZipFile(path)
    _OPEN[path] = z
    return z


def _read_member(path: str, member: str) -> bytes:
    with _ZIP_LOCK:                       # окно и обработка могут читать архив одновременно
        return _open_zip(path).read(member)


def close_archives():
    """Закрывает открытые zip-архивы (в Windows открытый файл нельзя удалить)."""
    with _ZIP_LOCK:
        _close_all()


def _close_all():
    for z in list(_OPEN.values()):
        try:
            z.close()
        except Exception:
            pass
    _OPEN.clear()
    _open_zip.cache_clear()


def read_frame(ref: FrameRef) -> np.ndarray:
    """Кадр как 2D-массив float32 в отсчётах камеры (0–255 для 8 бит)."""
    if ref.member is None:
        im = Image.open(ref.path)
    else:
        im = Image.open(io.BytesIO(_read_member(ref.path, ref.member)))
    return to_gray(im)


def to_gray(im: Image.Image) -> np.ndarray:
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im, dtype=np.float32)
    elif im.mode == "L":
        a = np.asarray(im, dtype=np.float32)
    elif im.mode == "P":
        a = np.asarray(im.convert("L"), dtype=np.float32)
    else:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        # монохромная камера, сохранённая в RGB: каналы одинаковые
        a = rgb[..., 0] if np.array_equal(rgb[..., 0], rgb[..., 1]) else rgb.mean(axis=2)
    return np.ascontiguousarray(a, dtype=np.float32)


def raw_pixels(ref: FrameRef) -> tuple[np.ndarray, str]:
    """Пиксели без преобразования типа — для проверки сжатия без потерь."""
    if ref.member is None:
        im = Image.open(ref.path)
    else:
        im = Image.open(io.BytesIO(_read_member(ref.path, ref.member)))
    im.load()
    if im.mode == "P":
        im = im.convert("L")
    return np.asarray(im), im.mode
