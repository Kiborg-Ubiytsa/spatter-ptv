"""Демо приложения на синтетической съёмке — без настоящих кадров.

    python tools/demo.py              → откроет приложение в браузере
    python tools/demo.py --no-open    → только напечатает адрес (для автоматических проверок)

Генерирует трёхмерный разлёт (часть частиц уходит из фокальной плоскости и
размывается), кладёт кадры в zip, как они лежат после копирования с камеры, и
добавляет архив в приложение. Всё складывается во временную папку.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--frames", type=int, default=1500)
    p.add_argument("--keep", help="папка вместо временной (не удаляется)")
    a = p.parse_args()

    from spatter.synth import generate

    tmp = a.keep or tempfile.mkdtemp(prefix="spatter-demo-")
    raw = os.path.join(tmp, "raw")
    zp = os.path.join(tmp, "Монетка 1 кВт 21.10.2026.zip")
    if not os.path.exists(zp):
        print("генерирую синтетическую съёмку…", flush=True)
        generate(raw, n_frames=a.frames, seed=21, rate_per_frame=0.3, birth_spread_px=30,
                 angle_sigma_deg=35, width=(0.3, 1.6), depth_blur_px_per_mm=0.15)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for n in sorted(os.listdir(raw)):
                if n.endswith(".bmp"):
                    z.write(os.path.join(raw, n), "съёмка/" + n)
    os.environ["SPATTER_HOME"] = os.path.join(tmp, "home")
    from spatter.app.backend import Api
    from spatter.app.server import serve
    api = Api()
    api.add_source(zp)
    serve(api, port=a.port, open_browser=not a.no_open)


if __name__ == "__main__":
    main()
