"""Командная строка: spatter <команда> …

  scale     масштаб по фото линейки
  preview   проверочная картинка для пары кадров (подбор порогов и маски)
  run       обработка всей записи → results/particles.csv
  plot      графики по результатам (PNG и PDF); --max-blur — только резкие частицы
  all       run + plot
  synth     синтетическая съёмка с известным ответом
  validate  синтетика → обработка → сравнение с ответом
  validate-depth  проверка отбора по резкости на трёхмерной синтетике

Кадры: папка, zip-архив или «архив.zip|папка/в/архиве» (поле frames в конфиге).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings


def _cfg(path, **kw):
    from .config import load_config
    cfg = load_config(path)
    for k, v in kw.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def _source_args(s):
    g = s.add_mutually_exclusive_group()
    g.add_argument("--source", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="область источника на кадре, пикс: только частицы, чья траектория назад "
                        "проходит через неё (без рикошетов от стенок)")
    g.add_argument("--no-source", action="store_true", help="снять отбор по источнику")


def main(argv=None):
    from .pipeline import PipelineError
    try:
        return _main(argv)
    except (PipelineError, ValueError) as e:
        print(f"ошибка: {e}", file=sys.stderr)
        return 2


def _main(argv=None):
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    p = argparse.ArgumentParser(prog="spatter", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scale", help="масштаб по фото линейки")
    s.add_argument("image")
    s.add_argument("--rows", help="строки с делениями, например 366:388 (по умолчанию ищутся сами)")
    s.add_argument("--vertical", action="store_true", help="линейка стоит вертикально")

    s = sub.add_parser("preview", help="проверочная картинка для пары кадров")
    s.add_argument("config")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, default=0, help="порядковый номер кадра в записи")
    g.add_argument("--frame", type=int, help="номер кадра из имени файла")
    s.add_argument("--out", default=None)

    blur_help = ("допустимое размытие края следа, пикс: графики только по резким частицам "
                 "(из фокальной плоскости); 0 — снять отбор")
    for name in ("run", "all"):
        s = sub.add_parser(name, help="обработка записи" if name == "run" else "обработка и графики")
        s.add_argument("config")
        s.add_argument("--limit", type=int, help="обработать только первые N кадров (для пробы)")
        s.add_argument("--workers", type=int)
        if name == "all":
            s.add_argument("--max-blur", type=float, help=blur_help)
            _source_args(s)

    s = sub.add_parser("plot", help="графики по готовым результатам")
    s.add_argument("config")
    s.add_argument("--max-blur", type=float, help=blur_help)
    _source_args(s)

    s = sub.add_parser("synth", help="синтетическая съёмка")
    s.add_argument("out")
    s.add_argument("--frames", type=int, default=600)
    s.add_argument("--fps", type=float, default=525.0)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--rate", type=float, default=0.1, help="частиц на кадр")

    s = sub.add_parser("validate", help="проверка на синтетике")
    s.add_argument("--out", default=None, help="папка (по умолчанию validation или validation_dots)")
    s.add_argument("--regime", choices=["streaks", "dots"], default="streaks",
                   help="streaks — длинная выдержка, штрихи; dots — короткая, цепочки точек-бус")
    s.add_argument("--frames", type=int, default=None, help="кадров (по умолчанию 2500 для streaks, 1500 для dots)")
    s.add_argument("--seed", type=int, default=21)
    s.add_argument("--workers", type=int, default=0)

    s = sub.add_parser("validate-depth", help="проверка отбора по резкости")
    s.add_argument("--out", default="validation_depth")
    s.add_argument("--frames", type=int, default=6000)
    s.add_argument("--blur-per-mm", type=float, default=0.15,
                   help="рост размытия, пикс на мм удаления от фокальной плоскости")
    s.add_argument("--workers", type=int, default=0)

    a = p.parse_args(argv)

    if a.cmd == "scale":
        from .scale import measure_scale
        rows = tuple(int(x) for x in a.rows.split(":")) if a.rows else None
        r = measure_scale(a.image, rows, vertical=a.vertical)
        print(f"{r['px_per_mm']:.3f} пикс/мм  →  camera.mm_per_px: {r['mm_per_px']:.5f}")
        print(f"делений: {r['ticks']}, разброс положений {r['resid_rms_px']:.2f} пикс, строки {r['rows']}")
        if r["nonuniformity"] is not None:
            print(f"неравномерность масштаба по кадру: {100 * r['nonuniformity']:.1f} %")
        return 0

    if a.cmd == "preview":
        from .preview import preview
        cfg = _cfg(a.config)
        out = a.out or os.path.join(cfg.output, f"preview_{a.frame if a.frame is not None else a.index}.png")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        r = preview(cfg, a.index, out, a.frame)
        print(json.dumps(r, ensure_ascii=False, default=float))
        print(f"картинка: {out}")
        return 0

    if a.cmd in ("run", "all"):
        from .pipeline import run
        cfg = _cfg(a.config, workers=a.workers)
        run(cfg, limit=a.limit)
        if a.cmd == "run":
            return 0

    if a.cmd in ("plot", "all"):
        from .plots.figures import KEEP, apply_selection, make_all, read_selection
        cfg = _cfg(a.config)
        if a.max_blur is not None or a.source or a.no_source:
            prev = read_selection(cfg.output)
            mb = (a.max_blur or None) if a.max_blur is not None else prev.get("max_blur_px")
            src = None if a.no_source else (a.source if a.source else KEEP)
            P = apply_selection(cfg.output, mb, source=src)
            print(f"отобрано частиц: {int(P['selected'].sum())} из {len(P)}"
                  + (f" (из источника {int(P['from_source'].sum())})" if read_selection(cfg.output).get("source") else ""))
        elif not read_selection(cfg.output):
            apply_selection(cfg.output, None, source=None)
        for f in make_all(cfg.output, cfg):
            print(f)
        return 0

    if a.cmd == "synth":
        from .synth import generate
        t = generate(a.out, n_frames=a.frames, fps=a.fps, seed=a.seed, rate_per_frame=a.rate,
                     birth_spread_px=30)
        print(f"кадров: {a.frames}, частиц: {len(t)} → {a.out}")
        return 0

    if a.cmd == "validate":
        from .validate import run_validation
        out = a.out or ("validation" if a.regime == "streaks" else "validation_dots")
        n = a.frames or (2500 if a.regime == "streaks" else 1500)
        rep = run_validation(out, n_frames=n, seed=a.seed, workers=a.workers, regime=a.regime)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0

    if a.cmd == "validate-depth":
        from .validate import run_depth_validation
        rep = run_depth_validation(a.out, n_frames=a.frames, blur_px_per_mm=a.blur_per_mm, workers=a.workers)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0


if __name__ == "__main__":
    sys.exit(main())
