"""Настройки обработки. Значения по умолчанию подобраны под съёмку Basler acA720-520um
(кадр 720×300, светящиеся частицы на тёмном фоне, монетка слева).
Все параметры можно переопределить в YAML (см. config/example.yaml).
"""
from __future__ import annotations

import dataclasses as dc
import os
from typing import Any

import yaml


@dc.dataclass
class Camera:
    fps: float | None = None          # кадров в секунду; обязательно для скоростей
    exposure_s: float | None = None   # время экспозиции; None — оценить по трекам
    mm_per_px: float = 0.1288         # масштаб; по фото линейки 7.76 пикс/мм
    saturation: float = 250.0         # отсчёт, выше которого пиксель считается пересвеченным


@dc.dataclass
class Geometry:
    normal_deg: float = 0.0           # направление нормали к поверхности монетки на кадре:
                                      # 0 — вправо, 90 — вверх (против часовой на экране)
    roi: list[int] | None = None      # [x0, y0, x1, y1] — область анализа; None — весь кадр
    mask_bright: float = 25.0         # фон ярче этого (монетка, блики) исключается
    mask_dilate_px: int = 6           # насколько расширить маску яркого фона
    border_px: int = 2                # частицы, касающиеся края, помечаются как обрезанные


@dc.dataclass
class Background:
    half_window: int = 7              # кадров фона с каждой стороны
    stride: int = 2                   # шаг между кадрами фона
    update_every: int = 4             # пересчитывать фон раз в столько кадров


@dc.dataclass
class Detection:
    smooth_sigma_px: float = 1.5      # сглаживание перед порогом (подавляет шум)
    k_high: float = 6.0               # порог «зерна»: столько шумовых сигм
    k_low: float = 3.0                # порог «границы» (гистерезис)
    min_area_px: int = 12             # меньше — шум
    noise_floor: float = 0.7          # нижняя граница оценки шума, отсчёты
    min_peak: float = 3.0             # минимальная яркость пика над фоном, отсчёты
    rel_shape: float = 0.2            # форма и длина следа — по пикселям ярче этой доли пика
    split_levels: list[float] = dc.field(default_factory=lambda: [0.2, 0.35, 0.5])
    split_min_peak: float = 0.25      # ядро слипшегося следа должно быть не тусклее этой доли пика


@dc.dataclass
class Tracking:
    max_disp_px: float = 450.0        # максимальное смещение за кадр
    min_disp_px: float = 2.0          # неподвижные пятна — не частицы
    max_angle_from_normal_deg: float = 95.0
    axis_tol_deg: float = 30.0        # смещение должно идти вдоль следа (для вытянутых следов)
    elongated_aspect: float = 3.0     # след считается вытянутым при длине/ширине больше этого
    flux_ratio_max: float = 6.0       # во сколько раз может измениться полный сигнал
    ncc_min: float = 0.5              # минимальная нормированная корреляция для связи
    search_pad_px: int = 10           # запас окна поиска вокруг ожидаемого смещения
    template_pad_px: int = 4          # поля шаблона вокруг частицы
    kinematic_weight: float = 0.5     # не используется с версии 0.4 (оставлен для старых config.yaml)
    min_template_flux: float = 0.6    # доля сигнала частицы, которая должна остаться в шаблоне у края кадра
    # сборка треков (раздел 4 в docs/method.md)
    pos_tol_px: float = 4.0           # допуск на отклонение от предсказанного положения, пикс…
    pos_tol_rel: float = 0.25         # …или такая доля смещения за кадр, если она больше
    appearance_weight: float = 0.3    # вес несходства формы (1 − R) рядом с отклонением от предсказания
    miss_cost: float = 0.5            # цена «у частицы нет пары»: связь берётся, только если она дешевле
    pair_only_cost: float = 0.4       # цена связи, которую нечем проверить по третьему кадру
    lookahead_cost: float = 0.6       # надбавка, если кандидат не летит дальше со скоростью трека
    pair_only_min_ncc: float = 0.8    # такая связь допустима только при R не ниже этого и без соперников
    max_gap_frames: int = 6           # сколько кадров подряд частица может пропасть внутри трека
    merge_twins: bool = True          # склеивать куски одной частицы, разрезанной на два пятна


@dc.dataclass
class Analysis:
    use_single_frame: bool = True     # учитывать частицы, видные на одном кадре (скорость по длине следа)
    single_min_aspect: float = 2.5
    single_min_snr: float = 8.0
    min_duty_tracks: int = 15         # минимум треков для оценки доли экспозиции
    exclude_truncated: bool = True    # обрезанные краем следы не идут в оценку по следу
    min_extent_ratio: float = 0.8     # пара кадров годится для корреляции, если следы почти одной длины
    acceptance_correction: bool = True  # поправка на поле зрения (веса 1/A)
    max_weight: float = 10.0          # верхняя граница веса одной частицы


@dc.dataclass
class Plots:
    speed_max_m_s: float | None = None
    speed_cone_deg: float | None = 20.0   # скорости — по частицам в конусе ±угол от нормали (None — все)
    angle_bin_deg: float = 5.0
    rose_bin_deg: float = 10.0


@dc.dataclass
class Config:
    frames: str | list[str] = "data/raw"
    output: str = "results"
    workers: int = 0                  # 0 — по числу ядер
    chunk_frames: int = 1500
    camera: Camera = dc.field(default_factory=Camera)
    geometry: Geometry = dc.field(default_factory=Geometry)
    background: Background = dc.field(default_factory=Background)
    detection: Detection = dc.field(default_factory=Detection)
    tracking: Tracking = dc.field(default_factory=Tracking)
    analysis: Analysis = dc.field(default_factory=Analysis)
    plots: Plots = dc.field(default_factory=Plots)

    def to_dict(self) -> dict[str, Any]:
        return dc.asdict(self)


def _merge(obj, data: dict, path: str = ""):
    fields = {f.name: f for f in dc.fields(obj)}
    for k, v in (data or {}).items():
        if k not in fields:
            raise KeyError(f"неизвестный параметр «{path}{k}»")
        cur = getattr(obj, k)
        if dc.is_dataclass(cur):
            _merge(cur, v, f"{path}{k}.")
        else:
            setattr(obj, k, v)
    return obj


def load_config(path: str | None = None, **overrides) -> Config:
    cfg = Config()
    if path:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _merge(cfg, data)
        base = os.path.dirname(os.path.abspath(path))
        root = os.path.dirname(base) if os.path.basename(base) == "config" else base

        def fix(p):
            return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))
        cfg.frames = [fix(p) for p in cfg.frames] if isinstance(cfg.frames, list) else fix(cfg.frames)
        cfg.output = fix(cfg.output)
    _merge(cfg, overrides)
    return cfg
