"""Оформление графиков для диплома: белый фон, DejaVu Sans, тонкие оси.

Цвета рядов — первые два слота проверенной палитры (синий и оранжевый):
различимы при дальтонизме и в чёрно-белой печати по форме (столбики и линия).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from matplotlib.font_manager import FontProperties


@dataclass(frozen=True)
class Style:
    bg: str = "#ffffff"
    ink: str = "#0b0b0b"
    ink_dim: str = "#52514e"
    grid: str = "#e1e0d9"
    axis: str = "#c3c2b7"
    shade: str = "#e6e4dd"
    series: tuple = ("#2a78d6", "#eb6834")
    sequential: tuple = ("#ffffff", "#cde2fb", "#6da7ec", "#2a78d6", "#0d366b")
    note_size: int = 9
    label_font: FontProperties = field(default_factory=lambda: FontProperties(family="DejaVu Sans", size=11))
    tick_font: FontProperties = field(default_factory=lambda: FontProperties(family="DejaVu Sans", size=10))


STYLE = Style()


def ru_number(v: float, digits: int = 1) -> str:
    """Число с десятичной запятой."""
    return f"{v:.{digits}f}".replace(".", ",")
