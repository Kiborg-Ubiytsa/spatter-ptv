"""Иконка приложения Spatter PTV: пиксельная плитка в цветах «Репетиции» лупера.

Плитка — грань panel со ступенчатыми углами, рамка frame и уступ well-ledge снизу.
Знак: луч лазера сверху бьёт в монетку, из ванны расплава разлетаются частицы и
оставляют треки — те самые следы, которые видит скоростная камера.

Рисуется в двух сетках: 32×32 (крупные размеры, целое увеличение) и 16×16
(мелкие размеры: упрощённый знак). Сглаживания нет нигде.

    python tools/make_icon.py            → src/spatter/app/web/img/*, packaging/icon.{ico,icns,png}
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

PAL = {
    ".": None,
    "P": "#faf3e3",   # panel — грань плитки
    "F": "#857058",   # frame — рамка
    "L": "#b9a782",   # well-ledge — уступ снизу
    "W": "#e3d5b7",   # well — тень под монеткой
    "B": "#7a4e00",   # brass — монетка и капли
    "D": "#3f2800",   # brass-ledge — бок монетки
    "V": "#a8221a",   # velvet — лазер и ванна расплава
    "O": "#fff4ee",   # on-velvet — сердцевина луча
    "K": "#b09872",   # brick — треки капель
}

TILE32 = [
    "................................",
    "...FFFFFFFFFFFFFFFFFFFFFFFFFF...",
    "..FPPPPPPPPPPPPPPPPPPPPPPPPPPF..",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    ".FPPPPPPPPPPPPPPPPPPPPPPPPPPPPF.",
    "..FPPPPPPPPPPPPPPPPPPPPPPPPPPF..",
    "..FFFFFFFFFFFFFFFFFFFFFFFFFFFF..",
    "..LLLLLLLLLLLLLLLLLLLLLLLLLLLL..",
    "...LLLLLLLLLLLLLLLLLLLLLLLLLL...",
    "................................",
]

# знак поверх плитки (32×32): луч и монетка нарисованы вручную, капли — функцией drops()
MARK32_BASE = [
    "................................",
    "................................",
    "................................",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "...............VV...............",
    "..............VVVV..............",
    "..........BBBBVVVVBBBB..........",
    "........BBBBBVVVVVVBBBBB........",
    ".......BBBBBBBVVVVBBBBBBB.......",
    ".......DBBBBBBBBBBBBBBBBD.......",
    ".......DDDBBBBBBBBBBBBDDD.......",
    "........DDDDDDDDDDDDDDDD........",
    ".........WWWWWWWWWWWWWW.........",
    "................................",
    "................................",
    "................................",
    "................................",
    "................................",
]

# капли: (угол от вертикали, °; начало трека; конец трека = голова; размер головы)
DROPS32 = [(-62, 6.5, 12.5, 2), (-33, 8.0, 15.0, 2), (-14, 13.0, 16.0, 1), (21, 6.0, 11.0, 2),
           (40, 10.0, 15.5, 2), (70, 7.0, 11.5, 1)]
DROPS16 = [(-55, 3.5, 6.5, 1), (-25, 4.0, 7.5, 1), (25, 3.5, 6.0, 1), (55, 4.0, 7.0, 1)]


def drops(base: list[str], origin: tuple[float, float], spec) -> list[str]:
    """Дорисовывает к знаку капли: короткий трек цветом brick, голова латунью.

    Так выглядит капля на кадре скоростной камеры: за время экспозиции она
    оставляет отрезок, и ярче всего его передний конец.
    """
    g = [list(r) for r in base]
    n = len(g)
    ox, oy = origin

    def put(x, y, c, over=("."),):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < n and 0 <= yi < n and g[yi][xi] in over:
            g[yi][xi] = c

    for ang, r0, r1, head in spec:
        sx, sy = np.sin(np.radians(ang)), -np.cos(np.radians(ang))
        steps = int((r1 - r0) * 3) + 1
        for t in np.linspace(r0, r1 - 1.0, steps):
            put(ox + sx * t, oy + sy * t, "K")
        hx, hy = ox + sx * r1, oy + sy * r1
        put(hx, hy, "B", over=(".", "K"))
        if head == 2:
            ix, iy = int(round(hx)), int(round(hy))
            dx = 1 if sx >= 0 else -1
            for x, y in ((ix + dx, iy), (ix, iy - 1), (ix + dx, iy - 1)):
                put(x, y, "B", over=(".", "K"))
    return ["".join(r) for r in g]


TILE16 = [
    "................",
    ".FFFFFFFFFFFFFF.",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    "FPPPPPPPPPPPPPPF",
    ".FFFFFFFFFFFFFF.",
    ".LLLLLLLLLLLLLL.",
    "................",
]

MARK16_BASE = [
    "................",
    "................",
    ".......VV.......",
    ".......VV.......",
    ".......VV.......",
    ".......VV.......",
    ".......VV.......",
    ".......VV.......",
    "......VVVV......",
    "....BBBVVBBB....",
    "...BBBVVVVBBB...",
    "...DBBBBBBBBD...",
    "....DDDDDDDD....",
    "................",
    "................",
    "................",
]

MARK32 = drops(MARK32_BASE, (15.5, 20.0), DROPS32)
MARK16 = drops(MARK16_BASE, (7.5, 9.5), DROPS16)


def _rgba(h: str | None):
    if h is None:
        return (0, 0, 0, 0)
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)) + (255,)


def render(tile: list[str], mark: list[str]) -> np.ndarray:
    n = len(tile)
    assert all(len(r) == n for r in tile + mark), "сетка должна быть квадратной"
    a = np.zeros((n, n, 4), np.uint8)
    for y in range(n):
        for x in range(n):
            c = mark[y][x] if mark[y][x] != "." else tile[y][x]
            a[y, x] = _rgba(PAL[c])
    return a


def scaled(a: np.ndarray, k: int) -> Image.Image:
    return Image.fromarray(np.kron(a, np.ones((k, k, 1), np.uint8)), "RGBA")


def icon_for(size: int) -> Image.Image:
    """Целое увеличение одной из сеток; сетку 16 берём для мелких размеров."""
    big, small = render(TILE32, MARK32), render(TILE16, MARK16)
    if size % 32 == 0 and size >= 32:
        return scaled(big, size // 32)
    if size % 16 == 0:
        return scaled(small, size // 16)
    k = max(size // 16, 1)            # 24, 40 … — меньшая сетка с полями
    im = scaled(small, k)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    web = os.path.join(root, "src", "spatter", "app", "web", "img")
    pkg = os.path.join(root, "packaging")
    os.makedirs(web, exist_ok=True)
    os.makedirs(pkg, exist_ok=True)
    for s in (16, 32, 64, 128, 256, 512):
        icon_for(s).save(os.path.join(web, f"icon-{s}.png"))
    icon_for(1024).save(os.path.join(pkg, "icon.png"))
    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    imgs = [icon_for(s) for s in ico_sizes]
    imgs[-1].save(os.path.join(pkg, "icon.ico"), sizes=[(s, s) for s in ico_sizes], append_images=imgs[:-1])
    icon_for(1024).save(os.path.join(pkg, "icon.icns"))
    print("иконки:", web, pkg)


if __name__ == "__main__":
    main()
