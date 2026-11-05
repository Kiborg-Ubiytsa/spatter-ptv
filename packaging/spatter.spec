# -*- mode: python ; coding: utf-8 -*-
# Сборка приложения Spatter PTV:  pyinstaller packaging/spatter.spec --noconfirm
# Результат: dist/Spatter/ (Windows, Linux) или dist/Spatter.app (macOS).
import os
import sys

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
SRC = os.path.join(ROOT, "src")
PKG = os.path.join(ROOT, "packaging")

# номер версии — из пакета, чтобы «О программе» в macOS не отставал от релиза
with open(os.path.join(SRC, "spatter", "__init__.py"), encoding="utf-8") as fh:
    VERSION = next(l.split("=")[1].strip().strip('"\'') for l in fh if l.startswith("__version__"))

if sys.platform == "win32":
    ICON = os.path.join(PKG, "icon.ico")
elif sys.platform == "darwin":
    ICON = os.path.join(PKG, "icon.icns")
else:
    ICON = os.path.join(PKG, "icon.png")

hidden = collect_submodules("spatter") + [
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_pdf",      # графики сохраняются и в PDF
]
try:
    hidden += collect_submodules("webview")
except Exception:
    pass

a = Analysis(
    [os.path.join(PKG, "launcher.py")],
    pathex=[SRC],
    datas=[(os.path.join(SRC, "spatter", "app", "web"), os.path.join("spatter", "app", "web"))],
    hiddenimports=hidden,
    excludes=["tkinter", "IPython", "jupyter", "notebook", "pytest", "sphinx"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Spatter",
    console=False,
    icon=ICON,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Spatter", upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Spatter.app",
        icon=ICON,
        bundle_identifier="io.github.kiborg-ubiytsa.spatter",
        info_plist={
            "CFBundleDisplayName": "Spatter PTV",
            "CFBundleName": "Spatter PTV",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSApplicationCategoryType": "public.app-category.education",
        },
    )
