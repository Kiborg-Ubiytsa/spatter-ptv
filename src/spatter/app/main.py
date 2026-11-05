"""Запуск приложения Spatter PTV.

    spatter-app             окно приложения (pywebview)
    spatter-app --browser   тот же интерфейс в браузере (если окно не открывается)

В окне интерфейс грузится из файлов web/, а Python отвечает через js_api pywebview.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import sys

from .backend import Api

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
TITLE = "Spatter PTV"


def icon_path() -> str | None:
    p = os.path.join(WEB_DIR, "img", "icon-256.png")
    return p if os.path.exists(p) else None


def run_window(api: Api, debug: bool = False) -> bool:
    try:
        import webview
    except ImportError:
        print("Нет пакета pywebview — открываю в браузере. Установить окно: pip install pywebview",
              file=sys.stderr)
        return False
    if sys.platform == "win32":
        # без WebView2 pywebview берёт старый движок Internet Explorer — интерфейс в нём не работает
        try:
            from webview.platforms.winforms import _is_chromium
            if not _is_chromium():
                print("Нет WebView2 — открываю в браузере.", file=sys.stderr)
                return False
        except Exception:
            pass
    window = webview.create_window(
        TITLE, url=os.path.join(WEB_DIR, "index.html"), js_api=api,
        width=1440, height=920, min_size=(1100, 720), background_color="#efe4cc", text_select=True)
    api._window = window
    try:
        webview.start(debug=debug, icon=icon_path(), private_mode=False,
                      storage_path=os.path.join(api._lib.cfg_dir, "webview"))
    except Exception as e:  # нет WebView2 / GTK / Qt
        print(f"Окно не открылось ({e}) — открываю в браузере.", file=sys.stderr)
        api._window = None
        return False
    return True


def main(argv=None):
    multiprocessing.freeze_support()
    p = argparse.ArgumentParser(prog="spatter-app", description="Приложение Spatter PTV")
    p.add_argument("--browser", action="store_true", help="открыть в браузере вместо окна")
    p.add_argument("--port", type=int, default=0, help="порт браузерного режима")
    p.add_argument("--no-open", action="store_true", help="не открывать браузер (для проверок)")
    p.add_argument("--debug", action="store_true", help="инструменты разработчика в окне")
    a = p.parse_args(argv)
    api = Api()
    if not a.browser and run_window(api, a.debug):
        return 0
    from .server import serve
    # без окна приложение живёт, пока открыта вкладка: через 5 минут тишины оно закрывается само
    serve(api, port=a.port, open_browser=not a.no_open, idle_exit=None if a.no_open else 300)
    return 0


if __name__ == "__main__":
    sys.exit(main())
