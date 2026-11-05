"""Точка входа собранного приложения (PyInstaller).

freeze_support() — первым делом: обработка запускает дочерние процессы, и в собранном
приложении каждый из них стартует через этот же файл. В оконной сборке Windows у
программы нет консоли (sys.stdout = None), поэтому вывод уходит в журнал spatter.log
в папке настроек — туда же попадают ошибки, если что-то пойдёт не так.
"""
import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.stdout is None or sys.stderr is None:
        from spatter.app.library import config_dir
        os.makedirs(config_dir(), exist_ok=True)
        log = open(os.path.join(config_dir(), "spatter.log"), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    from spatter.app.main import main
    sys.exit(main())
