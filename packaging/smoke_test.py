"""Проверка собранного приложения: запускает его в браузерном режиме и спрашивает state().

    python packaging/smoke_test.py dist/Spatter/Spatter        (Linux)
    python packaging/smoke_test.py dist/Spatter/Spatter.exe    (Windows)
    python packaging/smoke_test.py dist/Spatter.app/Contents/MacOS/Spatter
    … <exe> <zip или папка с кадрами>   — ещё и обработать запись (проверка дочерних процессов)
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


def call(url, key, name, *args):
    req = urllib.request.Request(url + "api/" + name, data=json.dumps(args).encode(), method="POST",
                                 headers={"X-Spatter-Key": key, "Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    assert r["ok"], r
    return r["data"]


def wait(url, key, job_id, timeout=900):
    for _ in range(timeout):
        j = [x for x in call(url, key, "poll") if x["id"] == job_id][0]
        if j["state"] != "running":
            return j
        time.sleep(1)
    raise AssertionError("задача не закончилась")


def process(url, key, source):
    """Полная обработка записи внутри собранного приложения (проверяет дочерние процессы)."""
    ds = call(url, key, "add_source", source)[0]
    job = call(url, key, "start_processing", ds["id"], {"fps": 525, "mm_per_px": 0.1288})
    j = wait(url, key, job["id"])
    assert j["state"] == "done", j
    run = j["result"]["run"]
    res = call(url, key, "run_results", run)
    assert set(res["figures"]) >= {"stack", "speed", "angle", "rose", "size"}, res["figures"].keys()
    st = call(url, key, "stack_data", run)
    blur = sorted(b for b in st["particles"]["blur"] if b is not None)
    j = wait(url, key, call(url, key, "apply_selection", run, blur[len(blur) // 2])["id"])
    assert j["state"] == "done", j
    print("ok: обработка в собранном приложении:", res["summary"]["particles"], "частиц, резких",
          j["result"]["kept"])


def main(exe: str) -> int:
    port = 8766
    home = tempfile.mkdtemp(prefix="spatter-smoke-")
    env = dict(os.environ, SPATTER_HOME=home)
    p = subprocess.Popen([exe, "--browser", "--no-open", "--port", str(port)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/"
    try:
        html = None
        for _ in range(180):
            if p.poll() is not None:
                print(p.stdout.read().decode(errors="replace"))
                print("приложение завершилось раньше времени")
                return 1
            try:
                html = urllib.request.urlopen(url, timeout=2).read().decode()
                break
            except OSError:
                time.sleep(1)
        if html is None:
            print("приложение не ответило за 3 минуты")
            return 1
        key = re.search(r'name="bridge-key" content="([^"]+)"', html).group(1)
        req = urllib.request.Request(url + "api/state", data=b"[]", method="POST",
                                     headers={"X-Spatter-Key": key, "Content-Type": "application/json"})
        state = json.loads(urllib.request.urlopen(req, timeout=10).read())
        assert state["ok"], state
        for f in ("app.css", "app.js", "fonts/PressStart2P-Regular.ttf", "img/icon-64.png"):
            assert urllib.request.urlopen(url + f, timeout=5).status == 200, f
        print("ok: версия", state["data"]["version"])
        if len(sys.argv) > 2:
            process(url, key, sys.argv[2])
        return 0
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
