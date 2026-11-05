"""Проверки приложения: полный путь «zip с кадрами → просмотр → обработка → наложение →
отбор по резкости → графики» через API окна и защищённый ключом браузерный режим."""
import json
import os
import tempfile
import time
import unittest
import zipfile

from spatter.synth import generate


def make_zip(raw: str, zp: str, inner: str):
    """Кадры в архив, как его делает проводник macOS: с папкой внутри и мусором __MACOSX."""
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(os.listdir(raw)):
            if n.endswith(".bmp"):
                z.write(os.path.join(raw, n), f"{inner}/{n}")
                z.writestr(f"__MACOSX/{inner}/._{n}", b"\x00\x05\x16\x07")
        z.writestr(f"{inner}/.DS_Store", b"")


class TestAppFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        d = cls.tmp.name
        raw = os.path.join(d, "raw")
        cls.truth = generate(raw, n_frames=320, seed=5, rate_per_frame=0.15, birth_spread_px=30)
        cls.zip = os.path.join(d, "съёмка 21.10.zip")
        make_zip(raw, cls.zip, "2026-10-21/rec1")
        cls.raw = raw
        os.environ["SPATTER_HOME"] = os.path.join(d, "home")
        from spatter.app.backend import Api
        cls.api = Api()
        cls.api.save_settings({"workers": 1})

    @classmethod
    def tearDownClass(cls):
        from spatter.io import close_archives
        close_archives()
        os.environ.pop("SPATTER_HOME", None)
        cls.tmp.cleanup()

    def wait(self, job_id, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            jobs = {j["id"]: j for j in self.api.poll()["data"]}
            j = jobs[job_id]
            if j["state"] != "running":
                return j
            time.sleep(0.2)
        self.fail("задача не закончилась")

    def test_full_flow(self):
        a = self.api
        added = a.add_source(self.zip)
        self.assertTrue(added["ok"], added)
        self.assertEqual(len(added["data"]), 1)
        ds = added["data"][0]
        self.assertEqual(ds["frames"], 320)
        self.assertEqual(ds["inner"], "2026-10-21/rec1")
        self.assertEqual(ds["status"], "ready")
        again = a.add_source(self.zip)["data"]                     # повторно — тот же набор
        self.assertEqual(again[0]["id"], ds["id"])
        self.assertEqual(len(a.state()["data"]["datasets"]), 1)

        info = a.dataset_info(ds["id"])["data"]
        self.assertEqual((info["frames"], info["first"], info["last"], info["gaps"]), (320, 5000, 5319, 0))

        busy = a.find_busy_frame(ds["id"], {})["data"]
        pv = a.preview(ds["id"], {}, busy["index"])
        self.assertTrue(pv["ok"], pv)
        self.assertTrue(pv["data"]["image"].startswith("data:image/png;base64,"))
        self.assertGreater(sum(pv["data"]["detections"]), 0)

        self.assertFalse(a.start_processing(ds["id"], {"fps": "abc"})["ok"])
        self.assertIn("частоту", a.start_processing(ds["id"], {})["error"])

        params = {"fps": 525, "mm_per_px": 0.1288, "normal_deg": 0}
        job = a.start_processing(ds["id"], params)["data"]
        j = self.wait(job["id"])
        self.assertEqual(j["state"], "done", j)
        run = j["result"]["run"]
        self.assertEqual(a.state()["data"]["datasets"][0]["params"]["fps"], 525)   # параметры запомнились

        res = a.run_results(run)["data"]
        self.assertGreater(res["summary"]["particles"], 20)
        self.assertEqual(set(res["figures"]), {"stack", "speed", "angle", "rose", "size", "visibility"})
        self.assertEqual(res["kept"]["n"], res["summary"]["particles"])
        self.assertEqual(res["dataset"]["source"], self.zip + "|2026-10-21/rec1")
        for f in ("config.yaml", "stack.png", "stack_max.npy", "figures/speed.pdf", "figures/stack.pdf"):
            self.assertTrue(os.path.exists(os.path.join(run, f)), f)

        st = a.stack_data(run)["data"]
        self.assertEqual((st["width"], st["height"]), (720, 300))
        n = len(st["particles"]["blur"])
        self.assertEqual(n, res["summary"]["particles"])
        self.assertTrue(all(len(p) == n for p in st["particles"].values() if p))
        self.assertGreaterEqual(len(st["segs"]), n)
        self.assertTrue(all(0 <= s[0] < n for s in st["segs"]))
        # траектории: по списку точек на каждую частицу, у частиц с треком — минимум две точки
        self.assertEqual(len(st["tracks"]), n)
        self.assertTrue(all(len(t) % 2 == 0 for t in st["tracks"]))
        self.assertGreater(sum(len(t) >= 4 for t in st["tracks"]), n // 2)

        blur = sorted(b for b in st["particles"]["blur"] if b is not None)
        t = blur[len(blur) // 2]
        job = a.apply_selection(run, t)["data"]
        j = self.wait(job["id"])
        self.assertEqual(j["state"], "done", j)
        self.assertEqual(j["result"]["kept"], sum(1 for b in blur if b <= t))
        res2 = a.run_results(run)["data"]
        self.assertEqual(res2["selection"]["max_blur_px"], t)
        self.assertEqual(res2["kept"]["n"], j["result"]["kept"])
        runs = a.runs(None)["data"]
        self.assertEqual((runs[0]["path"], runs[0]["max_blur_px"]), (run, t))

        bad = a.apply_selection(run, 0.01)["data"]                     # слишком строго — понятная ошибка
        j = self.wait(bad["id"])
        self.assertEqual(j["state"], "error")
        self.assertIn("не осталось", j["error"])

        j = self.wait(a.apply_selection(run, None)["data"]["id"])     # снять отбор (источник прежний)
        self.assertEqual(j["result"]["kept"], j["result"]["total"])

        # источник: в окне — те же частицы, что в графиках; область запоминается для набора
        self.assertIn("x0", st["particles"])
        j = self.wait(a.apply_selection(run, None, [20, 90, 60, 210])["data"]["id"])
        self.assertEqual(j["state"], "done", j)
        self.assertEqual(j["result"]["source"], [20.0, 90.0, 60.0, 210.0])
        self.assertGreater(j["result"]["kept"], 0.8 * j["result"]["total"])
        self.assertEqual(a.dataset_info(ds["id"])["data"]["src_rect"], [20.0, 90.0, 60.0, 210.0])
        self.assertEqual(a.run_results(run)["data"]["selection"]["source"], [20.0, 90.0, 60.0, 210.0])
        self.assertFalse(a.apply_selection(run, None, [1, 2, 3])["ok"])          # не четыре числа
        j = self.wait(a.apply_selection(run, None, None)["data"]["id"])          # весь кадр
        self.assertEqual(j["result"]["kept"], j["result"]["total"])

    def test_folder_and_cancel(self):
        a = self.api
        ds = a.add_source(self.raw)["data"][0]
        self.assertEqual((ds["kind"], ds["frames"]), ("folder", 320))
        job = a.start_processing(ds["id"], {"fps": 525})["data"]
        a.cancel(job["id"])
        j = self.wait(job["id"])
        self.assertIn(j["state"], ("cancelled", "done"))
        self.assertTrue(a.remove_dataset(ds["id"])["ok"])
        self.assertTrue(os.path.isdir(self.raw))                       # файлы не тронуты

    def test_errors_are_messages(self):
        a = self.api
        r = a.add_source("/нет/такой/папки")
        self.assertFalse(r["ok"])
        self.assertIn("нет", r["error"])
        txt = os.path.join(self.tmp.name, "note.txt")
        with open(txt, "w") as f:
            f.write("x")
        self.assertIn("не zip", a.add_source(txt)["error"])
        broken = os.path.join(self.tmp.name, "broken.zip")
        with open(broken, "wb") as f:
            f.write(b"PK\x03\x04 not really")
        self.assertIn("повреждён", a.add_source(broken)["error"])
        self.assertFalse(a.stack_data("/нет/такого/запуска")["ok"])

    def test_zip_with_two_recordings(self):
        d = os.path.join(self.tmp.name, "two")
        os.makedirs(d, exist_ok=True)
        zp = os.path.join(d, "two.zip")
        names = sorted(n for n in os.listdir(self.raw) if n.endswith(".bmp"))[:6]
        with zipfile.ZipFile(zp, "w") as z:
            for n in names:
                z.write(os.path.join(self.raw, n), "a/" + n)
                z.write(os.path.join(self.raw, n), "b/" + n)
        added = self.api.add_source(zp)["data"]
        self.assertEqual(sorted(x["inner"] for x in added), ["a", "b"])
        self.assertEqual({x["frames"] for x in added}, {6})
        self.assertEqual(len({x["id"] for x in added}), 2)


class TestBrowserServer(unittest.TestCase):
    def test_key_required(self):
        import threading
        import urllib.error
        import urllib.request
        from spatter.app.backend import Api
        from spatter.app.server import make_server
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            os.environ["SPATTER_HOME"] = d
            try:
                srv, key = make_server(Api())
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                html = urllib.request.urlopen(url + "/").read().decode()
                self.assertIn(key, html)
                req = urllib.request.Request(url + "/api/state", data=b"[]", method="POST")
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(req)
                req = urllib.request.Request(url + "/api/state", data=b"[]", method="POST",
                                             headers={"X-Spatter-Key": key, "Content-Type": "application/json"})
                self.assertTrue(json.loads(urllib.request.urlopen(req).read())["ok"])
                self.assertEqual(urllib.request.urlopen(url + "/fonts/PressStart2P-Regular.ttf").status, 200)
                # интерфейс грузится с меткой времени, чтобы окно не брало его из кэша прошлой версии
                self.assertIn("app.js' + window.SPATTER_BUST", html)
                self.assertIn("app.css' + window.SPATTER_BUST", html)
                for f in ("app.js?t=123", "app.css?t=123"):
                    self.assertEqual(urllib.request.urlopen(url + "/" + f).status, 200)
                srv.shutdown()
                srv.server_close()
            finally:
                os.environ.pop("SPATTER_HOME", None)


class TestUiCache(unittest.TestCase):
    def test_marker_written_once(self):
        from spatter import __version__
        from spatter.app.main import clear_stale_web_cache
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            clear_stale_web_cache(d)
            with open(os.path.join(d, "ui_version"), encoding="utf-8") as f:
                self.assertEqual(f.read(), __version__)
            self.assertFalse(clear_stale_web_cache(d))          # та же версия — кэш не трогаем


if __name__ == "__main__":
    unittest.main()
