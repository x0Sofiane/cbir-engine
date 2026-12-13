import base64
import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from cbir.api import make_handler
from cbir.cli import main
from cbir.image_io import Image, encode_png
from cbir.index import Index


class TestCLI(unittest.TestCase):
    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = str(Path(tmp) / "dataset")
            idx = str(Path(tmp) / "index.json")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["generate-dataset", "--output", ds,
                                       "--per-class", "6", "--size", "48"]), 0)
                self.assertEqual(main(["index", "--input", ds,
                                       "--output", idx]), 0)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(
                    ["query", "--index", idx, "--id",
                     "red_circles/red_circles_000.ppm", "--k", "5", "--json"]), 0)
            results = json.loads(out.getvalue())
            self.assertEqual(len(results), 5)
            self.assertIn("distance", results[0])
            # La classe de la requête doit dominer le top-5.
            labels = [r["label"] for r in results]
            self.assertGreaterEqual(labels.count("red_circles"), 3)

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["benchmark", "--dataset", ds]), 0)
            self.assertIn("MAP", out.getvalue())

    def test_query_missing_index_returns_error(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["query", "--index", "/nonexistent.json",
                                   "--id", "x"]), 1)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index = Index()
        index.add_image(Image.solid(16, 16, (220, 30, 30)), "rouge1", label="rouge")
        index.add_image(Image.solid(16, 16, (30, 30, 220)), "bleu1", label="bleu")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(index))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}{path}", timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")

    def test_health_and_demo(self):
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok", "images": 2})
        status, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("Recherche d'images", body)

    def test_query_by_uploaded_image(self):
        payload = json.dumps({
            "image_base64": base64.b64encode(
                encode_png(Image.solid(16, 16, (215, 35, 35)))).decode(),
            "k": 1, "metric": "euclidean"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/query", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
        self.assertEqual(data["results"][0]["id"], "rouge1")

    def test_query_by_id_excludes_self(self):
        payload = json.dumps({"id": "rouge1", "k": 5}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/query", data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
        self.assertEqual([r["id"] for r in data["results"]], ["bleu1"])

    def test_bad_request(self):
        payload = json.dumps({"image_base64": "!!!pas-du-base64!!!"}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/query", data=payload,
            headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
