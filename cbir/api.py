"""API web JSON + page de démo, sur ``http.server`` (stdlib seule).

Routes :
- ``GET  /``              page de démo (envoi d'image par glisser/choix) ;
- ``GET  /api/health``    ``{"status": "ok", "images": N}`` ;
- ``GET  /api/stats``     nombre d'images par classe ;
- ``GET  /api/images``    liste des identifiants/étiquettes indexés ;
- ``POST /api/query``     ``{"image_base64": "...", "k": 5, "metric": "..."}``
                          ou ``{"id": "<id indexé>", ...}`` ;
                          retourne le top-k (id, étiquette, distance, score).

L'image envoyée doit être un PNG ou un PPM/PGM encodé en base64 (les formats
lus par :mod:`cbir.image_io`). Aucune authentification : outil local de démo.
"""
from __future__ import annotations

import base64
import binascii
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .descriptors import extract_descriptors
from .image_io import decode_image
from .index import Index
from .metrics import METRICS

DEMO_HTML = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<title>CBIR — recherche d'images par le contenu</title>
<style>body{font-family:system-ui,sans-serif;max-width:44rem;margin:2rem auto;
padding:0 1rem}li{margin:.25rem 0}code{background:#eee;padding:.1rem .3rem}</style>
</head><body>
<h1>Recherche d'images par le contenu</h1>
<p>Choisissez une image d'exemple (PNG ou PPM/PGM) : le moteur la compare aux
images indexées (couleur, texture LBP/GLCM, contours, forme) et renvoie les
plus proches.</p>
<p><input type="file" id="file" accept=".png,.ppm,.pgm">
<label>Métrique <select id="metric">
<option>chi_square</option><option>intersection</option>
<option>euclidean</option><option>cosine</option></select></label>
<button id="go">Rechercher</button></p>
<ol id="results"></ol>
<script>
document.getElementById('go').onclick = async () => {
  const f = document.getElementById('file').files[0];
  const list = document.getElementById('results');
  if (!f) { list.innerHTML = '<li>Choisissez d\\'abord une image.</li>'; return; }
  const buf = new Uint8Array(await f.arrayBuffer());
  let bin = ''; buf.forEach(b => bin += String.fromCharCode(b));
  const res = await fetch('/api/query', {method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({image_base64: btoa(bin), k: 10,
      metric: document.getElementById('metric').value})});
  const data = await res.json();
  list.innerHTML = data.error ? '<li>Erreur : ' + data.error + '</li>'
    : data.results.map(r => '<li><code>' + r.id + '</code> — ' + r.label +
      ' (distance ' + r.distance.toFixed(4) + ')</li>').join('');
};
</script></body></html>"""


def make_handler(index: Index):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence les logs par requête
            pass

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = DEMO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/health":
                self._send_json({"status": "ok", "images": len(index)})
            elif self.path == "/api/stats":
                self._send_json({"images": len(index), "classes": index.labels(),
                                 "metrics": list(METRICS)})
            elif self.path == "/api/images":
                self._send_json({"images": [
                    {"id": e.id, "label": e.label} for e in index.entries]})
            else:
                self._send_json({"error": "route inconnue"}, 404)

        def do_POST(self) -> None:
            if self.path != "/api/query":
                self._send_json({"error": "route inconnue"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                k = int(payload.get("k", 10))
                metric = payload.get("metric", "chi_square")
                weights = payload.get("weights")
                exclude_id = None
                if "image_base64" in payload:
                    raw = base64.b64decode(payload["image_base64"], validate=True)
                    descriptors = extract_descriptors(decode_image(raw))
                elif "id" in payload:
                    entry = index.get(payload["id"])
                    descriptors, exclude_id = entry.descriptors, entry.id
                else:
                    raise ValueError("fournir 'image_base64' ou 'id'")
                results = index.search(descriptors, k=k, metric=metric,
                                       weights=weights, exclude_id=exclude_id)
                self._send_json({"metric": metric, "results": [
                    {"id": r.id, "label": r.label,
                     "distance": round(r.distance, 6),
                     "score": round(r.score, 6)} for r in results]})
            except (ValueError, KeyError, binascii.Error) as exc:
                self._send_json({"error": str(exc)}, 400)

    return Handler


def serve(index: Index, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(index))
    print(f"Démo CBIR sur http://{host}:{port}/  (Ctrl+C pour arrêter)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
