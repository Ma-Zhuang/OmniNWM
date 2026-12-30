"""Serve Drive Studio and two recorded scenes on localhost."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "demo"
FILES = {
    "/": ("index.html", "text/html"),
    "/studio.css": ("studio.css", "text/css"),
    "/field.js": ("field.js", "text/javascript"),
    "/studio.js": ("studio.js", "text/javascript"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
}


def read_scene(path):
    # Keep the archives intact. One request transfers the map and its timeline.
    with ZipFile(path) as archive:
        field = archive.read("map.json")
        count = len(json.loads(field)["rows"])
        frames = b",".join(archive.read(f"{i}.json") for i in range(count))
    return b'{"map":' + field + b',"frames":[' + frames + b"]}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path in FILES:
            filename, content_type = FILES[path]
            data = (ROOT / filename).read_bytes()
        elif path in self.server.scenes:
            data = self.server.scenes[path]
            content_type = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8084)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.scenes = {
            f"/scenes/{scene}.json": read_scene(ROOT / "scenes" / f"{scene}.zip")
            for scene in ("0795", "1066")
        }
        print(f"Drive Studio  http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
