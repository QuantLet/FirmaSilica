"""Serves the open copy of the Firma Silica simulator from this folder, on this computer only, and prints its address.
The page index.html reads the stored aggregates in data/: one file per revenue ceiling, with the measures computed in advance.
usage: python FS_Simulator.py [port, default 8000]
       python FS_Simulator.py check      lists the stored measures and stops"""
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
grid = sorted((HERE / "data").glob("c*.json"), key=lambda p: int(p.stem[1:]))
n = sum(len(json.load(open(p))) for p in grid)
print(f"{n} stored measures; revenue ceilings from {grid[0].stem[1:]} to {grid[-1].stem[1:]} EUR in {len(grid)} files")
if sys.argv[1:] == ["check"]:
    sys.exit(0)
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
print(f"open http://127.0.0.1:{port}/ in a browser; stop with Ctrl+C")
ThreadingHTTPServer(("127.0.0.1", port), partial(SimpleHTTPRequestHandler, directory=str(HERE))).serve_forever()
