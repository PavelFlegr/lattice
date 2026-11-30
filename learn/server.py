#!/usr/bin/env python3
"""Interactive Lattice (.lats) Learning Studio local web server.

Zero external dependencies — uses only Python 3 stdlib and the local ./lattice binary.
Run: python3 learn/server.py [--port 8765] [--verify]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

LEARN_DIR = Path(__file__).resolve().parent
REPO_ROOT = LEARN_DIR.parent
LATTICE_BIN = REPO_ROOT / "lattice"
PROGRESS_FILE = LEARN_DIR / ".progress.json"
INDEX_HTML = LEARN_DIR / "index.html"

sys.path.insert(0, str(LEARN_DIR))
from curriculum import LESSONS, PLAYGROUND_STARTER  # noqa: E402

LESSONS_BY_ID = {l["id"]: l for l in LESSONS}


def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        try:
            return json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"completed": [], "saved": {}}


def save_progress(data: dict) -> None:
    tmp = PROGRESS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(PROGRESS_FILE)


def compile_and_run_lats(code: str, timeout_sec: float = 3.0) -> dict:
    if not LATTICE_BIN.exists():
        return {
            "compiled": False,
            "passed": False,
            "compile_ms": 0.0,
            "run_ms": 0.0,
            "stdout": "",
            "stderr": f"Lattice compiler not found at {LATTICE_BIN}. Run `make` in {REPO_ROOT} first.",
            "exit_code": -1,
        }

    with tempfile.TemporaryDirectory(prefix="lat_learn_") as td:
        src_path = os.path.join(td, "lesson.lats")
        bin_path = os.path.join(td, "lesson_bin")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(code)

        t0 = time.perf_counter()
        try:
            comp = subprocess.run(
                [str(LATTICE_BIN), "compile", src_path, "-o", bin_path],
                capture_output=True,
                text=True,
                timeout=10.0,
                cwd=str(REPO_ROOT),
            )
        except subprocess.TimeoutExpired:
            return {
                "compiled": False,
                "passed": False,
                "compile_ms": 10000.0,
                "run_ms": 0.0,
                "stdout": "",
                "stderr": "Compilation timed out (>10s).",
                "exit_code": -1,
            }
        compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if comp.returncode != 0:
            err_text = (comp.stderr or comp.stdout or "Compilation failed.").replace(src_path, "lesson.lats")
            return {
                "compiled": False,
                "passed": False,
                "compile_ms": compile_ms,
                "run_ms": 0.0,
                "stdout": comp.stdout.replace(src_path, "lesson.lats"),
                "stderr": err_text,
                "exit_code": comp.returncode,
            }

        t1 = time.perf_counter()
        try:
            run = subprocess.run(
                [bin_path],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            run_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            return {
                "compiled": True,
                "passed": run.returncode == 0,
                "compile_ms": compile_ms,
                "run_ms": run_ms,
                "compile_log": comp.stdout.strip().replace(src_path, "lesson.lats"),
                "stdout": run.stdout,
                "stderr": run.stderr,
                "exit_code": run.returncode,
            }
        except subprocess.TimeoutExpired:
            return {
                "compiled": True,
                "passed": False,
                "compile_ms": compile_ms,
                "run_ms": round(timeout_sec * 1000.0, 2),
                "compile_log": comp.stdout.strip().replace(src_path, "lesson.lats"),
                "stdout": "",
                "stderr": f"Execution timed out after {timeout_sec:.1f}s (check for an infinite loop in while!).",
                "exit_code": -1,
            }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Quiet request logging except errors
        pass

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = INDEX_HTML.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/lessons":
            prog = load_progress()
            completed = set(prog.get("completed", []))
            saved = prog.get("saved", {})
            items = []
            for l in LESSONS:
                items.append({
                    "id": l["id"],
                    "title": l["title"],
                    "track": l["track"],
                    "summary": l["summary"],
                    "concept": l["concept"],
                    "starter": l["starter"],
                    "code": saved.get(l["id"], l["starter"]),
                    "hints": l["hints"],
                    "completed": l["id"] in completed,
                })
            self._send_json({
                "lessons": items,
                "playground_code": saved.get("__playground__", PLAYGROUND_STARTER),
                "playground_starter": PLAYGROUND_STARTER,
            })
            return

        if parsed.path == "/api/solution":
            qs = parse_qs(parsed.query)
            lid = (qs.get("id") or [""])[0]
            lesson = LESSONS_BY_ID.get(lid)
            if not lesson:
                self._send_json({"error": "Unknown lesson"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json({"id": lid, "solution": lesson["solution"]})
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urlparse(self.path)
        body = self._read_json()

        if parsed.path == "/api/run":
            lid = body.get("id", "__playground__")
            code = body.get("code", "")
            res = compile_and_run_lats(code)
            prog = load_progress()
            prog.setdefault("saved", {})[lid] = code
            if lid in LESSONS_BY_ID and res["passed"]:
                comp_list = prog.setdefault("completed", [])
                if lid not in comp_list:
                    comp_list.append(lid)
            save_progress(prog)
            res["completed"] = prog.get("completed", [])
            self._send_json(res)
            return

        if parsed.path == "/api/save":
            lid = body.get("id", "__playground__")
            code = body.get("code", "")
            prog = load_progress()
            prog.setdefault("saved", {})[lid] = code
            save_progress(prog)
            self._send_json({"ok": True})
            return

        if parsed.path == "/api/reset":
            lid = body.get("id", "")
            prog = load_progress()
            prog.get("saved", {}).pop(lid, None)
            save_progress(prog)
            starter = PLAYGROUND_STARTER if lid == "__playground__" else LESSONS_BY_ID[lid]["starter"]
            self._send_json({"ok": True, "code": starter})
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def verify_all() -> int:
    failed = 0
    for l in LESSONS:
        res_sol = compile_and_run_lats(l["solution"])
        res_start = compile_and_run_lats(l["starter"])
        sol_ok = res_sol["compiled"] and res_sol["passed"]
        start_fails = not res_start["passed"]
        status = "PASS" if (sol_ok and start_fails) else "FAIL"
        print(
            f"[{status}] {l['id']:20s}  "
            f"sol={res_sol['compile_ms']:5.2f}ms/{'OK' if sol_ok else 'ERR'}  "
            f"starter={'fails-as-expected' if start_fails else 'UNEXPECTED-PASS'}"
        )
        if not sol_ok:
            print("  SOLUTION ERR:", res_sol["stderr"] or res_sol["stdout"])
            failed += 1
        if not start_fails:
            print("  STARTER SHOULD FAIL BUT PASSED!")
            failed += 1
    pg = compile_and_run_lats(PLAYGROUND_STARTER)
    if not (pg["compiled"] and pg["passed"]):
        print("[FAIL] playground starter:", pg["stderr"])
        failed += 1
    else:
        print(f"[PASS] {'playground':20s}  compile={pg['compile_ms']:5.2f}ms")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description="Lattice .lats Interactive Learning Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--verify", action="store_true", help="Verify all lessons and exit")
    args = parser.parse_args()

    if args.verify:
        sys.exit(verify_all())

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Lattice .lats Learning Studio running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
