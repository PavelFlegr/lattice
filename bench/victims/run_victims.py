#!/usr/bin/env python3
"""Unified benchmark & verification harness for the Lattice Victim Suite."""

import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VICTIMS_DIR = os.path.dirname(os.path.abspath(__file__))
LATTICE = os.path.join(ROOT, "lattice")

VICTIMS = [
    ("01_lz4",            "LZ4 Compress+Decompress (4 MiB x20)",     "cpu", 0.0),
    ("02_qoi",            "QOI RGBA Encode+Decode (1024^2 x20)",     "cpu", 0.0),
    ("03_json",           "JSON Scanner+Parser (3.5 MiB x20)",       "cpu", 0.0),
    ("04_duckdb_tpch",    "Mini-DuckDB TPC-H Q6 (10M rows x20)",     "avx2", 0.005),
    ("05_redis_kv",       "SwissTable + RESP2 KV (5M ops)",          "cpu", 0.0),
    ("06_ripgrep",        "SWAR Literal Search (640 MiB)",           "cpu", 0.0),
    ("07_bvh_pathtracer", "2-Level BVH Ray Tracer (512^2 x10)",      "cpu+gpu", 0.001),
    ("08a_llm_layer",     "Transformer Block (@gpu fn TC BF16)",     "gpu", 0.005),
    ("08b_3dgs_raster",   "3D Gaussian Splatting (@gpu fn 512^2)",   "gpu", 0.001),
]


def parse_result(line: str) -> dict:
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def run_once(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return parse_result(line)
    raise RuntimeError(f"No RESULT line from {cmd}: {p.stdout}\n{p.stderr}")


def main():
    runs = 3
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        runs = int(sys.argv[1])

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, desc, kind, tol in VICTIMS:
            lat_src = os.path.join(VICTIMS_DIR, f"{name}.lats")
            c_src = os.path.join(VICTIMS_DIR, f"{name}.c")
            lat_bin = os.path.join(tmp, f"{name}_lat")
            c_bin = os.path.join(tmp, f"{name}_c")

            t0 = time.perf_counter()
            subprocess.run([LATTICE, "compile", lat_src, "-o", lat_bin],
                           capture_output=True, text=True, check=True)
            lat_c_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            subprocess.run(["clang", "-O3", "-march=native", c_src, "-o", c_bin, "-lm"],
                           capture_output=True, text=True, check=True)
            c_c_ms = (time.perf_counter() - t0) * 1000.0

            lat_times, c_times, gpu_times = [], [], []
            lat_chk = c_chk = 0
            for _ in range(runs):
                r_lat = run_once([lat_bin])
                r_c = run_once([c_bin])
                lat_times.append(int(r_lat["us"]))
                c_times.append(int(r_c["us"]))
                if "gpu_us" in r_lat:
                    gpu_times.append(int(r_lat["gpu_us"]))
                lat_chk = int(r_lat["checksum"])
                c_chk = int(r_c["checksum"])

            if tol == 0.0:
                if lat_chk != c_chk:
                    raise RuntimeError(f"CHECKSUM MISMATCH on {name}: lat={lat_chk} vs c={c_chk}")
            else:
                rel = abs(lat_chk - c_chk) / max(1, abs(c_chk))
                if rel > tol:
                    raise RuntimeError(f"CHECKSUM DRIFT on {name}: lat={lat_chk} vs c={c_chk} ({rel:.4%})")

            lat_ms = statistics.median(lat_times) / 1000.0
            c_ms = statistics.median(c_times) / 1000.0
            gpu_ms = statistics.median(gpu_times) / 1000.0 if gpu_times else None
            rows.append((name, desc, kind, lat_ms, c_ms, gpu_ms, lat_c_ms, c_c_ms))

    print(f"{'Victim':<18} {'Mode':<7} {'Lattice':>10} {'Clang -O3':>10} {'Ratio':>9} {'Compile(Lat/C)':>16}")
    print("-" * 76)
    for name, desc, kind, lat_ms, c_ms, gpu_ms, lat_c_ms, c_c_ms in rows:
        ratio = lat_ms / c_ms
        r_str = f"{ratio:.2f}x" if ratio >= 0.01 else f"{1.0/ratio:.0f}x faster"
        print(f"{name:<18} {kind:<7} {lat_ms:8.2f}ms {c_ms:8.2f}ms {r_str:>9} {lat_c_ms:6.1f}/{c_c_ms:5.1f} ms")
        if gpu_ms is not None:
            sp = c_ms / gpu_ms
            print(f"{'  └─ @gpu fn':<18} {'gpu':<7} {gpu_ms:8.3f}ms {c_ms:8.2f}ms {f'{sp:.0f}x faster':>9}")


if __name__ == "__main__":
    main()
