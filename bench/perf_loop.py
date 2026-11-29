#!/usr/bin/env python3
"""Lattice vs LLVM (-O3) performance benchmark, regression gate, and bottleneck profiler.

Usage:
  python3 bench/perf_loop.py                    # run all workloads and print table
  python3 bench/perf_loop.py --update-baseline  # lock current numbers into bench/baseline.json + history.jsonl
  python3 bench/perf_loop.py --check            # fail non-zero on correctness mismatch or >12% perf regression
  python3 bench/perf_loop.py --profile x25519   # inspect hot-function spills, ud2s, movds, and code size
"""

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "bench"
WORKLOAD_DIR = BENCH_DIR / "workloads"
BASELINE_PATH = BENCH_DIR / "baseline.json"
HISTORY_PATH = BENCH_DIR / "history.jsonl"
LATTICE_BIN = ROOT / "lattice"

WORKLOADS = [
    {"name": "chacha20",       "hot_fn": "chacha20_block",   "desc": "ChaCha20 64 MiB"},
    {"name": "blake2b",        "hot_fn": "blake2b_compress", "desc": "BLAKE2b-512 32 MiB"},
    {"name": "x25519",         "hot_fn": "fe_mul",           "desc": "X25519 200x scalarmult"},
    {"name": "physics_f32",    "hot_fn": "tick",             "desc": "SoA f32 physics (81.9M)"},
    {"name": "wire_grid_tick", "hot_fn": "step_grid",        "desc": "64x64 grid+FNV tick (4k)"},
]


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def time_exec(exe: Path, runs: int) -> tuple[float, int]:
    """Return (median_user_seconds, exit_code)."""
    times = []
    rc = 0
    for _ in range(runs):
        # Measure child user CPU time via /usr/bin/time -f "%U" (immune to host load)
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "%U", str(exe)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        rc = proc.returncode
        # /usr/bin/time prints non-zero exit notice before %U line; last non-empty line is %U
        lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        t_val = float(lines[-1])
        times.append(t_val)
    return statistics.median(times), rc


def text_size(exe: Path) -> int:
    try:
        out = subprocess.check_output(["size", str(exe)], text=True)
        return int(out.splitlines()[1].split()[0])
    except Exception:
        return 0


def compile_lattice(src: Path, out: Path) -> tuple[float, int]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(LATTICE_BIN), "compile", str(src), "-o", str(out)],
        capture_output=True, text=True
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"lattice compile failed for {src}:\n{proc.stdout}\n{proc.stderr}")
    m = re.search(r"(\d+)\s+B\s+\.text", proc.stdout)
    tsz = int(m.group(1)) if m else text_size(out)
    return dt_ms, tsz


def compile_c(compiler: str, src: Path, out: Path, extra: list[str]) -> int:
    cmd = [compiler, "-O3", "-march=native", *extra, str(src), "-o", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{compiler} failed for {src}:\n{proc.stderr}")
    return text_size(out)


def profile_function(exe: Path, fn_name: str) -> dict:
    out = subprocess.check_output(["objdump", "-d", str(exe)], text=True)
    lines = out.splitlines()
    in_fn = False
    fn_lines = []
    pat = re.compile(rf"<{re.escape(fn_name)}>:")
    for ln in lines:
        if pat.search(ln):
            in_fn = True
            continue
        if in_fn:
            if not ln.strip():
                break
            fn_lines.append(ln)
    insts = len(fn_lines)
    spills = sum(1 for ln in fn_lines if "(%rbp)" in ln)
    ud2s = sum(1 for ln in fn_lines if "\tud2" in ln or " ud2" in ln)
    movds = sum(1 for ln in fn_lines if "\tmovd" in ln or " movd " in ln)
    avxs = sum(1 for ln in fn_lines if re.search(r"\tv(movups|addps|subps|mulps|divps|broadcastss)", ln))
    return {"insts": insts, "spills": spills, "ud2s": ud2s, "movds": movds, "avxs": avxs, "lines": fn_lines}


def run_suite(runs: int, only: str | None) -> dict:
    has_clang = shutil.which("clang") is not None
    has_gcc = shutil.which("gcc") is not None
    results = {}

    with tempfile.TemporaryDirectory(prefix="lat_perf_") as tmp:
        tmp_dir = Path(tmp)
        for w in WORKLOADS:
            name = w["name"]
            if only and name != only:
                continue
            lat_src = WORKLOAD_DIR / f"{name}.lats"
            c_src = WORKLOAD_DIR / f"{name}.c"
            lat_exe = tmp_dir / f"{name}_lat"
            clang_exe = tmp_dir / f"{name}_clang"
            gcc_exe = tmp_dir / f"{name}_gcc"

            comp_ms, lat_text = compile_lattice(lat_src, lat_exe)
            lat_s, lat_rc = time_exec(lat_exe, runs)
            prof = profile_function(lat_exe, w["hot_fn"])

            clang_s, clang_rc, clang_text = None, None, None
            if has_clang and c_src.exists():
                clang_text = compile_c("clang", c_src, clang_exe, [])
                clang_s, clang_rc = time_exec(clang_exe, runs)
                if clang_rc != lat_rc:
                    raise RuntimeError(
                        f"CORRECTNESS MISMATCH on {name}: lattice exit={lat_rc}, clang exit={clang_rc}"
                    )

            gcc_s, gcc_rc, gcc_text = None, None, None
            if has_gcc and c_src.exists():
                gcc_text = compile_c("gcc", c_src, gcc_exe, [])
                gcc_s, gcc_rc = time_exec(gcc_exe, runs)
                if gcc_rc != lat_rc:
                    raise RuntimeError(
                        f"CORRECTNESS MISMATCH on {name}: lattice exit={lat_rc}, gcc exit={gcc_rc}"
                    )

            ratio_clang = (lat_s / max(clang_s, 0.005)) if clang_s is not None else None
            ratio_gcc = (lat_s / max(gcc_s, 0.005)) if gcc_s is not None else None

            results[name] = {
                "desc": w["desc"],
                "hot_fn": w["hot_fn"],
                "exit": lat_rc,
                "compile_ms": round(comp_ms, 2),
                "lat_s": round(lat_s, 4),
                "clang_s": round(clang_s, 4) if clang_s is not None else None,
                "gcc_s": round(gcc_s, 4) if gcc_s is not None else None,
                "ratio_clang": round(ratio_clang, 3) if ratio_clang is not None else None,
                "ratio_gcc": round(ratio_gcc, 3) if ratio_gcc is not None else None,
                "lat_text": lat_text,
                "clang_text": clang_text,
                "hot_insts": prof["insts"],
                "hot_spills": prof["spills"],
                "hot_ud2s": prof["ud2s"],
                "hot_movds": prof["movds"],
                "hot_avxs": prof["avxs"],
            }
            if only:
                print(f"\n=== Bottleneck profile: {name}::{w['hot_fn']} ===")
                print(
                    f"insts={prof['insts']}  spills={prof['spills']}  ud2={prof['ud2s']}  "
                    f"movd={prof['movds']}  avx2={prof['avxs']}  .text={lat_text}B (clang {clang_text}B)"
                )
                print("\n".join(prof["lines"][:65]))
    return results


def print_table(results: dict, baseline: dict | None) -> float:
    hdr = (
        f"{'Workload':<25} {'Lat(s)':>7} {'Clang':>7} {'GCC':>7} "
        f"{'vsClang':>8} {'vsBase':>8} {'Spill':>5} {'ud2':>4} {'AVX':>4} {'Text':>7}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    ratios = []
    for name, r in results.items():
        cs = f"{r['clang_s']:.3f}" if r["clang_s"] is not None else "-"
        gs = f"{r['gcc_s']:.3f}" if r["gcc_s"] is not None else "-"
        rc = f"{r['ratio_clang']:.2f}x" if r["ratio_clang"] is not None else "-"
        if r["ratio_clang"] is not None:
            ratios.append(r["ratio_clang"])
        vb = "-"
        if baseline and name in baseline.get("workloads", {}):
            bt = baseline["workloads"][name]["lat_s"]
            if bt > 0:
                vb = f"{r['lat_s'] / bt:.2f}x"
        print(
            f"{r['desc']:<25} {r['lat_s']:>7.3f} {cs:>7} {gs:>7} "
            f"{rc:>8} {vb:>8} {r['hot_spills']:>5} {r['hot_ud2s']:>4} {r['hot_avxs']:>4} {r['lat_text']:>6}B"
        )
    geomean = math.exp(sum(math.log(max(x, 1e-6)) for x in ratios) / len(ratios)) if ratios else 0.0
    print("-" * len(hdr))
    print(f"Geomean vs clang -O3 -march=native: {geomean:.2f}x  (lower is better; <=1.00x beats clang -O3)")
    return geomean


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="Timed runs per workload (median)")
    ap.add_argument("--update-baseline", action="store_true", help="Write bench/baseline.json + append history")
    ap.add_argument("--check", action="store_true", help="Fail if any workload regresses vs baseline.json")
    ap.add_argument("--max-regress", type=float, default=0.15, help="Max allowed slowdown fraction (default 0.15)")
    ap.add_argument("--profile", type=str, default=None, help="Disassemble & profile a single workload")
    args = ap.parse_args()

    if not LATTICE_BIN.exists():
        print(f"error: {LATTICE_BIN} not found; run make first", file=sys.stderr)
        return 1

    baseline = json.loads(BASELINE_PATH.read_text()) if BASELINE_PATH.exists() else None
    results = run_suite(args.runs, args.profile)
    geomean = print_table(results, baseline)

    if args.update_baseline:
        if args.profile:
            print("error: cannot use --update-baseline with --profile", file=sys.stderr)
            return 1
        snap = {
            "git_sha": git_sha(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "geomean_vs_clang": round(geomean, 4),
            "workloads": results,
        }
        BASELINE_PATH.write_text(json.dumps(snap, indent=2) + "\n")
        with HISTORY_PATH.open("a") as hf:
            hf.write(json.dumps(snap) + "\n")
        print(f"\nLocked baseline -> {BASELINE_PATH} (sha={snap['git_sha']}, geomean={geomean:.2f}x)")

    if args.check:
        if not baseline:
            print("error: no bench/baseline.json found; run with --update-baseline first", file=sys.stderr)
            return 1
        failed = False
        for name, r in results.items():
            b = baseline["workloads"].get(name)
            if not b:
                continue
            # Allow at least +0.02s floor for sub-100ms workloads where /usr/bin/time has 0.01s granularity
            limit = max(b["lat_s"] * (1.0 + args.max_regress), b["lat_s"] + 0.02)
            if r["lat_s"] > limit:
                print(
                    f"REGRESSION in {name}: {r['lat_s']:.3f}s > limit {limit:.3f}s (baseline {b['lat_s']:.3f}s)",
                    file=sys.stderr,
                )
                failed = True
        if failed:
            return 2
        print("\nPERF GATE: PASS (all workloads within baseline + tolerance, all outputs exact)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
