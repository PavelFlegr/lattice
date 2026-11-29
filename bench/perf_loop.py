#!/usr/bin/env python3
"""Lattice vs clang/gcc performance benchmark, regression gate, and bottleneck profiler.

Usage:
  python3 bench/perf_loop.py                    # run all workloads and print table
  python3 bench/perf_loop.py --check            # fail on any output mismatch or >5% perf regression
  python3 bench/perf_loop.py --check --update-baseline
                                                # lock numbers into bench/baseline.json + history.jsonl,
                                                # refused if the check fails (see --accept-regression)
  python3 bench/perf_loop.py --profile x25519   # inspect hot-function spills, ud2s, movds, and code size

Correctness: every workload prints its full result (digest / checksum over all state) on stdout.
Each Lattice, clang and gcc run must print exactly bench/workloads/<name>.expected; any difference
fails, and so does a missing compiler or a missing expected file.

Timing: each binary runs once untimed (warm-up: page cache, CPU frequency), then --runs times. A
run's time is the child's user+sys CPU time from wait4(); wall clock is not used because it mostly
measures machine load. The table, ratios and the gate use the minimum of the runs (the least
disturbed one; the programs are deterministic) and also print the median as a noise indicator.

Build flags (same algorithm and data sizes on both sides; see the comments in each workload):
  Lattice: lattice compile <name>.lats              (default optimisation, no extra flags)
  C:       {clang,gcc} -O3 -march=native -ffp-contract=off
           -ffp-contract=off because Lattice's f32 add/mul are separate IEEE ops; with contraction on
           the C physics result differs in the last bits and the output check would fail.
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

C_FLAGS = ["-O3", "-march=native", "-ffp-contract=off"]
C_COMPILERS = ["clang", "gcc"]
DEFAULT_RUNS = 7
# Relative slowdown allowed vs baseline (min-of-N CPU time). Keep in sync with the docstring.
DEFAULT_MAX_REGRESS = 0.05

WORKLOADS = [
    {"name": "chacha20",       "hot_fn": "chacha20_block",   "desc": "ChaCha20 128 MiB"},
    {"name": "blake2b",        "hot_fn": "blake2b_compress", "desc": "BLAKE2b-512 256 MiB"},
    {"name": "x25519",         "hot_fn": "fe_mul",           "desc": "X25519 400x scalarmult"},
    {"name": "physics_f32",    "hot_fn": "tick",             "desc": "SoA f32 physics (819M)"},
    {"name": "wire_grid_tick", "hot_fn": "step_grid",        "desc": "64x64 grid+FNV (40k)"},
]


class GateError(Exception):
    """A failure that must make the benchmark exit non-zero."""


def git_state() -> dict:
    """HEAD commit being measured and whether the working tree differs from it."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    try:
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no") != ""
        return {"git_head": head, "git_dirty": dirty}
    except Exception:
        return {"git_head": "unknown", "git_dirty": True}


def run_timed(exe: Path, out_path: Path) -> tuple[float, int, str]:
    """Run exe once with stdout captured to out_path; return (user+sys seconds, exit code, stdout)."""
    with out_path.open("wb") as out_file:
        pid = os.fork()
        if pid == 0:
            try:
                devnull = os.open(os.devnull, os.O_WRONLY)
                os.dup2(out_file.fileno(), 1)
                os.dup2(devnull, 2)
                os.execv(str(exe), [str(exe)])
            finally:
                os._exit(127)
        _, status, rusage = os.wait4(pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    return rusage.ru_utime + rusage.ru_stime, rc, out_path.read_text()


def measure(exe: Path, runs: int, expected: str, label: str) -> dict:
    """Warm up, then time `runs` runs; every run (warm-up included) must print `expected`."""
    out_path = exe.with_suffix(".out")
    times = []
    for i in range(runs + 1):
        secs, rc, out = run_timed(exe, out_path)
        if rc != 0:
            raise GateError(f"{label}: exit code {rc}")
        if out != expected:
            raise GateError(f"{label}: OUTPUT MISMATCH\n  expected: {expected.strip()}\n  got:      {out.strip()}")
        if i > 0:
            times.append(secs)
    return {"min": min(times), "median": statistics.median(times)}


def text_size(exe: Path) -> int:
    try:
        out = subprocess.check_output(["size", str(exe)], text=True)
        return int(out.splitlines()[1].split()[0])
    except Exception:
        return 0


def compile_lattice(src: Path, out: Path) -> tuple[float, int]:
    t0 = time.perf_counter()
    proc = subprocess.run([str(LATTICE_BIN), "compile", str(src), "-o", str(out)],
                          capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise GateError(f"lattice compile failed for {src}:\n{proc.stdout}\n{proc.stderr}")
    m = re.search(r"(\d+)\s+B\s+\.text", proc.stdout)
    return dt_ms, int(m.group(1)) if m else text_size(out)


def compile_c(compiler: str, src: Path, out: Path) -> int:
    proc = subprocess.run([compiler, *C_FLAGS, str(src), "-o", str(out)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise GateError(f"{compiler} failed for {src}:\n{proc.stderr}")
    return text_size(out)


def profile_function(exe: Path, fn_name: str) -> dict:
    out = subprocess.check_output(["objdump", "-d", str(exe)], text=True)
    in_fn = False
    fn_lines = []
    pat = re.compile(rf"<{re.escape(fn_name)}>:")
    for ln in out.splitlines():
        if pat.search(ln):
            in_fn = True
            continue
        if in_fn:
            if not ln.strip():
                break
            fn_lines.append(ln)
    return {
        "insts": len(fn_lines),
        "spills": sum(1 for ln in fn_lines if "(%rbp)" in ln),
        "ud2s": sum(1 for ln in fn_lines if "\tud2" in ln or " ud2" in ln),
        "movds": sum(1 for ln in fn_lines if "\tmovd" in ln or " movd " in ln),
        "avxs": sum(1 for ln in fn_lines if re.search(
            r"\tv(movups|movdqu|addps|subps|mulps|divps|broadcastss|pbroadcastq|paddq|psubq|pmuludq|"
            r"pxor|pand|por|pblend|pcmpgtq|psrlq|psllq|psrad)", ln)),
        "lines": fn_lines,
    }


def run_workload(w: dict, runs: int, tmp_dir: Path, verbose_profile: bool) -> dict:
    name = w["name"]
    lat_src = WORKLOAD_DIR / f"{name}.lats"
    c_src = WORKLOAD_DIR / f"{name}.c"
    expected_path = WORKLOAD_DIR / f"{name}.expected"
    for p in (lat_src, c_src, expected_path):
        if not p.exists():
            raise GateError(f"{name}: missing input {p}")
    expected = expected_path.read_text()

    lat_exe = tmp_dir / f"{name}_lat"
    comp_ms, lat_text = compile_lattice(lat_src, lat_exe)
    lat_t = measure(lat_exe, runs, expected, f"{name} (lattice)")
    prof = profile_function(lat_exe, w["hot_fn"])

    c_times, c_text = {}, {}
    for cc in C_COMPILERS:
        exe = tmp_dir / f"{name}_{cc}"
        c_text[cc] = compile_c(cc, c_src, exe)
        c_times[cc] = measure(exe, runs, expected, f"{name} ({cc})")

    if verbose_profile:
        print(f"\n=== Bottleneck profile: {name}::{w['hot_fn']} ===")
        print(f"insts={prof['insts']}  spills={prof['spills']}  ud2={prof['ud2s']}  movd={prof['movds']}  "
              f"avx2={prof['avxs']}  .text={lat_text}B (clang {c_text['clang']}B)")
        print("\n".join(prof["lines"][:65]))

    return {
        "desc": w["desc"],
        "hot_fn": w["hot_fn"],
        "output": expected.strip(),
        "compile_ms": round(comp_ms, 2),
        "lat_s": round(lat_t["min"], 4),
        "lat_median_s": round(lat_t["median"], 4),
        "clang_s": round(c_times["clang"]["min"], 4),
        "clang_median_s": round(c_times["clang"]["median"], 4),
        "gcc_s": round(c_times["gcc"]["min"], 4),
        "ratio_clang": round(safe_ratio(lat_t["min"], c_times["clang"]["min"]), 3),
        "ratio_gcc": round(safe_ratio(lat_t["min"], c_times["gcc"]["min"]), 3),
        "lat_text": lat_text,
        "clang_text": c_text["clang"],
        "hot_insts": prof["insts"],
        "hot_spills": prof["spills"],
        "hot_ud2s": prof["ud2s"],
        "hot_movds": prof["movds"],
        "hot_avxs": prof["avxs"],
    }


def run_suite(runs: int, only: str | None) -> tuple[dict, list[str]]:
    """Return (results, failures). A workload with a failure has no result."""
    results, failures = {}, []
    with tempfile.TemporaryDirectory(prefix="lat_perf_") as tmp:
        for w in WORKLOADS:
            if only and w["name"] != only:
                continue
            try:
                results[w["name"]] = run_workload(w, runs, Path(tmp), verbose_profile=bool(only))
            except GateError as e:
                print(f"FAIL {e}", file=sys.stderr)
                failures.append(str(e).splitlines()[0])
    return results, failures


def safe_ratio(num: float, den: float) -> float:
    if den <= 0.0:
        return 1.0 if num <= 0.0 else num / 1e-6
    return num / den


def geomean(values: list[float]) -> float:
    positive = [v for v in values if v > 0.0]
    if not positive:
        return 0.0
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def print_table(results: dict, baseline: dict | None) -> None:
    hdr = (f"{'Workload':<25} {'Lat(s)':>7} {'med':>7} {'Clang':>7} {'GCC':>7} "
           f"{'vsClang':>8} {'vsBase':>8} {'Spill':>5} {'ud2':>4} {'AVX':>4} {'Text':>7}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        vb = "-"
        if baseline and name in baseline.get("workloads", {}):
            base_s = baseline["workloads"][name]["lat_s"]
            vb = f"{r['lat_s'] / base_s:.2f}x" if base_s > 0.0 else "-"
        print(f"{r['desc']:<25} {r['lat_s']:>7.3f} {r['lat_median_s']:>7.3f} {r['clang_s']:>7.3f} "
              f"{r['gcc_s']:>7.3f} {r['ratio_clang']:>7.2f}x {vb:>8} {r['hot_spills']:>5} "
              f"{r['hot_ud2s']:>4} {r['hot_avxs']:>4} {r['lat_text']:>6}B")
    print("-" * len(hdr))
    if results:
        gm = geomean([r["ratio_clang"] for r in results.values()])
        print(f"Geomean vs clang {' '.join(C_FLAGS)}: {gm:.2f}x  (min-of-N user+sys CPU time; lower is better)")


def check_against_baseline(results: dict, baseline: dict, max_regress: float) -> list[str]:
    """Every workload must have a baseline entry and stay within max_regress of it."""
    problems = []
    base_w = baseline.get("workloads", {})
    for w in WORKLOADS:
        name = w["name"]
        if name not in results:
            continue  # already reported as a failure
        b = base_w.get(name)
        if not b:
            problems.append(f"{name}: no entry in {BASELINE_PATH.name} (lock one deliberately)")
            continue
        limit = b["lat_s"] * (1.0 + max_regress)
        r = results[name]
        if r["lat_s"] > limit:
            problems.append(f"REGRESSION {name}: {r['lat_s']:.4f}s > limit {limit:.4f}s "
                            f"(baseline {b['lat_s']:.4f}s, +{max_regress:.0%})")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Timed runs per binary after one warm-up")
    ap.add_argument("--update-baseline", action="store_true",
                    help="Write bench/baseline.json + append history (only if everything passes)")
    ap.add_argument("--accept-regression", action="store_true",
                    help="With --update-baseline: lock even if timings regressed (outputs must still match)")
    ap.add_argument("--check", action="store_true", help="Fail if any workload regresses vs baseline.json")
    ap.add_argument("--max-regress", type=float, default=DEFAULT_MAX_REGRESS,
                    help=f"Max allowed slowdown fraction (default {DEFAULT_MAX_REGRESS})")
    ap.add_argument("--profile", type=str, default=None, help="Disassemble & profile a single workload")
    args = ap.parse_args()

    if args.runs < 1:
        print("error: --runs must be >= 1", file=sys.stderr)
        return 1
    if not LATTICE_BIN.exists():
        print(f"error: {LATTICE_BIN} not found; run make first", file=sys.stderr)
        return 1
    missing = [cc for cc in C_COMPILERS if shutil.which(cc) is None]
    if missing:
        print(f"error: reference compiler(s) not found: {', '.join(missing)}", file=sys.stderr)
        return 1
    if args.update_baseline and args.profile:
        print("error: cannot use --update-baseline with --profile", file=sys.stderr)
        return 1
    if args.profile and args.profile not in {w["name"] for w in WORKLOADS}:
        print(f"error: unknown workload {args.profile}", file=sys.stderr)
        return 1

    baseline = json.loads(BASELINE_PATH.read_text()) if BASELINE_PATH.exists() else None
    results, failures = run_suite(args.runs, args.profile)
    print_table(results, baseline)

    regressions = []
    if args.check or args.update_baseline:
        if baseline:
            regressions = check_against_baseline(results, baseline, args.max_regress)
        elif args.check and not args.update_baseline:  # first lock creates it
            failures.append(f"no {BASELINE_PATH} found; lock one with --update-baseline")
    for msg in regressions:
        print(msg, file=sys.stderr)

    if args.update_baseline:
        if failures:
            print("\nREFUSING to lock baseline: output/compile failures above", file=sys.stderr)
            return 2
        if regressions and not args.accept_regression:
            print("\nREFUSING to lock baseline over a regression (pass --accept-regression if intended)",
                  file=sys.stderr)
            return 2
        snap = {
            **git_state(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "runs": args.runs,
            "timing": "min of N runs, child user+sys CPU seconds, after 1 warm-up run",
            "c_flags": " ".join(C_FLAGS),
            "geomean_vs_clang": round(geomean([r["ratio_clang"] for r in results.values()]), 4),
            "workloads": results,
        }
        fd, tmp_path = tempfile.mkstemp(prefix=".baseline_", suffix=".tmp", dir=BASELINE_PATH.parent)
        try:
            with os.fdopen(fd, "w") as bf:
                bf.write(json.dumps(snap, indent=2) + "\n")
            os.replace(tmp_path, BASELINE_PATH)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        with HISTORY_PATH.open("a") as hf:
            hf.write(json.dumps(snap) + "\n")
        print(f"\nLocked baseline -> {BASELINE_PATH} (head={snap['git_head'][:12]}"
              f"{' +dirty' if snap['git_dirty'] else ''}, geomean={snap['geomean_vs_clang']:.2f}x)")
        return 0

    if failures or regressions:
        print(f"\nPERF GATE: FAIL ({len(failures)} failure(s), {len(regressions)} regression(s))", file=sys.stderr)
        return 2
    if args.check:
        print(f"\nPERF GATE: PASS ({len(results)} workloads: outputs identical to the expected files for "
              f"lattice/clang/gcc; min-of-{args.runs} CPU time within +{args.max_regress:.0%} of baseline)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
