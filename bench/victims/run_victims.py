#!/usr/bin/env python3
"""Benchmark and verification harness for the Lattice victim suite.

Usage:
  python3 bench/victims/run_victims.py [--runs N] [--no-gpu]
  python3 bench/victims/run_victims.py --check            # also fail on a CPU timing regression
  python3 bench/victims/run_victims.py --check --update-baseline [--accept-regression]

Each victim is NN_name.lats (Lattice) next to NN_name.c (reference), built with
  lattice compile NN_name.lats
  clang -O3 -march=native -ffp-contract=off NN_name.c -lm
(-ffp-contract=off because Lattice's scalar f32 ops are separate IEEE ops; see 04 and 07.)

Correctness (any failure exits non-zero, with or without --check):
  - every victim's RESULT checksum, for the CPU victims compared exactly;
  - 04: the exact f32 bits of the query result (the C sums in the same lane order);
  - 07, 08a, 08b: the full output buffers, dumped via $VICTIM_DUMP / $VICTIM_DUMP_GPU and compared
    element by element: 07's CPU image must be identical, the GPU outputs within the per-victim
    tolerance below (the GPU code uses approximate rcp/rsqrt/ex2 and bf16 tensor cores).

Timing: each program times its own kernel loop (CLOCK_MONOTONIC wall clock) and prints it; the
harness takes the minimum over --runs runs and divides by `frames=` when a program reports it.
Only Lattice CPU times are gated against bench/victims/baseline.json: GPU times are printed but
not gated, because the GPU is shared with other jobs. GPU speedups are against the
single-threaded scalar C reference, not a GPU or multi-threaded CPU implementation.
"""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VICTIMS_DIR = os.path.dirname(os.path.abspath(__file__))
LATTICE = os.path.join(ROOT, "lattice")
BASELINE_PATH = os.path.join(VICTIMS_DIR, "baseline.json")
C_CMD = ["clang", "-O3", "-march=native", "-ffp-contract=off"]
RUN_TIMEOUT_S = 180
DEFAULT_MAX_REGRESS = 0.10  # victims self-time with wall clock, so this is looser than perf_loop.py

# Output comparisons. "u8": byte images; "rgb8": packed 0x00BBGGRR u32 pixels; "f32": floats.
# max_diff is per element (per channel for rgb8; relative to max(1, |ref|) for f32); max_frac bounds how many elements may differ
# at all, so a bug touching a few hundred outputs fails even if each difference is small.
# max_outlier_frac (default 0) is the fraction that may exceed max_diff, e.g. silhouette flips.
EXACT = {"format": "u8", "max_diff": 0, "max_frac": 0.0}
VICTIMS = [
    # name, description, kind, dumps {env var: (which reference, comparison)}
    ("01_lz4",            "LZ4 Compress+Decompress (4 MiB x20)",     "cpu", {}),
    ("02_qoi",            "QOI RGBA Encode+Decode (1024^2 x20)",     "cpu", {}),
    ("03_json",           "JSON Scanner+Parser (3.5 MiB x20)",       "cpu", {}),
    ("04_duckdb_tpch",    "Mini-DuckDB TPC-H Q6 (10M rows x20)",     "avx2", {}),
    ("05_redis_kv",       "Tagged linear-probe KV + RESP2 (5M ops)", "cpu", {}),
    ("06_ripgrep",        "SWAR Literal Search (640 MiB)",           "cpu", {}),
    ("07_bvh_pathtracer", "2-Level BVH Ray Tracer (512^2 x10)",      "cpu+gpu", {
        "VICTIM_DUMP": EXACT,
        # rcp/rsqrt.approx shift shading by a level or two, and they plus the kernel's different
        # summation order can flip a silhouette pixel between hit and background (any value).
        # Measured 2026-11-29 (RTX 5070 Ti): 100 pixels differ (0.04%), 2 of them silhouette flips.
        "VICTIM_DUMP_GPU": {"format": "u8", "max_diff": 2, "max_frac": 0.002, "max_outlier_frac": 0.0001},
    }),
    ("08a_llm_layer",     "Transformer Block (@gpu fn TC BF16)",     "gpu", {
        # |out| up to ~10; rsqrt.approx can flip a bf16 rounding of one activation (~4e-3 * |W|),
        # and the tensor-core sum order differs. Measured 2026-11-29: max 9.3e-4.
        "VICTIM_DUMP": {"format": "f32", "max_diff": 2e-3, "max_frac": 1.0},
    }),
    ("08b_3dgs_raster",   "3D Gaussian Splatting (@gpu fn 512^2)",   "gpu", {
        # ex2.approx vs exp2f: an occasional channel rounds to the neighbouring level.
        # Measured 2026-11-29: 6 channels differ, by 1.
        "VICTIM_DUMP": {"format": "rgb8", "max_diff": 1, "max_frac": 0.001},
    }),
]


class VictimError(Exception):
    pass


def parse_result(line: str) -> dict:
    return dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)


def run_once(cmd: list[str], env_extra: dict) -> dict:
    env = {**os.environ, **env_extra}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=RUN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise VictimError(f"{cmd[0]} timed out after {RUN_TIMEOUT_S}s (GPU busy or hung?)")
    if p.returncode != 0:
        raise VictimError(f"{cmd[0]} exited {p.returncode}:\n{p.stdout}{p.stderr}")
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return parse_result(line)
    raise VictimError(f"no RESULT line from {cmd[0]}:\n{p.stdout}{p.stderr}")


def per_frame_us(result: dict, key: str = "us") -> float:
    if key not in result:
        raise VictimError(f"RESULT line missing '{key}' field: {result}")
    try:
        return int(result[key]) / int(result.get("frames", 1))
    except (ValueError, ZeroDivisionError) as e:
        raise VictimError(f"invalid timing in RESULT line {result}: {e}")


def read_elements(path: str, fmt: str) -> list:
    with open(path, "rb") as fh:
        data = fh.read()
    if fmt == "u8":
        return list(data)
    if fmt == "f32":
        try:
            return list(struct.unpack(f"<{len(data) // 4}f", data))
        except struct.error as e:
            raise VictimError(f"{path}: malformed f32 dump ({e})")
    if fmt == "rgb8":
        return list(data[i] for i in range(len(data)) if i % 4 != 3)
    raise ValueError(fmt)


def compare_dump(name: str, env_var: str, lat_path: str, ref_path: str, spec: dict) -> str:
    """Return a one-line summary; raise VictimError if the outputs differ beyond spec."""
    lat = read_elements(lat_path, spec["format"])
    ref = read_elements(ref_path, spec["format"])
    if len(lat) != len(ref) or not ref:
        raise VictimError(f"{name} {env_var}: output sizes differ ({len(lat)} vs {len(ref)} elements)")
    # f32 differences are relative to max(1, |reference|): 08a's outputs reach ~10
    if spec["format"] == "f32":
        diffs = [abs(a - b) / max(1.0, abs(b)) for a, b in zip(lat, ref)]
    else:
        diffs = [abs(a - b) for a, b in zip(lat, ref)]
    nan_at = next((i for i, d in enumerate(diffs) if d != d), None)
    if nan_at is not None:
        raise VictimError(
            f"OUTPUT MISMATCH {name} {env_var}: NaN at {nan_at}: "
            f"lattice={lat[nan_at]!r} reference={ref[nan_at]!r}"
        )
    worst = max(diffs)
    worst_at = diffs.index(worst)
    n_diff = sum(1 for d in diffs if d != 0)
    frac = n_diff / len(ref)
    # Outliers: elements past max_diff. Only specs with max_outlier_frac tolerate any.
    outliers = sum(1 for d in diffs if d > spec["max_diff"])
    outlier_frac = outliers / len(ref)
    bad = outlier_frac > spec.get("max_outlier_frac", 0.0) or frac > spec["max_frac"]
    summary = (f"{name} {env_var}: {n_diff}/{len(ref)} elements differ, {outliers} past "
               f"{spec['max_diff']:g}, max |diff| {worst:g} at {worst_at} "
               f"(limits: {spec['max_frac']:.2%} differing, {spec.get('max_outlier_frac', 0.0):.3%} past)")
    if bad:
        raise VictimError(f"OUTPUT MISMATCH {summary}: lattice={lat[worst_at]!r} reference={ref[worst_at]!r}")
    return summary


def run_victim(name: str, kind: str, dumps: dict, runs: int, tmp: str) -> dict:
    lat_src = os.path.join(VICTIMS_DIR, f"{name}.lats")
    c_src = os.path.join(VICTIMS_DIR, f"{name}.c")
    lat_bin = os.path.join(tmp, f"{name}_lat")
    c_bin = os.path.join(tmp, f"{name}_c")

    t0 = time.perf_counter()
    p = subprocess.run([LATTICE, "compile", lat_src, "-o", lat_bin], capture_output=True, text=True)
    lat_compile_ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise VictimError(f"lattice compile failed for {name}:\n{p.stdout}{p.stderr}")
    t0 = time.perf_counter()
    p = subprocess.run([*C_CMD, c_src, "-o", c_bin, "-lm"], capture_output=True, text=True)
    c_compile_ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise VictimError(f"clang failed for {name}:\n{p.stderr}")

    lat_dump_env = {var: os.path.join(tmp, f"{name}.{var}.lat") for var in dumps}
    # The C program writes only VICTIM_DUMP; GPU dumps of 07 are compared with that same image.
    c_dump_env = {"VICTIM_DUMP": os.path.join(tmp, f"{name}.c")} if dumps else {}

    lat_runs, c_runs = [], []
    for i in range(runs):
        # Dump only on the first run so file writes never land in later timings.
        lat_runs.append(run_once([lat_bin], lat_dump_env if i == 0 else {}))
        c_runs.append(run_once([c_bin], c_dump_env if i == 0 else {}))

    checks = []
    # The checksum covers the CPU result, which must be exact; pure GPU victims are checked by dump.
    if kind != "gpu":
        for r_lat, r_c in zip(lat_runs, c_runs):
            if "checksum" not in r_lat or "checksum" not in r_c:
                raise VictimError(f"missing checksum in RESULT for {name}: lat={r_lat} c={r_c}")
            if r_lat["checksum"] != r_c["checksum"]:
                raise VictimError(f"CHECKSUM MISMATCH on {name}: lat={r_lat['checksum']} vs c={r_c['checksum']}")
    for var, spec in dumps.items():
        checks.append(compare_dump(name, var, lat_dump_env[var], c_dump_env["VICTIM_DUMP"], spec))

    gpu_us = None
    if "gpu_us" in lat_runs[0]:
        gpu_us = min(int(r["gpu_us"]) for r in lat_runs)
    return {
        "kind": kind,
        "lat_us": min(per_frame_us(r) for r in lat_runs),
        "c_us": min(per_frame_us(r) for r in c_runs),
        "gpu_us": gpu_us,
        "lat_compile_ms": lat_compile_ms,
        "c_compile_ms": c_compile_ms,
        "checks": checks,
    }


def print_table(rows: dict, baseline: dict | None) -> None:
    print(f"\n{'Victim':<18} {'Mode':<8} {'Lattice':>11} {'Clang -O3':>11} {'Ratio':>13} {'vsBase':>7} "
          f"{'Compile(Lat/C)':>15}")
    print("-" * 90)
    for name, r in rows.items():
        base = (baseline or {}).get("victims", {}).get(name)
        vb = f"{r['lat_us'] / base['lat_us']:.2f}x" if base and r["kind"] != "gpu" else "-"
        ratio = r["lat_us"] / r["c_us"]
        mode = "gpu" if r["kind"] == "gpu" else r["kind"].split("+")[0]
        r_str = f"{ratio:.2f}x" if r["kind"] != "gpu" else f"{1.0 / ratio:.0f}x faster*"
        print(f"{name:<18} {mode:<8} {r['lat_us'] / 1000:9.2f}ms {r['c_us'] / 1000:9.2f}ms {r_str:>13} {vb:>7} "
              f"{r['lat_compile_ms']:7.1f}/{r['c_compile_ms']:5.1f} ms")
        if r["gpu_us"] is not None:
            sp = r["c_us"] / r["gpu_us"]
            print(f"{'  @gpu fn':<18} {'gpu':<8} {r['gpu_us'] / 1000:9.3f}ms {r['c_us'] / 1000:9.2f}ms "
                  f"{f'{sp:.0f}x faster*':>13}")
    print("-" * 90)
    print("* GPU rows: Lattice @gpu fn kernel time (approximate rcp/rsqrt/ex2, bf16 tensor cores in 08a)\n"
          "  vs the single-threaded scalar C reference on the CPU; not a like-for-like compiler comparison.\n"
          "  Ratio for CPU rows = Lattice / clang time (lower is better). Times are per frame where reported.")
    for r in rows.values():
        for c in r["checks"]:
            print(f"  check: {c}")


def check_baseline(rows: dict, baseline: dict, max_regress: float) -> list[str]:
    problems = []
    for name, r in rows.items():
        if r["kind"] == "gpu":
            continue
        b = baseline.get("victims", {}).get(name)
        if not b:
            problems.append(f"{name}: no entry in {BASELINE_PATH} (lock one deliberately)")
        elif r["lat_us"] > b["lat_us"] * (1.0 + max_regress):
            problems.append(f"REGRESSION {name}: {r['lat_us']:.0f}us > {b['lat_us'] * (1 + max_regress):.0f}us "
                            f"(baseline {b['lat_us']:.0f}us, +{max_regress:.0%})")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="Runs per binary (minimum is reported)")
    ap.add_argument("--no-gpu", action="store_true", help="Skip victims that need a CUDA GPU (07, 08a, 08b)")
    ap.add_argument("--check", action="store_true", help="Also fail on a CPU timing regression vs baseline")
    ap.add_argument("--update-baseline", action="store_true", help="Lock CPU timings of the victims run (refused on any failure)")
    ap.add_argument("--accept-regression", action="store_true", help="With --update-baseline: lock anyway")
    ap.add_argument("--max-regress", type=float, default=DEFAULT_MAX_REGRESS)
    ap.add_argument("--only", type=str, default=None, help="Run a single victim")
    args = ap.parse_args()

    if not os.path.exists(LATTICE) or shutil.which("clang") is None:
        print("error: needs ./lattice (run make) and clang", file=sys.stderr)
        return 1

    names = [v[0] for v in VICTIMS]
    if args.only and args.only not in names:
        # A typo would otherwise run nothing and still report PASS
        print(f"error: --only {args.only}: no such victim (one of {', '.join(names)})", file=sys.stderr)
        return 1

    rows, failures = {}, []
    with tempfile.TemporaryDirectory(prefix="lat_victims_") as tmp:
        for name, desc, kind, dumps in VICTIMS:
            if args.only and name != args.only:
                continue
            if args.no_gpu and "gpu" in kind:
                print(f"SKIPPED {name} (--no-gpu)")
                continue
            try:
                rows[name] = run_victim(name, kind, dumps, args.runs, tmp)
            except VictimError as e:
                print(f"FAIL {e}", file=sys.stderr)
                failures.append(name)

    baseline = json.load(open(BASELINE_PATH)) if os.path.exists(BASELINE_PATH) else None
    print_table(rows, baseline)

    regressions = []
    if args.check or args.update_baseline:
        if baseline:
            regressions = check_baseline(rows, baseline, args.max_regress)
        elif args.check and not args.update_baseline:  # first lock creates it
            failures.append(f"no {BASELINE_PATH}")
    for msg in regressions:
        print(msg, file=sys.stderr)

    if args.update_baseline:
        if failures:
            print("REFUSING to lock: failures above", file=sys.stderr)
            return 2
        if regressions and not args.accept_regression:
            print("REFUSING to lock over a regression (pass --accept-regression if intended)", file=sys.stderr)
            return 2
        snap = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": args.runs,
                "timing": "min over runs of the program's own wall-clock timer, per frame",
                # Victims not run this time (--only/--no-gpu) keep their previous entries.
                "victims": {**(baseline or {}).get("victims", {}),
                            **{n: {"lat_us": r["lat_us"], "c_us": r["c_us"]}
                               for n, r in rows.items() if r["kind"] != "gpu"}}}
        fd, tmp_path = tempfile.mkstemp(prefix=".baseline_", suffix=".tmp", dir=os.path.dirname(BASELINE_PATH))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(snap, f, indent=2)
                f.write("\n")
            os.replace(tmp_path, BASELINE_PATH)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        print(f"Locked victim baseline -> {BASELINE_PATH}")
        return 0

    if failures or regressions:
        print(f"\nVICTIMS: FAIL ({', '.join(failures) or 'timing regression'})", file=sys.stderr)
        return 2
    print(f"\nVICTIMS: PASS ({len(rows)} victims, outputs checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
