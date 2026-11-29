#!/usr/bin/env python3
"""Self-test of the benchmark gates (review 7: G1, G2, G5, G8). Fast: runs no timed workloads.

  python3 bench/selftest.py

Checks that
  - a workload doing a fraction of its work (physics_f32 with 8 ticks) fails the output check;
  - the regression check flags a 10% slowdown and a workload missing from the baseline;
  - the victim dump comparison catches unwritten outputs and out-of-tolerance values.
"""

import importlib.util
import struct
import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def expect_raises(exc_type, fn, what: str) -> None:
    try:
        fn()
    except exc_type:
        return
    sys.exit(f"bench selftest FAIL: {what} was not detected")


def main() -> int:
    perf = load("perf_loop", BENCH / "perf_loop.py")
    victims = load("run_victims", BENCH / "victims" / "run_victims.py")

    with tempfile.TemporaryDirectory(prefix="lat_bench_selftest_") as tmp:
        tmp_dir = Path(tmp)

        # G1: the gate once passed a physics_f32 build that ran 8 of its 200000 ticks
        src = (perf.WORKLOAD_DIR / "physics_f32.lats").read_text()
        assert "(< t 200000)" in src, "physics_f32.lats tick loop changed; update this test"
        short = tmp_dir / "physics_short.lats"
        short.write_text(src.replace("(< t 200000)", "(< t 8)"))
        exe = tmp_dir / "physics_short"
        perf.compile_lattice(short, exe)
        expected = (perf.WORKLOAD_DIR / "physics_f32.expected").read_text()
        expect_raises(perf.GateError, lambda: perf.measure(exe, 1, expected, "physics_short"),
                      "a physics_f32 build doing 8 ticks")

        # G2 / G8: tolerance and missing baseline entries
        base = {"workloads": {w["name"]: {"lat_s": 1.0} for w in perf.WORKLOADS}}
        results = {w["name"]: {"lat_s": 1.0} for w in perf.WORKLOADS}
        if perf.check_against_baseline(results, base, perf.DEFAULT_MAX_REGRESS):
            sys.exit("bench selftest FAIL: equal timings flagged as a regression")
        results["chacha20"] = {"lat_s": 1.10}
        if not perf.check_against_baseline(results, base, perf.DEFAULT_MAX_REGRESS):
            sys.exit("bench selftest FAIL: a 10% slowdown passed the regression check")
        results["chacha20"] = {"lat_s": 1.0}
        del base["workloads"]["x25519"]
        if not perf.check_against_baseline(results, base, perf.DEFAULT_MAX_REGRESS):
            sys.exit("bench selftest FAIL: a workload missing from the baseline was skipped")

        # G5: full-output victim comparison
        ref = [float(i % 13) - 6.0 for i in range(4096)]
        (tmp_dir / "ref.bin").write_bytes(struct.pack(f"<{len(ref)}f", *ref))
        spec = {"format": "f32", "max_diff": 2e-3, "max_frac": 1.0}
        victims.compare_dump("v", "D", str(tmp_dir / "ref.bin"), str(tmp_dir / "ref.bin"), spec)
        unwritten = ref[:3840] + [0.0] * 256
        (tmp_dir / "lat.bin").write_bytes(struct.pack(f"<{len(ref)}f", *unwritten))
        expect_raises(victims.VictimError,
                      lambda: victims.compare_dump("v", "D", str(tmp_dir / "lat.bin"), str(tmp_dir / "ref.bin"), spec),
                      "256 unwritten outputs")
        img = bytes(range(256)) * 64
        (tmp_dir / "img_ref.bin").write_bytes(img)
        (tmp_dir / "img_lat.bin").write_bytes(img[:-40] + bytes(40))
        rgb = {"format": "rgb8", "max_diff": 1, "max_frac": 0.001}
        expect_raises(victims.VictimError,
                      lambda: victims.compare_dump("v", "D", str(tmp_dir / "img_lat.bin"), str(tmp_dir / "img_ref.bin"), rgb),
                      "10 black pixels")

    print("bench selftest: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
