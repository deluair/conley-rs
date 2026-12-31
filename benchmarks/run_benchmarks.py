"""Unified 5-way benchmark & parity receipt runner for conley-rs.

Measures:
  1. Silicon ARM64+NEON Mach-O (`build/silicon_conley`)
  2. Pure Rust `std`-only (`target/release/conley bench-bin`)
  3. Strict IEEE-754 C -O3 (`build/c_conley`)
  4. Python NumPy + SciPy `cKDTree` spatial Conley HAC
  5. R `fixest::feols` + `vcov_conley`

Supports `--out <path>` and `--check` (so `scripts/verify.sh` never overwrites
committed `benchmarks/results.json`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
OUTPUT_JSON = ROOT / "benchmarks" / "results.json"
MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            out[k.strip()] = float(v.strip())
        except ValueError:
            pass
    return out


def run_timed(cmd: list[str], warmup: int, repeats: int) -> dict[str, Any]:
    last_stdout = ""
    for _ in range(max(1, warmup)):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        last_stdout = res.stdout

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
        last_stdout = res.stdout

    rss_res = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    maxrss_bytes = int(m.group(1))
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
        "peak_rss_mib": round(maxrss_bytes / (1024 * 1024), 3),
        "kv": parse_kv(last_stdout),
    }


def count_disassembly_insns(binary_path: pathlib.Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tvj", str(binary_path)], text=True)
    lines = dis.splitlines()
    insns = sum(1 for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln))
    neon_insns = sum(1 for ln in lines if ".2d" in ln)
    return insns, neon_insns


def read_conley_bin(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, float]:
    raw = path.read_bytes()
    _magic, n, k, _kid, _tl, cutoff_km, _rad, _flags = struct.unpack("<8sQQQQddQ", raw[:64])
    off = 64
    x = np.frombuffer(raw, dtype="<f8", count=n * k, offset=off).reshape(n, k).copy()
    off += n * k * 8
    y = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    lat = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    lon = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    return x, y, lat, lon, n, k, cutoff_km


def build_payload() -> dict[str, Any]:
    silicon_bin = BUILD_DIR / "silicon_conley"
    c_bin = BUILD_DIR / "c_conley"
    rust_bin = ROOT / "target" / "release" / "conley"
    dataset = DATA_DIR / "conley_scale_20k.bin"

    for req in (silicon_bin, c_bin, rust_bin, dataset):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required benchmark artifact: {req}")

    cpu_threads = os.cpu_count() or 1

    print("[bench] Running Silicon ARM64+NEON, C -O3, and Pure Rust on conley_scale_20k.bin...")
    si_res = run_timed([str(silicon_bin), str(dataset)], warmup=2, repeats=7)
    c_res = run_timed([str(c_bin), str(dataset)], warmup=2, repeats=7)
    rs_res = run_timed([str(rust_bin), "bench-bin", str(dataset)], warmup=2, repeats=7)
    rs_1t_res = run_timed(
        [str(rust_bin), "bench-bin", str(dataset), "--threads", "1"], warmup=1, repeats=5
    )

    compare_keys = [k for k in c_res["kv"] if k in si_res["kv"] and k not in {"TICKS_TOTAL", "CNTFRQ"}]
    abs_diffs = []
    rel_diffs = []
    for k in compare_keys:
        for ref_val in (c_res["kv"][k], rs_res["kv"][k]):
            ad = abs(si_res["kv"][k] - ref_val)
            rd = ad / max(1.0, abs(ref_val))
            abs_diffs.append(ad)
            rel_diffs.append(rd)
    max_abs_diff = max(abs_diffs)
    max_rel_diff = max(rel_diffs)

    x, y, lat, lon, n, k_cols, cutoff_km = read_conley_bin(dataset)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        csv_path = tmp / "scale_20k.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            cols = ["y", *[f"x{c}" for c in range(1, k_cols)], "lat", "lon"]
            writer.writerow(cols)
            for i in range(n):
                writer.writerow([float(y[i]), *[float(x[i, c]) for c in range(1, k_cols)], float(lat[i]), float(lon[i])])

        r_script = tmp / "bench_r.R"
        r_script.write_text(
            f"""
library(fixest)
df <- read.csv("{csv_path}")
m <- feols(y ~ x1 + x2 + x3 + x4 + x5, df)
v <- vcov(m, vcov_conley(lat="lat", lon="lon", cutoff={cutoff_km}, distance="spherical", vcov_fix=FALSE))
cat(sprintf("SE0=%.12f\\n", sqrt(v[1, 1])))
""",
            encoding="utf-8",
        )
        print("[bench] Running R fixest::feols + vcov_conley on 20k scale workload...")
        r_res = run_timed(["Rscript", str(r_script)], warmup=1, repeats=3)

        py_script = tmp / "bench_py.py"
        py_script.write_text(
            f"""
import math, struct
import numpy as np
from scipy.spatial import cKDTree

raw = open("{dataset}", "rb").read()
_, n, k, kernel_id, time_lags, cutoff_km, radius_km, flags = struct.unpack("<8sQQQQddQ", raw[:64])
off = 64
x = np.frombuffer(raw, dtype="<f8", count=n * k, offset=off).reshape(n, k)
off += n * k * 8
y = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
off += n * 8
lat = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
off += n * 8
lon = np.frombuffer(raw, dtype="<f8", count=n, offset=off)

bread = np.linalg.inv(x.T @ x)
beta = bread @ (x.T @ y)
u = y - x @ beta
scores = x * u[:, None]

lat_r = np.radians(lat)
lon_r = np.radians(lon)
pts = np.column_stack([
    radius_km * np.cos(lat_r) * np.cos(lon_r),
    radius_km * np.cos(lat_r) * np.sin(lon_r),
    radius_km * np.sin(lat_r),
])
chord_max = 2.0 * radius_km * math.sin(min(math.pi / 2.0, cutoff_km / (2.0 * radius_km))) + 1e-6
tree = cKDTree(pts)
pairs = tree.query_pairs(r=chord_max, output_type="ndarray")
i_idx = pairs[:, 0]
j_idx = pairs[:, 1]
chord = np.linalg.norm(pts[i_idx] - pts[j_idx], axis=1)
dists = 2.0 * radius_km * np.arcsin(np.clip(chord / (2.0 * radius_km), 0.0, 1.0))
keep = dists <= cutoff_km
i_idx = i_idx[keep]
j_idx = j_idx[keep]
w = 1.0 - dists[keep] / cutoff_km

meat = scores.T @ scores
w_si = scores[i_idx] * w[:, None]
meat += w_si.T @ scores[j_idx] + scores[j_idx].T @ w_si
dof = n / (n - k)
vcov = dof * (bread @ meat @ bread.T)
print(f"SE0={{math.sqrt(vcov[0, 0]):.12f}}")
""",
            encoding="utf-8",
        )
        print("[bench] Running Python NumPy + SciPy cKDTree on 20k scale workload...")
        py_res = run_timed([sys.executable, str(py_script)], warmup=1, repeats=3)

    insns, neon_insns = count_disassembly_insns(silicon_bin)
    bin_bytes = silicon_bin.stat().st_size

    return {
        "repo": "conley-rs",
        "crate": "conley",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "primary_host": "m5",
        "dataset": {
            "name": "conley_scale_20k",
            "n_obs": n,
            "n_features": k_cols,
            "cutoff_km": cutoff_km,
            "kernel": "bartlett",
        },
        "threads": {
            "silicon": 1,
            "c_o3": 1,
            "rust_default": cpu_threads,
            "rust_1t": 1,
            "python_scipy": 1,
            "r_fixest": 1,
        },
        "engines": {
            "rust_m5": {
                "median_ms": rs_res["median_ms"],
                "scale_ms_median": rs_res["median_ms"],
                "median_ms_1t": rs_1t_res["median_ms"],
                "peak_rss_mib": rs_res["peak_rss_mib"],
            },
            "silicon_m5": {
                "median_ms": si_res["median_ms"],
                "scale_ms_median": si_res["median_ms"],
                "peak_rss_mib": si_res["peak_rss_mib"],
            },
            "c_m5": {
                "median_ms": c_res["median_ms"],
                "scale_ms_median": c_res["median_ms"],
                "peak_rss_mib": c_res["peak_rss_mib"],
            },
            "python_m5": {
                "median_ms": py_res["median_ms"],
                "scale_ms_median": py_res["median_ms"],
                "peak_rss_mib": py_res["peak_rss_mib"],
            },
            "r_m5": {
                "median_ms": r_res["median_ms"],
                "scale_ms_median": r_res["median_ms"],
                "peak_rss_mib": r_res["peak_rss_mib"],
            },
        },
        "workloads": {
            "scale": {
                "raw_arm64": {
                    "median_ms": si_res["median_ms"],
                    "peak_rss_mib": si_res["peak_rss_mib"],
                },
                "rust": {
                    "median_ms": rs_res["median_ms"],
                    "peak_rss_mib": rs_res["peak_rss_mib"],
                },
                "c_o3": {
                    "median_ms": c_res["median_ms"],
                    "peak_rss_mib": c_res["peak_rss_mib"],
                },
                "python": {
                    "median_ms": py_res["median_ms"],
                    "peak_rss_mib": py_res["peak_rss_mib"],
                },
                "r": {
                    "median_ms": r_res["median_ms"],
                    "peak_rss_mib": r_res["peak_rss_mib"],
                },
            }
        },
        "speedups": {
            "rust_vs_python": round(py_res["median_ms"] / rs_res["median_ms"], 2),
            "rust_vs_r": round(r_res["median_ms"] / rs_res["median_ms"], 2),
            "silicon_vs_python": round(py_res["median_ms"] / si_res["median_ms"], 2),
            "silicon_vs_r": round(r_res["median_ms"] / si_res["median_ms"], 2),
            "silicon_vs_c": round(c_res["median_ms"] / si_res["median_ms"], 2),
        },
        "parity": {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        },
        "silicon": {
            "binary_bytes": bin_bytes,
            "binary_kib": round(bin_bytes / 1024.0, 2),
            "instructions": insns,
            "neon_instructions": neon_insns,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run conley-rs 5-way scale benchmark")
    parser.add_argument("--out", "--output", dest="out", type=pathlib.Path, default=OUTPUT_JSON)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run live benchmarks and verify against committed benchmarks/results.json without overwriting it",
    )
    args = parser.parse_args()

    payload = build_payload()

    if args.check:
        if not OUTPUT_JSON.is_file():
            raise FileNotFoundError(f"Missing committed receipt: {OUTPUT_JSON}")
        committed = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        for doc in (payload, committed):
            assert doc["repo"] == "conley-rs"
            assert doc["primary_host"] == "m5"
            for eng, vals in doc["engines"].items():
                ms = vals["median_ms"]
                assert math.isfinite(ms) and ms > 0.0, f"Invalid timing for {eng}: {ms}"
            assert doc["parity"]["max_abs_diff"] <= 1e-10, f"Parity failure: {doc['parity']}"
            assert doc["silicon"]["binary_bytes"] <= 65536
        assert payload["silicon"] == committed["silicon"], (
            f"Committed silicon metadata stale: {committed['silicon']} != {payload['silicon']}"
        )
        print(
            f"[check] PASS: live silicon={payload['engines']['silicon_m5']['median_ms']}ms, "
            f"rust={payload['engines']['rust_m5']['median_ms']}ms, "
            f"max_abs_diff={payload['parity']['max_abs_diff']:.3e}"
        )
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(args.out, 0o644)
    print(f"[bench] Wrote {args.out}")
    print(
        f"  Silicon={payload['engines']['silicon_m5']['median_ms']}ms | "
        f"Rust={payload['engines']['rust_m5']['median_ms']}ms (1T={payload['engines']['rust_m5']['median_ms_1t']}ms) | "
        f"C={payload['engines']['c_m5']['median_ms']}ms | "
        f"Python={payload['engines']['python_m5']['median_ms']}ms | "
        f"R={payload['engines']['r_m5']['median_ms']}ms"
    )
    print(
        f"  Parity max_abs_diff={payload['parity']['max_abs_diff']:.3e}, "
        f"max_rel_diff={payload['parity']['max_rel_diff']:.3e}"
    )


if __name__ == "__main__":
    main()
