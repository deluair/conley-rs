"""Unified 6-engine same-host benchmark & empirical receipt runner for conley-rs.

Measures on real public empirical datasets:
  1. Pure Rust `std`-only (`target/release/conley`, multi-thread & 1-thread)
  2. Raw Apple Silicon ARM64+NEON Mach-O (`build/silicon_conley`, 1-thread)
  3. Symmetric strict IEEE-754 C `-O3 -mcpu=native` (`build/c_conley`, 1-thread)
  4. Python 3.12 NumPy + SciPy `cKDTree` (1-thread)
  5. R 4.6.2 `fixest::feols` + `vcov_conley` (1-thread & default multi-thread)
  6. Actual StataNow 19.5 SE `acreg` (Colella et al. 2019) & exact Mata Spherical Conley HAC (1-thread)

Reports BOTH in-process compute-only medians AND end-to-end wall-clock medians, peak RSS,
exact parity diffs (<= 1e-10 where analytically equivalent), and real empirical findings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
import statistics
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
STATA_BIN = pathlib.Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")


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


def measure_wall_and_rss(cmd: list[str], warmup: int = 1, repeats: int = 7) -> dict[str, Any]:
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

    rss_res = subprocess.run(
        ["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True
    )
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    maxrss_bytes = int(m.group(1))
    return {
        "wall_median_ms": round(statistics.median(times_ms), 4),
        "wall_min_ms": round(min(times_ms), 4),
        "wall_max_ms": round(max(times_ms), 4),
        "peak_rss_mib": round(maxrss_bytes / (1024 * 1024), 3),
        "kv": parse_kv(last_stdout),
    }


def measure_inproc_native(cmd_single: list[str], warmup: int = 2, repeats: int = 7) -> dict[str, Any]:
    """Measure both in-process compute-only median (--warmup/--repeats) and wall-clock median."""
    inproc = subprocess.run(
        [*cmd_single, "--warmup", str(warmup), "--repeats", str(repeats)],
        capture_output=True,
        text=True,
        check=True,
    )
    inproc_kv = parse_kv(inproc.stdout)
    wall = measure_wall_and_rss(cmd_single, warmup=1, repeats=repeats)
    return {
        "compute_median_ms": round(inproc_kv["KERNEL_MEDIAN_MS"], 4),
        "compute_min_ms": round(inproc_kv["KERNEL_MIN_MS"], 4),
        "compute_max_ms": round(inproc_kv["KERNEL_MAX_MS"], 4),
        "wall_median_ms": wall["wall_median_ms"],
        "peak_rss_mib": wall["peak_rss_mib"],
        "kv": inproc_kv,
    }


def measure_silicon(silicon_bin: pathlib.Path, bin_path: pathlib.Path, repeats: int = 7) -> dict[str, Any]:
    wall = measure_wall_and_rss([str(silicon_bin), str(bin_path)], warmup=2, repeats=repeats)
    # Extract hardware CNTVCT_EL0 compute-only time across `repeats` runs
    compute_ms_list = []
    for _ in range(repeats):
        out = subprocess.check_output([str(silicon_bin), str(bin_path)], text=True)
        kv = parse_kv(out)
        if "TICKS_TOTAL" in kv and "CNTFRQ" in kv and kv["CNTFRQ"] > 0:
            compute_ms_list.append(1000.0 * kv["TICKS_TOTAL"] / kv["CNTFRQ"])
    compute_med = (
        round(statistics.median(compute_ms_list), 4) if compute_ms_list else wall["wall_median_ms"]
    )
    return {
        "compute_median_ms": compute_med,
        "wall_median_ms": wall["wall_median_ms"],
        "peak_rss_mib": wall["peak_rss_mib"],
        "kv": wall["kv"],
    }


def measure_python_scipy(
    bin_path: pathlib.Path,
    warmup: int = 1,
    repeats: int = 7,
    wall_repeats: int = 3,
) -> dict[str, Any]:
    py_code = """
import math, statistics, struct, sys, time
import numpy as np
from scipy.spatial import cKDTree

path = sys.argv[1]
warmup = int(sys.argv[2])
repeats = int(sys.argv[3])

raw = open(path, "rb").read()
_, n, k, kernel_id, time_lags, cutoff_km, radius_km, flags = struct.unpack("<8sQQQQddQ", raw[:64])
off = 64
x = np.frombuffer(raw, dtype="<f8", count=n * k, offset=off).reshape(n, k)
off += n * k * 8
y = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
off += n * 8
lat = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
off += n * 8
lon = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
off += n * 8
has_time = (flags & 2) != 0
time_arr = np.frombuffer(raw, dtype="<i8", count=n, offset=off) if has_time else None

def run_once():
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
    if has_time:
        dt = np.abs(time_arr[i_idx] - time_arr[j_idx])
        t_keep = dt <= time_lags
        i_idx = i_idx[t_keep]
        j_idx = j_idx[t_keep]
        wt = 1.0 - dt[t_keep] / float(time_lags + 1)
    else:
        wt = 1.0
    chord = np.linalg.norm(pts[i_idx] - pts[j_idx], axis=1)
    dists = 2.0 * radius_km * np.arcsin(np.clip(chord / (2.0 * radius_km), 0.0, 1.0))
    keep = dists <= cutoff_km
    i_idx = i_idx[keep]
    j_idx = j_idx[keep]
    if has_time:
        wt = wt[keep]
    if kernel_id == 0:
        ws = 1.0 - dists[keep] / cutoff_km
    elif kernel_id == 1:
        ws = np.ones(len(i_idx), dtype=np.float64)
    else:
        ws = 1.0 - (dists[keep] / cutoff_km) ** 2
    w = ws * wt
    meat = scores.T @ scores
    w_si = scores[i_idx] * w[:, None]
    meat += w_si.T @ scores[j_idx] + scores[j_idx].T @ w_si
    dof = (n / (n - k)) if ((flags & 1) and n > k) else 1.0
    vcov = dof * (bread @ meat @ bread.T)
    return beta, vcov

for _ in range(warmup):
    beta, vcov = run_once()

times = []
for _ in range(repeats):
    t0 = time.perf_counter_ns()
    beta, vcov = run_once()
    t1 = time.perf_counter_ns()
    times.append((t1 - t0) / 1e6)

print(f"KERNEL_MEDIAN_MS={statistics.median(times):.6f}")
for j in range(k):
    print(f"BETA_{j}={beta[j]:.15f}")
    print(f"SE_CONLEY_{j}={math.sqrt(vcov[j, j]):.15f}")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(py_code)
        script_path = pathlib.Path(tf.name)
    try:
        inproc = subprocess.run(
            [sys.executable, str(script_path), str(bin_path), str(warmup), str(repeats)],
            capture_output=True,
            text=True,
            check=True,
        )
        kv = parse_kv(inproc.stdout)
        wall = measure_wall_and_rss(
            [sys.executable, str(script_path), str(bin_path), "0", "1"],
            warmup=1,
            repeats=wall_repeats,
        )
        return {
            "compute_median_ms": round(kv["KERNEL_MEDIAN_MS"], 4),
            "wall_median_ms": wall["wall_median_ms"],
            "peak_rss_mib": wall["peak_rss_mib"],
            "kv": kv,
        }
    finally:
        script_path.unlink(missing_ok=True)


def measure_r_fixest(
    csv_path: pathlib.Path,
    formula: str,
    lat_col: str,
    lon_col: str,
    cutoff_km: float,
    nthreads: int = 1,
    filter_expr: str = "",
    scale_pop: bool = False,
    repeats: int = 7,
    wall_repeats: int = 3,
) -> dict[str, Any]:
    r_bin = shutil.which("Rscript") or "/opt/homebrew/bin/Rscript"
    filt_line = f"df <- subset(df, {filter_expr})" if filter_expr else ""
    pop_line = "df$Population <- df$Population / 1000.0" if scale_pop else ""
    r_code = f"""
suppressMessages(library(fixest))
setFixest_nthreads({nthreads})
df <- read.csv("{csv_path}")
{filt_line}
{pop_line}
run_once <- function() {{
  m <- feols({formula}, df, nthreads={nthreads})
  v <- vcov(m, vcov_conley(lat="{lat_col}", lon="{lon_col}", cutoff={cutoff_km}, distance="spherical", ssc=ssc(K.adj=TRUE, K.fixef="full"), vcov_fix=FALSE))
  list(b=as.numeric(coef(m)), se=as.numeric(sqrt(diag(v))))
}}
res <- run_once()
reps <- as.integer(commandArgs(trailingOnly=TRUE)[1])
times <- numeric(reps)
for (r in seq_len(reps)) {{
  t0 <- proc.time()[3]
  res <- run_once()
  t1 <- proc.time()[3]
  times[r] <- (t1 - t0) * 1000.0
}}
cat(sprintf("KERNEL_MEDIAN_MS=%.6f\\n", median(times)))
for (i in seq_along(res$b)) {{
  cat(sprintf("BETA_%d=%.15f\\n", i - 1, res$b[i]))
  cat(sprintf("SE_CONLEY_%d=%.15f\\n", i - 1, res$se[i]))
}}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as tf:
        tf.write(r_code)
        script_path = pathlib.Path(tf.name)
    try:
        inproc = subprocess.run(
            [r_bin, str(script_path), str(repeats)],
            capture_output=True,
            text=True,
            check=True,
        )
        kv = parse_kv(inproc.stdout)
        wall = measure_wall_and_rss(
            [r_bin, str(script_path), "1"],
            warmup=1,
            repeats=wall_repeats,
        )
        return {
            "compute_median_ms": round(kv["KERNEL_MEDIAN_MS"], 4),
            "wall_median_ms": wall["wall_median_ms"],
            "peak_rss_mib": wall["peak_rss_mib"],
            "kv": kv,
        }
    finally:
        script_path.unlink(missing_ok=True)


def run_stata_do(do_path: pathlib.Path) -> tuple[dict[str, float], float]:
    """Execute a Stata batch script from repo root and parse KV output + wall-clock ms."""
    log_path = ROOT / f"{do_path.stem}.log"
    t0 = time.perf_counter_ns()
    subprocess.run(
        [str(STATA_BIN), "-b", "do", str(do_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    t1 = time.perf_counter_ns()
    wall_ms = (t1 - t0) / 1e6
    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    log_path.unlink(missing_ok=True)
    return parse_kv(log_text), round(wall_ms, 4)


def count_disassembly_insns(binary_path: pathlib.Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tvj", str(binary_path)], text=True)
    lines = dis.splitlines()
    insns = sum(1 for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln))
    neon_insns = sum(1 for ln in lines if ".2d" in ln)
    return insns, neon_insns


def max_parity_diff(a: dict[str, float], b: dict[str, float], keys: list[str]) -> tuple[float, float]:
    abs_diffs = []
    rel_diffs = []
    for k in keys:
        ad = abs(a[k] - b[k])
        rd = ad / max(1.0, abs(b[k]))
        abs_diffs.append(ad)
        rel_diffs.append(rd)
    return max(abs_diffs), max(rel_diffs)


def get_host_and_versions() -> tuple[dict[str, Any], dict[str, str]]:
    def cmd_out(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            return "unavailable"

    cpu = cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    ncpu = int(cmd_out(["sysctl", "-n", "hw.ncpu"]) or os.cpu_count() or 1)
    mem_bytes = int(cmd_out(["sysctl", "-n", "hw.memsize"]) or 0)
    host = {
        "cpu": cpu,
        "logical_cores": ncpu,
        "ram_gib": round(mem_bytes / (1024**3), 1) if mem_bytes else None,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
    }
    versions = {
        "rustc": cmd_out(["rustc", "--version"]),
        "clang": cmd_out(["clang", "--version"]),
        "python": f"Python {platform.python_version()} (NumPy {np.__version__})",
        "r": cmd_out([shutil.which("Rscript") or "/opt/homebrew/bin/Rscript", "--version"]),
        "stata": "StataNow/SE 19.5 (Apple Silicon, acreg v1.1.0)" if STATA_BIN.is_file() else "unavailable",
    }
    return host, versions


def compute_empirical_findings(rust_bin: pathlib.Path) -> dict[str, Any]:
    """Run conley CLI on the two canonical real empirical specifications for README tables."""
    # 1. US Southern County Homicides 1960-1990 (N=5,648) Two-Way HDFE + Spatio-Temporal Conley + full SE suite
    hom_csv = DATA_DIR / "homicide_1960_1990.csv"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        # Add decade index 0..3 so time-lags=1 corresponds to 1 decade
        lines = hom_csv.read_text(encoding="utf-8").splitlines()
        tf.write(lines[0] + ",decade\n")
        for ln in lines[1:]:
            parts = ln.split(",")
            yr = int(parts[3])
            tf.write(f"{ln},{(yr - 1960) // 10}\n")
        hom_tmp = pathlib.Path(tf.name)
    try:
        hom_twfe = json.loads(
            subprocess.check_output(
                [
                    str(rust_bin),
                    "fit",
                    "--input",
                    str(hom_tmp),
                    "--y",
                    "hrate",
                    "--x",
                    "ln_income,poverty,unemployment,divorce,gini",
                    "--fe",
                    "county_id,year",
                    "--lat",
                    "lat",
                    "--lon",
                    "lon",
                    "--time",
                    "decade",
                    "--time-lags",
                    "1",
                    "--cutoff",
                    "50,150,300",
                    "--kernel",
                    "bartlett",
                    "--cluster",
                    "sfips",
                    "--dk-lags",
                    "1",
                    "--hc-suite",
                    "--moran",
                    "--wild-boot",
                    "499",
                    "--scpc",
                    "--vcov-fix",
                    "--json",
                ],
                text=True,
            )
        )
    finally:
        hom_tmp.unlink(missing_ok=True)

    # 2. 1990 California Census Housing (N=20,640) OLS + multi-cutoff Conley (10,25,50 km) + Moran's I + SCPC
    cal_csv = DATA_DIR / "california_housing_1990.csv"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        lines = cal_csv.read_text(encoding="utf-8").splitlines()
        tf.write(lines[0] + ",PopK\n")
        for ln in lines[1:]:
            parts = ln.split(",")
            pop_k = float(parts[4]) / 1000.0
            tf.write(f"{ln},{pop_k:.6f}\n")
        cal_tmp = pathlib.Path(tf.name)
    try:
        cal_ols = json.loads(
            subprocess.check_output(
                [
                    str(rust_bin),
                    "fit",
                    "--input",
                    str(cal_tmp),
                    "--y",
                    "MedHouseVal",
                    "--x",
                    "MedInc,HouseAge,AveRooms,AveBedrms,PopK,AveOccup",
                    "--intercept",
                    "--lat",
                    "Latitude",
                    "--lon",
                    "Longitude",
                    "--cutoff",
                    "10,25,50",
                    "--kernel",
                    "bartlett",
                    "--hc-suite",
                    "--moran",
                    "--wild-boot",
                    "499",
                    "--scpc",
                    "--json",
                ],
                text=True,
            )
        )
    finally:
        cal_tmp.unlink(missing_ok=True)

    return {
        "homicide_1960_1990_twfe": hom_twfe,
        "california_housing_1990_ols": cal_ols,
    }


def build_payload(fast_check: bool = False) -> dict[str, Any]:
    silicon_bin = BUILD_DIR / "silicon_conley"
    c_bin = BUILD_DIR / "c_conley"
    rust_bin = ROOT / "target" / "release" / "conley"

    # Ensure real-data binary workloads are packed in build/
    subprocess.run(
        [sys.executable, str(DATA_DIR / "generate_data.py"), "--build-real-bins"],
        check=True,
        capture_output=True,
        text=True,
    )

    ca20k_bin = BUILD_DIR / "california_housing_20640.bin"
    hom90_bin = BUILD_DIR / "homicide_1990_1412.bin"
    hom_panel_bin = BUILD_DIR / "homicide_panel_5648.bin"
    ca103k_bin = BUILD_DIR / "california_panel_103k.bin"

    for req in (silicon_bin, c_bin, rust_bin, ca20k_bin, hom90_bin, hom_panel_bin, ca103k_bin):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required benchmark artifact: {req}")

    cpu_threads = os.cpu_count() or 1
    host, versions = get_host_and_versions()
    reps = 3 if fast_check else 7

    # ------------------------------------------------------------------
    # 1. Primary Real-Data Scale Workload: California Housing 1990 (N=20,640)
    # ------------------------------------------------------------------
    print("[bench] Workload 1: California Housing 1990 (N=20,640, K=7, cutoff=25km, Bartlett)...")
    ca_rs_mt = measure_inproc_native([str(rust_bin), "bench-bin", str(ca20k_bin)], warmup=2, repeats=reps)
    ca_rs_1t = measure_inproc_native(
        [str(rust_bin), "bench-bin", str(ca20k_bin), "--threads", "1"], warmup=1, repeats=reps
    )
    ca_c_1t = measure_inproc_native([str(c_bin), str(ca20k_bin)], warmup=2, repeats=reps)
    ca_si_1t = measure_silicon(silicon_bin, ca20k_bin, repeats=reps)
    ca_py_1t = measure_python_scipy(ca20k_bin, warmup=1, repeats=3 if fast_check else 7, wall_repeats=3)

    # Apples-to-apples Uniform Spherical comparison against R fixest::vcov_conley (radius=6376km)
    from data.generate_data import _read_csv_rows, pack_conley_bin

    cal_rows = _read_csv_rows(DATA_DIR / "california_housing_1990.csv")
    n_cal = len(cal_rows)
    y_cal = np.array([float(r["MedHouseVal"]) for r in cal_rows])
    x_cal = np.column_stack(
        [
            np.ones(n_cal),
            [float(r["MedInc"]) for r in cal_rows],
            [float(r["HouseAge"]) for r in cal_rows],
            [float(r["AveRooms"]) for r in cal_rows],
            [float(r["AveBedrms"]) for r in cal_rows],
            [float(r["Population"]) / 1000.0 for r in cal_rows],
            [float(r["AveOccup"]) for r in cal_rows],
        ]
    )
    lat_cal = np.array([float(r["Latitude"]) for r in cal_rows])
    lon_cal = np.array([float(r["Longitude"]) for r in cal_rows])
    ca20k_unif_bin = BUILD_DIR / "california_housing_20640_uniform.bin"
    ca20k_unif_bin.write_bytes(
        pack_conley_bin(x_cal, y_cal, lat_cal, lon_cal, cutoff_km=25.0, kernel_id=1, radius_km=6376.0, dof_adj=True)
    )
    ca_rs_mt_unif = measure_inproc_native([str(rust_bin), "bench-bin", str(ca20k_unif_bin)], warmup=2, repeats=reps)
    ca_rs_1t_unif = measure_inproc_native(
        [str(rust_bin), "bench-bin", str(ca20k_unif_bin), "--threads", "1"], warmup=1, repeats=reps
    )
    ca_r_1t = measure_r_fixest(
        DATA_DIR / "california_housing_1990.csv",
        "MedHouseVal ~ MedInc + HouseAge + AveRooms + AveBedrms + Population + AveOccup",
        "Latitude",
        "Longitude",
        25.0,
        nthreads=1,
        scale_pop=True,
        repeats=reps,
        wall_repeats=3,
    )
    ca_r_5t = measure_r_fixest(
        DATA_DIR / "california_housing_1990.csv",
        "MedHouseVal ~ MedInc + HouseAge + AveRooms + AveBedrms + Population + AveOccup",
        "Latitude",
        "Longitude",
        25.0,
        nthreads=5,
        scale_pop=True,
        repeats=reps,
        wall_repeats=3,
    )

    # Parity on CA 20,640 Bartlett across Rust MT, Rust 1T, C -O3, Silicon, Python
    bartlett_keys = [f"BETA_{j}" for j in range(7)] + [f"SE_CONLEY_{j}" for j in range(7)]
    ca_par_c_abs, ca_par_c_rel = max_parity_diff(ca_rs_mt["kv"], ca_c_1t["kv"], bartlett_keys)
    ca_par_si_abs, ca_par_si_rel = max_parity_diff(ca_rs_mt["kv"], ca_si_1t["kv"], bartlett_keys)
    ca_par_py_abs, ca_par_py_rel = max_parity_diff(ca_rs_mt["kv"], ca_py_1t["kv"], bartlett_keys)
    ca_par_r_abs, ca_par_r_rel = max_parity_diff(ca_rs_mt_unif["kv"], ca_r_1t["kv"], bartlett_keys)

    # ------------------------------------------------------------------
    # 2. Real US Southern County Homicides (N=1,412 cross-section & N=5,648 panel)
    # ------------------------------------------------------------------
    print("[bench] Workload 2: US Southern County Homicides (N=1,412 & N=5,648 panel)...")
    h90_rs_mt = measure_inproc_native([str(rust_bin), "bench-bin", str(hom90_bin)], warmup=2, repeats=reps)
    h90_rs_1t = measure_inproc_native(
        [str(rust_bin), "bench-bin", str(hom90_bin), "--threads", "1"], warmup=2, repeats=reps
    )
    h90_c_1t = measure_inproc_native([str(c_bin), str(hom90_bin)], warmup=2, repeats=reps)
    h90_si_1t = measure_silicon(silicon_bin, hom90_bin, repeats=reps)
    h90_py_1t = measure_python_scipy(hom90_bin, warmup=1, repeats=reps, wall_repeats=3)
    h90_r_1t = measure_r_fixest(
        DATA_DIR / "homicide_1960_1990.csv",
        "hrate ~ ln_income + poverty + unemployment + divorce + gini",
        "lat",
        "lon",
        150.0,
        nthreads=1,
        filter_expr="year == 1990",
        repeats=reps,
        wall_repeats=3,
    )

    hp_rs_mt = measure_inproc_native([str(rust_bin), "bench-bin", str(hom_panel_bin)], warmup=2, repeats=reps)
    hp_rs_1t = measure_inproc_native(
        [str(rust_bin), "bench-bin", str(hom_panel_bin), "--threads", "1"], warmup=2, repeats=reps
    )
    hp_c_1t = measure_inproc_native([str(c_bin), str(hom_panel_bin)], warmup=2, repeats=reps)
    hp_si_1t = measure_silicon(silicon_bin, hom_panel_bin, repeats=reps)
    hp_py_1t = measure_python_scipy(hom_panel_bin, warmup=1, repeats=reps, wall_repeats=3)

    # ------------------------------------------------------------------
    # 3. Large-Scale 103,200-Row Stress Workload (CA 20,640 x 5 periods, L=1)
    # ------------------------------------------------------------------
    print("[bench] Workload 3: California Panel 103k Stress (N=103,200, 41.97M pairs)...")
    c103_rs_mt = measure_inproc_native([str(rust_bin), "bench-bin", str(ca103k_bin)], warmup=1, repeats=reps)
    c103_rs_1t = measure_inproc_native(
        [str(rust_bin), "bench-bin", str(ca103k_bin), "--threads", "1"], warmup=1, repeats=3 if fast_check else 7
    )
    c103_c_1t = measure_inproc_native(
        [str(c_bin), str(ca103k_bin)], warmup=1, repeats=3 if fast_check else 7
    )
    c103_par_abs, c103_par_rel = max_parity_diff(c103_rs_mt["kv"], c103_c_1t["kv"], bartlett_keys)

    # ------------------------------------------------------------------
    # 4. Actual StataNow 19.5 SE Benchmarks (full run; skipped in fast --check mode)
    # ------------------------------------------------------------------
    stata_section: dict[str, Any] = {}
    if not fast_check and STATA_BIN.is_file():
        print("[bench] Running actual StataNow 19.5 SE (homicide 1,412 + panel 5,648)...")
        st_kv, st_wall_ms = run_stata_do(ROOT / "benchmarks" / "bench_stata.do")
        acreg_1990_ms = [st_kv[f"STATA_ACREG_1990_MS_{r}"] for r in range(1, 8)]
        mata_1990_ms = [st_kv[f"STATA_MATA_1990_MS_{r}"] for r in range(1, 8)]
        acreg_panel_ms = [st_kv[f"STATA_ACREG_PANEL_MS_{r}"] for r in range(1, 8)]

        # Exact parity between Rust and StataNow Mata exact spherical Haversine on homicide 1990
        mata_diffs = []
        for j in range(6):
            mata_diffs.append(abs(h90_rs_mt["kv"][f"BETA_{j}"] - st_kv[f"STATA_MATA_1990_BETA_{j}"]))
            mata_diffs.append(abs(h90_rs_mt["kv"][f"SE_CONLEY_{j}"] - st_kv[f"STATA_MATA_1990_SE_{j}"]))

        print("[bench] Running actual StataNow 19.5 SE acreg on California Housing 20,640 (3 repeats)...")
        st_ca_kv, st_ca_wall_ms = run_stata_do(ROOT / "benchmarks" / "bench_stata_ca20k.do")
        acreg_ca20k_ms = [st_ca_kv[f"STATA_ACREG_CA20K_MS_{r}"] for r in range(1, 4)]

        stata_section = {
            "homicide_1990_acreg": {
                "compute_median_ms": round(statistics.median(acreg_1990_ms), 4),
                "compute_min_ms": round(min(acreg_1990_ms), 4),
                "compute_max_ms": round(max(acreg_1990_ms), 4),
                "beta_1": st_kv["STATA_ACREG_1990_BETA_1"],
                "se_1": st_kv["STATA_ACREG_1990_SE_1"],
                "beta_abs_diff_vs_rust": abs(h90_rs_mt["kv"]["BETA_1"] - st_kv["STATA_ACREG_1990_BETA_1"]),
                "se_rel_diff_vs_rust": abs(h90_rs_mt["kv"]["SE_CONLEY_1"] - st_kv["STATA_ACREG_1990_SE_1"])
                / abs(h90_rs_mt["kv"]["SE_CONLEY_1"]),
                "note": "acreg uses asymmetric flat-earth 111*cos(lat_i) approximation without DoF scaling",
            },
            "homicide_1990_mata_exact": {
                "compute_median_ms": round(statistics.median(mata_1990_ms), 4),
                "compute_min_ms": round(min(mata_1990_ms), 4),
                "compute_max_ms": round(max(mata_1990_ms), 4),
                "max_abs_diff_vs_rust": max(mata_diffs),
            },
            "homicide_panel_5648_acreg": {
                "compute_median_ms": round(statistics.median(acreg_panel_ms), 4),
                "compute_min_ms": round(min(acreg_panel_ms), 4),
                "compute_max_ms": round(max(acreg_panel_ms), 4),
                "beta_1": st_kv["STATA_ACREG_PANEL_BETA_1"],
                "se_1": st_kv["STATA_ACREG_PANEL_SE_1"],
                "batch_wall_ms_all_homicide": st_wall_ms,
            },
            "california_housing_20640_acreg": {
                "compute_median_ms": round(statistics.median(acreg_ca20k_ms), 4),
                "compute_min_ms": round(min(acreg_ca20k_ms), 4),
                "compute_max_ms": round(max(acreg_ca20k_ms), 4),
                "wall_ms_per_run_est": round(st_ca_wall_ms / 3.0, 4),
                "beta_1": st_ca_kv["STATA_ACREG_CA20K_BETA_1"],
                "se_1": st_ca_kv["STATA_ACREG_CA20K_SE_1"],
                "beta_abs_diff_vs_rust": abs(ca_rs_mt["kv"]["BETA_1"] - st_ca_kv["STATA_ACREG_CA20K_BETA_1"]),
                "se_rel_diff_vs_rust": abs(ca_rs_mt["kv"]["SE_CONLEY_1"] - st_ca_kv["STATA_ACREG_CA20K_SE_1"])
                / abs(ca_rs_mt["kv"]["SE_CONLEY_1"]),
            },
        }

    # Python 103k stress run (only in full benchmark mode; takes ~4-8s)
    c103_py_1t: dict[str, Any] | None = None
    if not fast_check:
        print("[bench] Running Python SciPy cKDTree on California Panel 103k (3 repeats)...")
        c103_py_1t = measure_python_scipy(ca103k_bin, warmup=1, repeats=3, wall_repeats=1)

    empirical = {} if fast_check else compute_empirical_findings(rust_bin)
    insns, neon_insns = count_disassembly_insns(silicon_bin)
    bin_bytes = silicon_bin.stat().st_size

    data_checksums = {}
    for fname in ("california_housing_1990.csv", "homicide_1960_1990.csv"):
        raw_b = (DATA_DIR / fname).read_bytes()
        data_checksums[fname] = {
            "size_bytes": len(raw_b),
            "sha256": hashlib.sha256(raw_b).hexdigest(),
        }

    def strip_kv(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "kv"}

    payload: dict[str, Any] = {
        "repo": "conley-rs",
        "crate": "conley",
        "version": "0.2.0-sota-v2",
        "domain": "econometrics-spatial-hac",
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "host": host,
        "versions": versions,
        "threads": {
            "rust_mt": cpu_threads,
            "rust_1t": 1,
            "silicon_1t": 1,
            "c_o3_1t": 1,
            "python_scipy_1t": 1,
            "r_fixest_1t": 1,
            "r_fixest_mt": 5,
            "stata_se_1t": 1,
        },
        "data_checksums": data_checksums,
        "workloads": {
            "california_housing_20640": {
                "dataset": "data/california_housing_1990.csv (Pace & Barry 1997, 1990 US Census)",
                "n_obs": 20640,
                "k": 7,
                "cutoff_km": 25.0,
                "kernel": "bartlett",
                "n_undirected_pairs": int(ca_rs_mt["kv"]["N_PAIRS"]),
                "engines": {
                    "rust_mt": strip_kv(ca_rs_mt),
                    "rust_1t": strip_kv(ca_rs_1t),
                    "c_o3_1t": strip_kv(ca_c_1t),
                    "silicon_1t": strip_kv(ca_si_1t),
                    "python_scipy_1t": strip_kv(ca_py_1t),
                    "r_fixest_uniform_1t": strip_kv(ca_r_1t),
                    "r_fixest_uniform_5t": strip_kv(ca_r_5t),
                    "rust_mt_uniform": strip_kv(ca_rs_mt_unif),
                    "rust_1t_uniform": strip_kv(ca_rs_1t_unif),
                },
                "speedups_compute": {
                    "rust_mt_vs_c_o3_1t": round(ca_c_1t["compute_median_ms"] / ca_rs_mt["compute_median_ms"], 2),
                    "rust_1t_vs_c_o3_1t": round(ca_c_1t["compute_median_ms"] / ca_rs_1t["compute_median_ms"], 2),
                    "rust_mt_vs_silicon_1t": round(ca_si_1t["compute_median_ms"] / ca_rs_mt["compute_median_ms"], 2),
                    "rust_mt_vs_python_1t": round(ca_py_1t["compute_median_ms"] / ca_rs_mt["compute_median_ms"], 2),
                    "rust_mt_unif_vs_r_1t": round(ca_r_1t["compute_median_ms"] / ca_rs_mt_unif["compute_median_ms"], 2),
                    "rust_mt_unif_vs_r_5t": round(ca_r_5t["compute_median_ms"] / ca_rs_mt_unif["compute_median_ms"], 2),
                },
                "parity": {
                    "rust_vs_c_max_abs": ca_par_c_abs,
                    "rust_vs_silicon_max_abs": ca_par_si_abs,
                    "rust_vs_python_max_abs": ca_par_py_abs,
                    "rust_unif_vs_r_fixest_max_abs": ca_par_r_abs,
                },
            },
            "homicide_1990_1412": {
                "dataset": "data/homicide_1960_1990.csv (year==1990, Messner et al. 2000 / Stata 19)",
                "n_obs": 1412,
                "k": 6,
                "cutoff_km": 150.0,
                "kernel": "bartlett",
                "n_undirected_pairs": int(h90_rs_mt["kv"]["N_PAIRS"]),
                "engines": {
                    "rust_mt": strip_kv(h90_rs_mt),
                    "rust_1t": strip_kv(h90_rs_1t),
                    "c_o3_1t": strip_kv(h90_c_1t),
                    "silicon_1t": strip_kv(h90_si_1t),
                    "python_scipy_1t": strip_kv(h90_py_1t),
                    "r_fixest_uniform_1t": strip_kv(h90_r_1t),
                },
            },
            "homicide_panel_5648": {
                "dataset": "data/homicide_1960_1990.csv (1960-1990 4-decade panel, L=1)",
                "n_obs": 5648,
                "k": 6,
                "cutoff_km": 150.0,
                "time_lags": 1,
                "kernel": "bartlett",
                "n_undirected_pairs": int(hp_rs_mt["kv"]["N_PAIRS"]),
                "engines": {
                    "rust_mt": strip_kv(hp_rs_mt),
                    "rust_1t": strip_kv(hp_rs_1t),
                    "c_o3_1t": strip_kv(hp_c_1t),
                    "silicon_1t": strip_kv(hp_si_1t),
                    "python_scipy_1t": strip_kv(hp_py_1t),
                },
            },
            "california_panel_103k": {
                "dataset": "103,200-row 5-period stress panel on real CA block group coordinates (L=1)",
                "n_obs": 103200,
                "k": 7,
                "cutoff_km": 10.0,
                "time_lags": 1,
                "kernel": "bartlett",
                "n_undirected_pairs": int(c103_rs_mt["kv"]["N_PAIRS"]),
                "engines": {
                    "rust_mt": strip_kv(c103_rs_mt),
                    "rust_1t": strip_kv(c103_rs_1t),
                    "c_o3_1t": strip_kv(c103_c_1t),
                    **(
                        {"python_scipy_1t": strip_kv(c103_py_1t)}
                        if c103_py_1t is not None
                        else {}
                    ),
                },
                "speedups_compute": {
                    "rust_mt_vs_c_o3_1t": round(c103_c_1t["compute_median_ms"] / c103_rs_mt["compute_median_ms"], 2),
                    "rust_1t_vs_c_o3_1t": round(c103_c_1t["compute_median_ms"] / c103_rs_1t["compute_median_ms"], 2),
                    **(
                        {
                            "rust_mt_vs_python_1t": round(
                                c103_py_1t["compute_median_ms"] / c103_rs_mt["compute_median_ms"], 2
                            )
                        }
                        if c103_py_1t is not None
                        else {}
                    ),
                },
                "parity": {
                    "rust_vs_c_max_abs": c103_par_abs,
                    "rust_vs_c_max_rel": c103_par_rel,
                },
            },
        },
        "stata_now_19_5": stata_section,
        "parity": {
            "max_abs_diff": max(ca_par_c_abs, ca_par_si_abs, ca_par_py_abs, ca_par_r_abs, c103_par_abs),
            "max_rel_diff": max(ca_par_c_rel, ca_par_si_rel, ca_par_py_rel, ca_par_r_rel, c103_par_rel),
        },
        "silicon": {
            "binary_bytes": bin_bytes,
            "binary_kib": round(bin_bytes / 1024.0, 2),
            "instructions": insns,
            "neon_instructions": neon_insns,
        },
        "empirical_findings": empirical,
    }

    if stata_section:
        st_ca = stata_section["california_housing_20640_acreg"]["compute_median_ms"]
        st_h90 = stata_section["homicide_1990_acreg"]["compute_median_ms"]
        st_hp = stata_section["homicide_panel_5648_acreg"]["compute_median_ms"]
        st_mata = stata_section["homicide_1990_mata_exact"]["compute_median_ms"]
        payload["workloads"]["california_housing_20640"]["speedups_compute"]["rust_mt_vs_stata_acreg"] = round(
            st_ca / ca_rs_mt["compute_median_ms"], 1
        )
        payload["workloads"]["california_housing_20640"]["speedups_compute"]["rust_1t_vs_stata_acreg"] = round(
            st_ca / ca_rs_1t["compute_median_ms"], 1
        )
        payload["workloads"]["homicide_1990_1412"]["speedups_compute"] = {
            "rust_mt_vs_stata_acreg": round(st_h90 / h90_rs_mt["compute_median_ms"], 1),
            "rust_mt_vs_stata_mata_exact": round(st_mata / h90_rs_mt["compute_median_ms"], 1),
            "rust_mt_vs_python_1t": round(h90_py_1t["compute_median_ms"] / h90_rs_mt["compute_median_ms"], 1),
            "rust_1t_vs_c_o3_1t": round(h90_c_1t["compute_median_ms"] / h90_rs_1t["compute_median_ms"], 2),
        }
        payload["workloads"]["homicide_panel_5648"]["speedups_compute"] = {
            "rust_mt_vs_stata_acreg": round(st_hp / hp_rs_mt["compute_median_ms"], 1),
            "rust_1t_vs_stata_acreg": round(st_hp / hp_rs_1t["compute_median_ms"], 1),
            "rust_mt_vs_python_1t": round(hp_py_1t["compute_median_ms"] / hp_rs_mt["compute_median_ms"], 1),
            "rust_1t_vs_c_o3_1t": round(hp_c_1t["compute_median_ms"] / hp_rs_1t["compute_median_ms"], 2),
        }
        payload["parity"]["rust_vs_stata_mata_max_abs"] = stata_section["homicide_1990_mata_exact"][
            "max_abs_diff_vs_rust"
        ]

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run conley-rs 6-engine real-data benchmarks")
    parser.add_argument("--out", "--output", dest="out", type=pathlib.Path, default=OUTPUT_JSON)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run live parity & speed checks against committed benchmarks/results.json without overwriting",
    )
    args = parser.parse_args()

    payload = build_payload(fast_check=args.check)

    if args.check:
        if not OUTPUT_JSON.is_file():
            raise FileNotFoundError(f"Missing committed receipt: {OUTPUT_JSON}")
        committed = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        for doc in (payload, committed):
            assert doc["repo"] == "conley-rs"
            assert doc["parity"]["max_abs_diff"] <= 1e-10, f"Parity failure: {doc['parity']}"
            assert doc["silicon"]["binary_bytes"] <= 65536
            for wl_name, wl in doc["workloads"].items():
                for eng, vals in wl["engines"].items():
                    ms = vals["compute_median_ms"]
                    assert math.isfinite(ms) and ms > 0.0, f"Invalid timing {wl_name}.{eng}: {ms}"
        assert payload["silicon"] == committed["silicon"], (
            f"Committed silicon metadata stale: {committed['silicon']} != {payload['silicon']}"
        )
        assert payload["data_checksums"] == committed["data_checksums"], "Data checksums changed!"
        ca = payload["workloads"]["california_housing_20640"]["engines"]
        c103 = payload["workloads"]["california_panel_103k"]["engines"]
        print(
            f"[check] PASS: CA20k Rust MT={ca['rust_mt']['compute_median_ms']}ms "
            f"(C={ca['c_o3_1t']['compute_median_ms']}ms, Py={ca['python_scipy_1t']['compute_median_ms']}ms), "
            f"CA103k Rust MT={c103['rust_mt']['compute_median_ms']}ms "
            f"(1T={c103['rust_1t']['compute_median_ms']}ms vs C={c103['c_o3_1t']['compute_median_ms']}ms), "
            f"max_abs_diff={payload['parity']['max_abs_diff']:.3e}"
        )
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(args.out, 0o644)
    print(f"[bench] Wrote {args.out}")
    ca = payload["workloads"]["california_housing_20640"]
    hp = payload["workloads"]["homicide_panel_5648"]
    c103 = payload["workloads"]["california_panel_103k"]
    print(
        f"  CA20k: Rust MT={ca['engines']['rust_mt']['compute_median_ms']}ms | "
        f"Rust 1T={ca['engines']['rust_1t']['compute_median_ms']}ms | "
        f"C -O3={ca['engines']['c_o3_1t']['compute_median_ms']}ms | "
        f"Silicon={ca['engines']['silicon_1t']['compute_median_ms']}ms | "
        f"Python={ca['engines']['python_scipy_1t']['compute_median_ms']}ms | "
        f"R fixest(1T/5T)={ca['engines']['r_fixest_uniform_1t']['compute_median_ms']}/{ca['engines']['r_fixest_uniform_5t']['compute_median_ms']}ms"
    )
    if payload["stata_now_19_5"]:
        st = payload["stata_now_19_5"]
        print(
            f"  StataNow 19.5 SE: Hom1990 acreg={st['homicide_1990_acreg']['compute_median_ms']}ms "
            f"(Mata exact={st['homicide_1990_mata_exact']['compute_median_ms']}ms, diff={st['homicide_1990_mata_exact']['max_abs_diff_vs_rust']:.2e}) | "
            f"HomPanel 5.6k acreg={st['homicide_panel_5648_acreg']['compute_median_ms']}ms | "
            f"CA20k acreg={st['california_housing_20640_acreg']['compute_median_ms']}ms"
        )
    print(
        f"  HomPanel 5.6k: Rust MT={hp['engines']['rust_mt']['compute_median_ms']}ms | "
        f"Rust 1T={hp['engines']['rust_1t']['compute_median_ms']}ms | "
        f"C -O3={hp['engines']['c_o3_1t']['compute_median_ms']}ms | "
        f"Python={hp['engines']['python_scipy_1t']['compute_median_ms']}ms"
    )
    print(
        f"  CA103k (41.97M pairs): Rust MT={c103['engines']['rust_mt']['compute_median_ms']}ms | "
        f"Rust 1T={c103['engines']['rust_1t']['compute_median_ms']}ms | "
        f"C -O3={c103['engines']['c_o3_1t']['compute_median_ms']}ms"
    )
    print(f"  Global max_abs_diff={payload['parity']['max_abs_diff']:.3e}")


if __name__ == "__main__":
    main()
