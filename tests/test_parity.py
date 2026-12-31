"""Class A numerical parity tests across Silicon ARM64+NEON, C -O3, Pure Rust, Python, and R."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np

from data.generate_data import pack_conley_bin

ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = ROOT / "build" / "silicon_conley"
C_BIN = ROOT / "build" / "c_conley"
RUST_BIN = ROOT / "target" / "release" / "conley"
DATA_DIR = ROOT / "data"
BUILD_DIR = ROOT / "build"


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


def py_conley_oracle(raw: bytes) -> dict[str, float]:
    magic, n, k, kernel_id, time_lags, cutoff_km, radius_km, flags = struct.unpack(
        "<8sQQQQddQ", raw[:64]
    )
    assert magic == b"CONLEY01"
    off = 64
    x = np.frombuffer(raw, dtype="<f8", count=n * k, offset=off).reshape(n, k).copy()
    off += n * k * 8
    y = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    lat = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    lon = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    has_time = (flags & 2) != 0
    time_arr = np.frombuffer(raw, dtype="<i8", count=n, offset=off).copy() if has_time else None

    bread = np.linalg.inv(x.T @ x)
    beta = bread @ (x.T @ y)
    u = y - x @ beta
    sse = float(np.sum(u * u))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst
    scores = x * u[:, None]

    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = np.sin(0.5 * dlat) ** 2 + np.cos(lat_r)[:, None] * np.cos(lat_r)[None, :] * (
        np.sin(0.5 * dlon) ** 2
    )
    dists = 2.0 * radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    mask = dists <= cutoff_km
    if kernel_id == 0:
        w = np.where(mask, 1.0 - dists / cutoff_km, 0.0)
    elif kernel_id == 1:
        w = np.where(mask, 1.0, 0.0)
    else:
        w = np.where(mask, 1.0 - (dists / cutoff_km) ** 2, 0.0)

    if time_arr is not None:
        dt = np.abs(time_arr[:, None] - time_arr[None, :])
        wt = np.where(dt <= time_lags, 1.0 - dt / float(time_lags + 1), 0.0)
        w = w * wt

    dof = (n / (n - k)) if ((flags & 1) and n > k) else 1.0
    v_hc1 = dof * (bread @ (scores.T @ scores) @ bread.T)
    meat_con = scores.T @ (w @ scores)
    v_con = dof * (bread @ meat_con @ bread.T)

    out: dict[str, float] = {"R2": r2}
    for j in range(k):
        out[f"BETA_{j}"] = float(beta[j])
        out[f"SE_HC1_{j}"] = float(math.sqrt(v_hc1[j, j]))
        out[f"SE_CONLEY_{j}"] = float(math.sqrt(v_con[j, j]))
    for a_i in range(k):
        for b_i in range(a_i, k):
            out[f"V_CONLEY_{a_i}_{b_i}"] = float(v_con[a_i, b_i])
    return out


def assert_four_way_parity(bin_path: pathlib.Path, tol: float = 1e-10) -> None:
    si_kv = parse_kv(subprocess.check_output([str(SILICON_BIN), str(bin_path)], text=True))
    c_kv = parse_kv(subprocess.check_output([str(C_BIN), str(bin_path)], text=True))
    rs_kv = parse_kv(
        subprocess.check_output([str(RUST_BIN), "bench-bin", str(bin_path)], text=True)
    )
    py_kv = py_conley_oracle(bin_path.read_bytes())

    for key, ref in py_kv.items():
        for name, kv in (("silicon", si_kv), ("c", c_kv), ("rust", rs_kv)):
            diff = abs(kv[key] - ref)
            rel = diff / max(1.0, abs(ref))
            assert rel <= tol, f"{bin_path.name} {name} {key}: abs={diff:.3e} rel={rel:.3e} > {tol:.3e}"


def test_parity_spatial_panel_and_real_homicide_1990() -> None:
    assert_four_way_parity(DATA_DIR / "conley_parity_500.bin")
    assert_four_way_parity(DATA_DIR / "conley_panel_1k.bin")
    h90 = BUILD_DIR / "homicide_1990_1412.bin"
    if h90.is_file():
        assert_four_way_parity(h90, tol=1e-9)


def test_all_three_kernels_class_a_parity() -> None:
    rng = np.random.default_rng(777)
    n, k = 120, 3
    x = np.column_stack([np.ones(n), rng.normal(size=(n, k - 1))])
    lat = rng.uniform(22.0, 25.0, size=n)
    lon = rng.uniform(88.0, 91.0, size=n)
    y = 1.0 + 1.5 * x[:, 1] - 0.8 * x[:, 2] + rng.normal(scale=0.5, size=n)

    for kernel_id in (0, 1, 2):
        blob = pack_conley_bin(x, y, lat, lon, cutoff_km=160.0, kernel_id=kernel_id)
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            p = pathlib.Path(tf.name)
        try:
            p.write_bytes(blob)
            assert_four_way_parity(p)
        finally:
            p.unlink(missing_ok=True)


def test_parity_against_r_fixest_sandwich_and_clubsandwich_on_real_homicide_data() -> None:
    """Verify exact numerical parity on real US Southern county data (Messner et al. 2000)
    against R fixest (Conley + 2-way HDFE), sandwich (HC0-HC3), and clubSandwich (CRV1/CRV2)."""
    hom_csv = DATA_DIR / "homicide_1960_1990.csv"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        hom90_csv = tmp / "hom1990.csv"
        with hom_csv.open("r", encoding="utf-8", newline="") as fin, hom90_csv.open(
            "w", encoding="utf-8", newline=""
        ) as fout:
            reader = csv.DictReader(fin)
            assert reader.fieldnames is not None
            writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row["year"] == "1990":
                    writer.writerow(row)

        rs = json.loads(
            subprocess.check_output(
                [
                    str(RUST_BIN),
                    "fit",
                    "--input",
                    str(hom90_csv),
                    "--y",
                    "hrate",
                    "--x",
                    "ln_income,poverty,unemployment,divorce,gini",
                    "--intercept",
                    "--lat",
                    "lat",
                    "--lon",
                    "lon",
                    "--cutoff",
                    "150",
                    "--kernel",
                    "uniform",
                    "--distance",
                    "haversine",
                    "--radius",
                    "6376.0",
                    "--hc-suite",
                    "--cluster",
                    "sfips",
                    "--json",
                ],
                text=True,
            )
        )

        r_script = tmp / "check_real_homicide.R"
        r_script.write_text(
            f"""
suppressMessages(library(fixest))
suppressMessages(library(sandwich))
suppressMessages(library(clubSandwich))
df <- read.csv("{hom90_csv}")
m_lm <- lm(hrate ~ ln_income + poverty + unemployment + divorce + gini, data=df)
m_fe <- feols(hrate ~ ln_income + poverty + unemployment + divorce + gini, data=df)
v_con <- vcov(m_fe, vcov_conley(lat="lat", lon="lon", cutoff=150, distance="spherical", ssc=ssc(K.adj=TRUE, K.fixef="full"), vcov_fix=FALSE))
emit <- function(prefix, vec) {{
  for (i in seq_along(vec)) cat(sprintf("%s_%d=%.15f\\n", prefix, i - 1, vec[i]))
}}
emit("BETA", as.numeric(coef(m_lm)))
emit("CONLEY", as.numeric(sqrt(diag(v_con))))
emit("HC0", as.numeric(sqrt(diag(vcovHC(m_lm, type="HC0")))))
emit("HC1", as.numeric(sqrt(diag(vcovHC(m_lm, type="HC1")))))
emit("HC2", as.numeric(sqrt(diag(vcovHC(m_lm, type="HC2")))))
emit("HC3", as.numeric(sqrt(diag(vcovHC(m_lm, type="HC3")))))
emit("CRV1", as.numeric(sqrt(diag(vcovCL(m_lm, cluster=~sfips, type="HC1", cadjust=TRUE)))))
emit("CRV2", as.numeric(sqrt(diag(vcovCR(m_lm, cluster=df$sfips, type="CR2")))))
""",
            encoding="utf-8",
        )
        r_kv = parse_kv(subprocess.check_output(["Rscript", str(r_script)], text=True))

        for j in range(len(rs["beta"])):
            assert abs(rs["beta"][j] - r_kv[f"BETA_{j}"]) / max(1.0, abs(r_kv[f"BETA_{j}"])) < 1e-10
            assert (
                abs(rs["cutoffs"][0]["se"][j] - r_kv[f"CONLEY_{j}"])
                / max(1.0, abs(r_kv[f"CONLEY_{j}"]))
                < 1e-10
            )
            assert abs(rs["se_hc0"][j] - r_kv[f"HC0_{j}"]) / max(1.0, abs(r_kv[f"HC0_{j}"])) < 1e-10
            assert abs(rs["se_hc1"][j] - r_kv[f"HC1_{j}"]) / max(1.0, abs(r_kv[f"HC1_{j}"])) < 1e-10
            assert abs(rs["se_hc2"][j] - r_kv[f"HC2_{j}"]) / max(1.0, abs(r_kv[f"HC2_{j}"])) < 1e-10
            assert abs(rs["se_hc3"][j] - r_kv[f"HC3_{j}"]) / max(1.0, abs(r_kv[f"HC3_{j}"])) < 1e-10
            assert (
                abs(rs["cluster"]["se_crv1"][j] - r_kv[f"CRV1_{j}"])
                / max(1.0, abs(r_kv[f"CRV1_{j}"]))
                < 1e-10
            )
            assert (
                abs(rs["cluster"]["se_crv2"][j] - r_kv[f"CRV2_{j}"])
                / max(1.0, abs(r_kv[f"CRV2_{j}"]))
                < 1e-9
            )


def test_parity_against_r_fixest_ols_hdfe_and_iv() -> None:
    rng = np.random.default_rng(4242)
    n = 150
    fe1 = rng.integers(0, 12, size=n)
    fe2 = rng.integers(0, 8, size=n)
    lat = rng.uniform(22.0, 26.0, size=n)
    lon = rng.uniform(88.0, 92.0, size=n)
    z1 = rng.normal(size=n)
    u = rng.normal(scale=0.6, size=n) + 0.3 * np.sin(lat - 22.0)
    x1 = rng.normal(size=n)
    x_endog = 1.1 * z1 + 0.4 * x1 + 0.5 * u + rng.normal(scale=0.3, size=n)
    y_ols = 1.2 + 0.7 * x1 - 0.9 * z1 + 0.2 * fe1 - 0.15 * fe2 + u
    y_iv = 0.8 * x1 + 2.1 * x_endog + 0.2 * fe1 + u

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        csv_path = tmp / "panel_iv.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["y_ols", "y_iv", "x1", "x_endog", "z1", "lat", "lon", "fe1", "fe2"])
            for i in range(n):
                w.writerow(
                    [y_ols[i], y_iv[i], x1[i], x_endog[i], z1[i], lat[i], lon[i], int(fe1[i]), int(fe2[i])]
                )

        rs_ols = json.loads(
            subprocess.check_output(
                [
                    str(RUST_BIN),
                    "fit",
                    "--input",
                    str(csv_path),
                    "--y",
                    "y_ols",
                    "--x",
                    "x1,z1",
                    "--lat",
                    "lat",
                    "--lon",
                    "lon",
                    "--cutoff",
                    "150",
                    "--kernel",
                    "uniform",
                    "--distance",
                    "haversine",
                    "--radius",
                    "6376.0",
                    "--intercept",
                    "--json",
                ],
                text=True,
            )
        )
        rs_fe = json.loads(
            subprocess.check_output(
                [
                    str(RUST_BIN),
                    "fit",
                    "--input",
                    str(csv_path),
                    "--y",
                    "y_ols",
                    "--x",
                    "x1,z1",
                    "--fe",
                    "fe1,fe2",
                    "--lat",
                    "lat",
                    "--lon",
                    "lon",
                    "--cutoff",
                    "150",
                    "--kernel",
                    "uniform",
                    "--distance",
                    "haversine",
                    "--radius",
                    "6376.0",
                    "--json",
                ],
                text=True,
            )
        )
        rs_iv = json.loads(
            subprocess.check_output(
                [
                    str(RUST_BIN),
                    "fit",
                    "--input",
                    str(csv_path),
                    "--y",
                    "y_iv",
                    "--x",
                    "x1",
                    "--endog",
                    "x_endog",
                    "--z",
                    "z1",
                    "--fe",
                    "fe1",
                    "--lat",
                    "lat",
                    "--lon",
                    "lon",
                    "--cutoff",
                    "150",
                    "--kernel",
                    "uniform",
                    "--distance",
                    "haversine",
                    "--radius",
                    "6376.0",
                    "--json",
                ],
                text=True,
            )
        )

        r_script = tmp / "check_fixest.R"
        r_script.write_text(
            f"""
suppressMessages(library(fixest))
df <- read.csv("{csv_path}")
m_ols <- feols(y_ols ~ x1 + z1, df)
v_ols <- vcov(m_ols, vcov_conley(lat="lat", lon="lon", cutoff=150, distance="spherical", ssc=ssc(K.adj=TRUE, K.fixef="full"), vcov_fix=FALSE))
m_fe <- feols(y_ols ~ x1 + z1 | fe1 + fe2, df, fixef.tol=1e-11)
v_fe <- vcov(m_fe, vcov_conley(lat="lat", lon="lon", cutoff=150, distance="spherical", ssc=ssc(K.adj=TRUE, K.fixef="full"), vcov_fix=FALSE))
m_iv <- feols(y_iv ~ x1 | fe1 | x_endog ~ z1, df, fixef.tol=1e-11)
v_iv <- vcov(m_iv, vcov_conley(lat="lat", lon="lon", cutoff=150, distance="spherical", ssc=ssc(K.adj=TRUE, K.fixef="full"), vcov_fix=FALSE))
emit <- function(prefix, vec) {{
  for (i in seq_along(vec)) cat(sprintf("%s_%d=%.15f\\n", prefix, i - 1, vec[i]))
}}
emit("OLS_BETA", as.numeric(coef(m_ols)))
emit("OLS_SE", as.numeric(sqrt(diag(v_ols))))
emit("FE_BETA", as.numeric(coef(m_fe)))
emit("FE_SE", as.numeric(sqrt(diag(v_fe))))
emit("IV_BETA", as.numeric(coef(m_iv)[c("x1", "fit_x_endog")]))
emit("IV_SE", as.numeric(sqrt(diag(v_iv)[c("x1", "fit_x_endog")])))
""",
            encoding="utf-8",
        )
        r_kv = parse_kv(subprocess.check_output(["Rscript", str(r_script)], text=True))

        for j in range(len(rs_ols["beta"])):
            assert abs(rs_ols["beta"][j] - r_kv[f"OLS_BETA_{j}"]) < 1e-11
            assert abs(rs_ols["cutoffs"][0]["se"][j] - r_kv[f"OLS_SE_{j}"]) < 1e-11
        for j in range(len(rs_fe["beta"])):
            assert abs(rs_fe["beta"][j] - r_kv[f"FE_BETA_{j}"]) < 1e-10
            assert abs(rs_fe["cutoffs"][0]["se"][j] - r_kv[f"FE_SE_{j}"]) < 1e-10
        for j in range(len(rs_iv["beta"])):
            assert abs(rs_iv["beta"][j] - r_kv[f"IV_BETA_{j}"]) < 1e-10
            assert abs(rs_iv["cutoffs"][0]["se"][j] - r_kv[f"IV_SE_{j}"]) < 1e-10


def test_malformed_truncated_singular_and_nan_guards() -> None:
    valid_bytes = (DATA_DIR / "conley_parity_500.bin").read_bytes()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        trunc = tmp / "trunc.bin"
        trunc.write_bytes(valid_bytes[:100])

        bad_magic = tmp / "bad_magic.bin"
        bad_magic.write_bytes(b"BADMAGIC" + valid_bytes[8:])

        x_base = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
        y_base = np.array([1.0, 2.0, 3.0, 4.0])
        lat_base = np.array([23.0, 23.1, 23.2, 23.3])
        lon_base = np.array([90.0, 90.1, 90.2, 90.3])

        nan_x = tmp / "nan_x.bin"
        x_nan = x_base.copy()
        x_nan[0, 1] = float("nan")
        nan_x.write_bytes(pack_conley_bin(x_nan, y_base, lat_base, lon_base, cutoff_km=100.0))

        nan_y = tmp / "nan_y.bin"
        y_nan = y_base.copy()
        y_nan[1] = float("nan")
        nan_y.write_bytes(pack_conley_bin(x_base, y_nan, lat_base, lon_base, cutoff_km=100.0))

        nan_lat = tmp / "nan_lat.bin"
        lat_nan = lat_base.copy()
        lat_nan[2] = float("nan")
        nan_lat.write_bytes(pack_conley_bin(x_base, y_base, lat_nan, lon_base, cutoff_km=100.0))

        nan_lon = tmp / "nan_lon.bin"
        lon_nan = lon_base.copy()
        lon_nan[3] = float("nan")
        nan_lon.write_bytes(pack_conley_bin(x_base, y_base, lat_base, lon_nan, cutoff_km=100.0))

        nan_cut = tmp / "nan_cut.bin"
        nan_cut.write_bytes(
            pack_conley_bin(x_base, y_base, lat_base, lon_base, cutoff_km=float("nan"))
        )

        nan_rad = tmp / "nan_rad.bin"
        nan_rad.write_bytes(
            pack_conley_bin(
                x_base, y_base, lat_base, lon_base, cutoff_km=100.0, radius_km=float("nan")
            )
        )

        sing_bin = tmp / "singular.bin"
        x_sing = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
        sing_bin.write_bytes(pack_conley_bin(x_sing, y_base, lat_base, lon_base, cutoff_km=100.0))

        for exe in (
            [str(SILICON_BIN)],
            [str(C_BIN)],
            [str(RUST_BIN), "bench-bin"],
        ):
            for bad_path in (
                trunc,
                bad_magic,
                nan_x,
                nan_y,
                nan_lat,
                nan_lon,
                nan_cut,
                nan_rad,
                sing_bin,
            ):
                proc = subprocess.run(
                    [*exe, str(bad_path)], capture_output=True, text=True, check=False
                )
                assert proc.returncode != 0, f"{exe} accepted malformed/singular input {bad_path.name}"
