"""Deterministic fixture generator, real-data CONLEY01 packer, and SHA-256 manifest verifier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BUILD_DIR = ROOT / "build"
MANIFEST_PATH = DATA_DIR / "manifest.json"
MAGIC = b"CONLEY01"

REAL_DATASETS = [
    "california_housing_1990.csv",
    "homicide_1960_1990.csv",
]


def pack_conley_bin(
    x: np.ndarray,
    y: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    cutoff_km: float,
    kernel_id: int = 0,
    time_lags: int = 0,
    radius_km: float = 6371.0,
    dof_adj: bool = True,
    time: np.ndarray | None = None,
) -> bytes:
    n, k = x.shape
    flags = (1 if dof_adj else 0) | (2 if time is not None else 0)
    hdr = struct.pack(
        "<8sQQQQddQ",
        MAGIC,
        n,
        k,
        kernel_id,
        time_lags,
        float(cutoff_km),
        float(radius_km),
        flags,
    )
    parts = [
        hdr,
        np.ascontiguousarray(x, dtype="<f8").tobytes(),
        np.ascontiguousarray(y, dtype="<f8").tobytes(),
        np.ascontiguousarray(lat, dtype="<f8").tobytes(),
        np.ascontiguousarray(lon, dtype="<f8").tobytes(),
    ]
    if time is not None:
        parts.append(np.ascontiguousarray(time, dtype="<i8").tobytes())
    return b"".join(parts)


def make_spatial_dataset(
    n: int,
    k: int,
    cutoff_km: float,
    kernel_id: int,
    seed: int,
    lat_span: float = 10.0,
    lon_span: float = 10.0,
    panel_periods: int = 0,
    time_lags: int = 0,
) -> bytes:
    rng = np.random.default_rng(seed)
    if panel_periods > 1:
        n_loc = n // panel_periods
        n_actual = n_loc * panel_periods
        loc_lat = rng.uniform(20.0, 20.0 + lat_span, size=n_loc)
        loc_lon = rng.uniform(86.0, 86.0 + lon_span, size=n_loc)
        loc_shock = rng.normal(0.0, 0.5, size=n_loc) + 0.4 * np.sin(loc_lat - 20.0)
        lat = np.repeat(loc_lat, panel_periods)
        lon = np.repeat(loc_lon, panel_periods)
        time = np.tile(np.arange(panel_periods, dtype=np.int64), n_loc)
        n = n_actual
        eps = np.zeros(n, dtype=np.float64)
        for i in range(n_loc):
            e = rng.normal(0.0, 0.6)
            for t in range(panel_periods):
                e = 0.55 * e + rng.normal(0.0, 0.5)
                eps[i * panel_periods + t] = e + loc_shock[i]
    else:
        lat = rng.uniform(20.0, 20.0 + lat_span, size=n)
        lon = rng.uniform(86.0, 86.0 + lon_span, size=n)
        time = None
        eps = (
            rng.normal(0.0, 0.8, size=n)
            + 0.45 * np.sin(0.8 * (lat - 20.0))
            + 0.35 * np.cos(0.8 * (lon - 86.0))
        )

    x = np.ones((n, k), dtype=np.float64)
    if k > 1:
        x_raw = rng.normal(0.0, 1.0, size=(n, k - 1))
        x_raw[:, 0] += 0.25 * (lat - 20.0 - 0.5 * lat_span)
        x[:, 1:] = x_raw
    beta_true = np.array([1.25 if j == 0 else ((-1.0) ** j) * (0.4 + 0.25 * j) for j in range(k)])
    y = x @ beta_true + eps
    return pack_conley_bin(
        x=x,
        y=y,
        lat=lat,
        lon=lon,
        cutoff_km=cutoff_km,
        kernel_id=kernel_id,
        time_lags=time_lags,
        radius_km=6371.0,
        dof_adj=True,
        time=time,
    )


def _read_csv_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_real_bins(out_dir: pathlib.Path = BUILD_DIR) -> dict[str, pathlib.Path]:
    """Pack canonical real empirical CSVs into CONLEY01 binary workloads in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, pathlib.Path] = {}

    # 1. Real 1990 California Census Block Groups (Pace & Barry 1997), N = 20,640, K = 7
    cal_rows = _read_csv_rows(DATA_DIR / "california_housing_1990.csv")
    n_cal = len(cal_rows)
    y_cal = np.array([float(r["MedHouseVal"]) for r in cal_rows], dtype=np.float64)
    x_cal = np.column_stack(
        [
            np.ones(n_cal, dtype=np.float64),
            np.array([float(r["MedInc"]) for r in cal_rows], dtype=np.float64),
            np.array([float(r["HouseAge"]) for r in cal_rows], dtype=np.float64),
            np.array([float(r["AveRooms"]) for r in cal_rows], dtype=np.float64),
            np.array([float(r["AveBedrms"]) for r in cal_rows], dtype=np.float64),
            np.array([float(r["Population"]) / 1000.0 for r in cal_rows], dtype=np.float64),
            np.array([float(r["AveOccup"]) for r in cal_rows], dtype=np.float64),
        ]
    )
    lat_cal = np.array([float(r["Latitude"]) for r in cal_rows], dtype=np.float64)
    lon_cal = np.array([float(r["Longitude"]) for r in cal_rows], dtype=np.float64)

    cal_bin = out_dir / "california_housing_20640.bin"
    cal_bin.write_bytes(
        pack_conley_bin(
            x=x_cal,
            y=y_cal,
            lat=lat_cal,
            lon=lon_cal,
            cutoff_km=25.0,
            kernel_id=0,
            time_lags=0,
            radius_km=6371.0,
            dof_adj=True,
        )
    )
    written["california_housing_20640"] = cal_bin

    # 2. Real US Southern County Homicides 1990 cross-section (Messner et al. 2000), N = 1,412, K = 6
    hom_rows = _read_csv_rows(DATA_DIR / "homicide_1960_1990.csv")
    hom_1990 = [r for r in hom_rows if int(r["year"]) == 1990]
    n_h90 = len(hom_1990)
    y_h90 = np.array([float(r["hrate"]) for r in hom_1990], dtype=np.float64)
    x_h90 = np.column_stack(
        [
            np.ones(n_h90, dtype=np.float64),
            np.array([float(r["ln_income"]) for r in hom_1990], dtype=np.float64),
            np.array([float(r["poverty"]) for r in hom_1990], dtype=np.float64),
            np.array([float(r["unemployment"]) for r in hom_1990], dtype=np.float64),
            np.array([float(r["divorce"]) for r in hom_1990], dtype=np.float64),
            np.array([float(r["gini"]) for r in hom_1990], dtype=np.float64),
        ]
    )
    lat_h90 = np.array([float(r["lat"]) for r in hom_1990], dtype=np.float64)
    lon_h90 = np.array([float(r["lon"]) for r in hom_1990], dtype=np.float64)

    h90_bin = out_dir / "homicide_1990_1412.bin"
    h90_bin.write_bytes(
        pack_conley_bin(
            x=x_h90,
            y=y_h90,
            lat=lat_h90,
            lon=lon_h90,
            cutoff_km=150.0,
            kernel_id=0,
            time_lags=0,
            radius_km=6371.0,
            dof_adj=True,
        )
    )
    written["homicide_1990_1412"] = h90_bin

    # 3. Real US Southern County Homicides 1960-1990 panel, N = 5,648, K = 6, time_lags = 1
    n_hp = len(hom_rows)
    y_hp = np.array([float(r["hrate"]) for r in hom_rows], dtype=np.float64)
    x_hp = np.column_stack(
        [
            np.ones(n_hp, dtype=np.float64),
            np.array([float(r["ln_income"]) for r in hom_rows], dtype=np.float64),
            np.array([float(r["poverty"]) for r in hom_rows], dtype=np.float64),
            np.array([float(r["unemployment"]) for r in hom_rows], dtype=np.float64),
            np.array([float(r["divorce"]) for r in hom_rows], dtype=np.float64),
            np.array([float(r["gini"]) for r in hom_rows], dtype=np.float64),
        ]
    )
    lat_hp = np.array([float(r["lat"]) for r in hom_rows], dtype=np.float64)
    lon_hp = np.array([float(r["lon"]) for r in hom_rows], dtype=np.float64)
    t_hp = np.array([(int(r["year"]) - 1960) // 10 for r in hom_rows], dtype=np.int64)

    hp_bin = out_dir / "homicide_panel_5648.bin"
    hp_bin.write_bytes(
        pack_conley_bin(
            x=x_hp,
            y=y_hp,
            lat=lat_hp,
            lon=lon_hp,
            cutoff_km=150.0,
            kernel_id=0,
            time_lags=1,
            radius_km=6371.0,
            dof_adj=True,
            time=t_hp,
        )
    )
    written["homicide_panel_5648"] = hp_bin

    # 4. Large-scale 103,200-row spatio-temporal stress workload built directly on the 20,640
    #    real California Census block group coordinates & covariates over 5 annual periods (L=1).
    periods = 5
    rng = np.random.default_rng(20261230)
    x_list = []
    y_list = []
    lat_list = []
    lon_list = []
    t_list = []
    prev_shock = np.zeros(n_cal, dtype=np.float64)
    for t in range(periods):
        drift = 1.0 + 0.025 * t
        x_t = x_cal.copy()
        x_t[:, 1] *= drift * (1.0 + rng.normal(0.0, 0.03, size=n_cal))
        x_t[:, 2] += float(t)
        prev_shock = 0.55 * prev_shock + rng.normal(0.0, 0.12, size=n_cal)
        y_t = y_cal * drift + prev_shock
        x_list.append(x_t)
        y_list.append(y_t)
        lat_list.append(lat_cal)
        lon_list.append(lon_cal)
        t_list.append(np.full(n_cal, t, dtype=np.int64))

    cal103_bin = out_dir / "california_panel_103k.bin"
    cal103_bin.write_bytes(
        pack_conley_bin(
            x=np.vstack(x_list),
            y=np.concatenate(y_list),
            lat=np.concatenate(lat_list),
            lon=np.concatenate(lon_list),
            cutoff_km=10.0,
            kernel_id=0,
            time_lags=1,
            radius_km=6371.0,
            dof_adj=True,
            time=np.concatenate(t_list),
        )
    )
    written["california_panel_103k"] = cal103_bin
    return written


def build_unit_bins() -> dict[str, bytes]:
    return {
        "conley_parity_500.bin": make_spatial_dataset(
            n=500, k=4, cutoff_km=150.0, kernel_id=0, seed=2026123101, lat_span=6.0, lon_span=6.0
        ),
        "conley_panel_1k.bin": make_spatial_dataset(
            n=1000,
            k=4,
            cutoff_km=150.0,
            kernel_id=0,
            seed=2026123102,
            lat_span=6.0,
            lon_span=6.0,
            panel_periods=5,
            time_lags=2,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify conley-rs data fixtures")
    parser.add_argument("--check", action="store_true", help="Verify committed files match manifest SHA-256")
    parser.add_argument(
        "--build-real-bins",
        action="store_true",
        help="Pack real empirical CSV datasets into build/*.bin workloads",
    )
    args = parser.parse_args()

    if args.build_real_bins:
        written = build_real_bins(BUILD_DIR)
        for name, p in written.items():
            print(f"Built {p} ({p.stat().st_size:,} B) [{name}]")
        if not args.check:
            return

    if args.check:
        if not MANIFEST_PATH.is_file():
            print("ERROR: missing data/manifest.json", file=sys.stderr)
            sys.exit(1)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for entry in manifest.get("files", []):
            rel = entry["file"]
            target = ROOT / rel
            if not target.is_file():
                print(f"ERROR: missing fixture {rel}", file=sys.stderr)
                sys.exit(1)
            raw = target.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if len(raw) != entry["size_bytes"] or sha != entry["sha256"]:
                print(f"ERROR: checksum mismatch for {rel}", file=sys.stderr)
                sys.exit(1)
        print(f"Verified {len(manifest['files'])} files in data/manifest.json.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    blobs = build_unit_bins()
    entries = []
    for name, raw in blobs.items():
        path = DATA_DIR / name
        path.write_bytes(raw)
        entries.append(
            {
                "file": f"data/{name}",
                "kind": "unit_parity_fixture",
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        print(f"Wrote data/{name} ({len(raw)} B)")

    for csv_name in REAL_DATASETS:
        path = DATA_DIR / csv_name
        if not path.is_file():
            print(f"ERROR: missing real dataset {path}", file=sys.stderr)
            sys.exit(1)
        raw = path.read_bytes()
        entries.append(
            {
                "file": f"data/{csv_name}",
                "kind": "real_empirical_csv",
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        print(f"Indexed real dataset data/{csv_name} ({len(raw)} B)")

    MANIFEST_PATH.write_text(json.dumps({"files": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
