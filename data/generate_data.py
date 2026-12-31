"""Deterministic dataset generator and SHA-256 manifest verifier for conley-rs."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
MAGIC = b"CONLEY01"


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
        # AR(1) spatially correlated error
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


def build_all() -> dict[str, bytes]:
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
        "conley_scale_20k.bin": make_spatial_dataset(
            n=20000, k=6, cutoff_km=100.0, kernel_id=0, seed=2026123103, lat_span=20.0, lon_span=20.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify conley-rs binary fixtures")
    parser.add_argument("--check", action="store_true", help="Verify existing files match manifest SHA-256")
    args = parser.parse_args()

    blobs = build_all()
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
        print(f"Verified {len(manifest['files'])} fixtures in data/manifest.json.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, raw in blobs.items():
        path = DATA_DIR / name
        path.write_bytes(raw)
        entries.append(
            {
                "file": f"data/{name}",
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        print(f"Wrote data/{name} ({len(raw)} B)")
    MANIFEST_PATH.write_text(json.dumps({"files": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
