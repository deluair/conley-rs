# Codebase Ledger (`conley-rs`)

Authoritative architecture map, numerical conventions, verification contracts, and known gotchas for `conley-rs` (`v0.2.0` SOTA v2).

## Workspace Layout

| Path | Role |
|---|---|
| `crates/conley-core/` | Zero-dependency (`std`-only, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`) Rust econometric core |
| `crates/conley-core/src/distance.rs` | Spherical Haversine, WGS84 Vincenty, Conley rectangular, 2D Euclidean metrics; Bartlett/Uniform/Epanechnikov/BartlettProduct spatial kernels; Newey-West/BartlettCutoff/Uniform temporal kernels; sparse Dijkstra `NetworkGraph` |
| `crates/conley-core/src/linalg.rs` | Column-pivoted Householder QR (`qr_solve_pivoted`) with automatic collinearity dropping & exact leverage `h_ii`, Gauss-Jordan inversion, Jacobi symmetric eigendecomposition, `sym_inv_sqrt`, PSD eigenvalue clipping (`clip_psd_with_min`), Student-$t$ / Normal / $\chi^2$ distributions |
| `crates/conley-core/src/spatial_index.rs` | Tree-permuted SoA 3D `BallTree`, factored $O(M K + N K^2)$ multi-cutoff HAC meat accumulator with atomic chunk work-stealing (`std::thread::scope`), and Cliff & Ord (1981) Moran's $I$ diagnostic |
| `crates/conley-core/src/hdfe.rs` | Multi-way HDFE absorption with iterative singleton dropping, bipartite connected-component `df_a`, and cache-friendly column-major Gauss-Seidel alternating projections |
| `crates/conley-core/src/inference.rs` | HC0–HC3, CRV1 (Liang-Zeger), CRV2 (Bell-McCaffrey / Pustejovsky-Tipton BRL with exact $K \times K$ dual fallback for large clusters), CRV3 (MacKinnon-Nielsen-Webb 2023 Woodbury cluster jackknife), Cameron-Gelbach-Miller two-way clustering, Driscoll-Kraay (1998) SCC, Rademacher/Webb-6 wild cluster & spatial-block bootstrap, Sargan overidentification test |
| `crates/conley-core/src/scpc.rs` | Müller & Watson (2022, 2024) Spatial Correlation Robust (`SCPC`) inference with bisection $\bar{\rho}$ calibration, co-located node aggregation, spatial eigenbasis projection, Satterthwaite $\nu_{\text{eff}}$, and Student-$t$ critical values |
| `crates/conley-core/src/estimator.rs` | Integrated OLS / 2SLS / HDFE `fit_conley` entry point orchestrating all estimators and diagnostics |
| `crates/conley-core/src/binary_io.rs` | `CONLEY01` 64-byte binary header + payload codec shared across Rust, C `-O3`, Silicon ARM64+NEON, and Python |
| `crates/conley-cli/` | CLI (`conley fit` supporting RFC-4180 CSV & JSON, missing-value listwise deletion, collinearity auto-drop, full SE/diagnostic flags; `conley bench-bin --warmup W --repeats R` for zero-spawn in-process kernel timing) |
| `silicon/` | Hand-emitted standalone Apple Silicon ARM64+NEON Mach-O kernel (`build/silicon_conley`, `16,635` B, `1,484` insns, `29` `.2d` NEON ops, empty `nm -u`, ad-hoc `LC_CODE_SIGNATURE`, byte-reproducible) |
| `baselines/c/conley.c` | Symmetric strict IEEE-754 C `-O3 -mcpu=native` baseline with factored `ws_acc[k]` accumulation and in-process `CLOCK_MONOTONIC` timing |
| `data/` | Canonical real empirical datasets (`california_housing_1990.csv`, `homicide_1960_1990.csv`), compact parity fixtures (`conley_parity_500.bin`, `conley_panel_1k.bin`), `generate_data.py`, `manifest.json`, and `MANIFEST.md` |
| `benchmarks/` | `run_benchmarks.py`, `bench_stata.do`, `bench_stata_ca20k.do`, and committed `results.json` receipt |
| `tests/` | `test_binary_hygiene.py` (Mach-O, NEON, reg-31, codesign, Rust purity, zero-leak) & `test_parity.py` (4-way + R `fixest`/`sandwich`/`clubSandwich` real-data parity + malformed/NaN/singular guards) |
| `scripts/verify.sh` | Local-only 6-gate verification pipeline (zero hosted GitHub Actions) |

## Key Engineering & Numerical Invariants

1. **Factored Meat Algebra (`spatial_index.rs` & `baselines/c/conley.c`):**
   For each observation $i$, instead of executing $K(K+1)/2$ FMAs per neighbor $j > i$, the kernel accumulates $v_i = \sum_{j > i} w_{ij} s_j \in \mathbb{R}^K$ and applies one symmetric outer product $s_i v_i^T + v_i s_i^T$ per observation $i$, cutting inner-loop FLOPs from $O(M K^2)$ to $O(M K + N K^2)$ while preserving `< 1e-12` parity.
2. **Earth Radius & Incumbent Conventions:**
   - Default `conley-rs` spherical Haversine radius: `6371.0 km` (standard WGS84 mean Earth radius).
   - `fixest::vcov_conley(..., distance="spherical")` uses `6376.0 km` and a **Uniform** spatial kernel; pass `--kernel uniform --radius 6376.0` for `<= 1e-11` machine parity with `fixest`.
   - Stata SSC `acreg` (`v1.1.0`) uses an asymmetric flat-earth approximation `sqrt((111 * dlat)^2 + (111 * cos(lat_i) * dlon)^2)` and omits small-sample DoF scaling by default (and its `small` flag hits `W not found` on pure spatial cross-sections without `id()`/`time()`). Stata Mata spherical Haversine matches `conley-rs` to `<= 1e-12` when CSVs are imported with `asdouble`.
3. **Zero-Panic / Zero-Unsafe Core Contract:**
   `crates/conley-core/src` enforces `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero external crate dependencies, and zero `.unwrap()` / `.expect()` / `panic!()` calls (gated by `tests/test_binary_hygiene.py`).
4. **Local-Only CI & Hygiene:**
   No `.github/workflows/*.yml` files may be committed. All checks run locally via `./scripts/verify.sh`.
