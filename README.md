# conley-rs

High-speed spatial, spatio-temporal, and network HAC econometric inference in Pure Rust (`std`-only, `#![forbid(unsafe_code)]`, zero external dependencies) paired with a standalone Apple Silicon ARM64+NEON Mach-O native kernel (`16.25 KiB`, zero `libc`, zero `libm`).

Replaces Stata `conleyreg`, `acreg`, `reg2hdfespatial`, and Müller-Watson `SCPC` workflows with Class A numerical parity (`max |diff| = 4.74e-13`).

## Estimators & Inference Surface

- **Conley (1999) Spatial & Spatio-Temporal HAC (`Bartlett`, `Uniform`, `Epanechnikov`, `BartlettProduct`):** Geodesic spherical Haversine (configurable Earth radius), WGS84 ellipsoid (Vincenty inverse), Conley rectangular projection, and 2D Euclidean distances combined multiplicatively with Newey-West Bartlett / continuous Bartlett / uniform serial-correlation lags across panel time periods, plus optional `vcov_fix` PSD eigenvalue clipping.
- **Weighted Network Shortest-Path HAC (`NetworkGraph`):** Sparse adjacency list with cutoff-pruned Dijkstra shortest-path distances per unique active node ID (`acreg`-style network correlation).
- **Multi-Way HDFE Absorption (`hdfe`) & 2SLS/IV (`acreg`):** Iterative singleton dropping across arbitrary fixed-effect dimensions, Gauss-Seidel alternating projections, exact bipartite connected-component absorbed DoF (`df_a`), structural 2SLS projection with Kleibergen-Paap/Cragg-Donald first-stage F-statistics, and instrument-projected HAC scores.
- **Ball-Tree Spatial Index & Single-Pass Multi-Cutoff Sweeps (`BallTree`):** Eliminates $O(N^2)$ distance matrices via 3D bounding-ball pruning, evaluating multiple cutoffs (e.g. `50,100,250,500` km) in a single tree traversal with `std::thread::scope` parallelism.
- **Müller & Watson (2022, 2024) Spatial Correlation Robust (`SCPC`):** Bisection calibration of isotropic spatial decay `c` to target average pairwise correlation $\bar{\rho}$, principal-component spatial eigenbasis extraction, Satterthwaite effective degrees of freedom, and calibrated Student-$t$ critical values and confidence intervals.
- **Apple Silicon ARM64+NEON Mach-O Kernel (`silicon/kernel_conley.py`):** Emits `build/silicon_conley` (`16,635` bytes, `1,484` instructions, `29` 128-bit NEON `.2d` instructions including `fmla.2d` and `movi.2d #0`, pure FP64 `sin`/`cos`/`asin` minimax polynomials, $O(N \log N)$ latitude merge sort + 3D chord pruning, `svc #0x80` direct XNU syscalls, `CNTVCT_EL0` cycle counter, empty `nm -u`, valid ad-hoc `LC_CODE_SIGNATURE`).

## Measured Scale Benchmark (`conley_scale_20k`, Apple M5)

Workload: $N = 20{,}000$ spatial locations ($20^\circ \times 20^\circ$), $K = 6$ regressors, `cutoff = 100.0` km, Bartlett spatial kernel (`benchmarks/results.json`).

**Thread-count disclosure:** Pure Rust `conley` defaults to `std::thread::available_parallelism()` (`10` threads on Apple M5, also measured at `1` thread below for direct single-core comparison); Silicon ARM64+NEON, C `-O3`, Python SciPy `cKDTree`, and R `fixest::vcov_conley` execute on `1` thread.

| Engine | Threads | Median (ms) | Peak RSS (MiB) | Speedup vs R | Speedup vs Python |
|---|---:|---:|---:|---:|---:|
| Pure Rust `std`-only (`conley bench-bin`) | 10 | 44.90 | 9.31 | 10.74x | 14.55x |
| Raw ARM64+NEON Mach-O (`build/silicon_conley`) | 1 | 135.18 | 6.86 | 3.57x | 4.83x |
| C `-O3 -mcpu=native -lm` (`build/c_conley`) | 1 | 137.37 | 6.06 | 3.51x | 4.76x |
| Pure Rust `std`-only (`--threads 1`) | 1 | 162.52 | — | 2.97x | 4.02x |
| R `fixest::feols` + `vcov_conley` | 1 | 482.41 | 110.08 | 1.00x | 1.35x |
| Python NumPy + SciPy `cKDTree` | 1 | 653.39 | 397.36 | 0.74x | 1.00x |

- **Silicon vs C (`-O3`, 1 thread each):** `1.02x` (`135.18 ms` vs `137.37 ms`).
- **Class A Numerical Parity (`conley_scale_20k`):** `max_abs_diff = 4.740e-13`, `max_rel_diff = 4.740e-13` across Silicon, C `-O3`, and Pure Rust.

## Usage

### Rust CLI

```bash
cargo build --release
./target/release/conley bench-bin data/conley_parity_500.bin
./target/release/conley fit --input panel.csv --y y --x x1,x2 --lat lat --lon lon --cutoff 50,100,250,500 --kernel bartlett --fe firm,year --time year --time-lags 2 --scpc --json
./target/release/conley fit --input iv.csv --y y --x x1 --endog treat --z instr --fe region --lat lat --lon lon --cutoff 150 --kernel uniform --vcov-fix --json
```

### Local Verification

```bash
./scripts/verify.sh
```
