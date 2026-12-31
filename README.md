# conley-rs

High-throughput Conley (1999) spatial, spatio-temporal, and network HAC econometric inference in Pure Rust (`std`-only, `#![forbid(unsafe_code)]`, zero external crate dependencies), paired with a standalone Apple Silicon ARM64+NEON Mach-O native kernel (`16.25 KiB`, zero `libc`, zero `libm`).

Replaces Stata `conleyreg`, `acreg`, `reg2hdfespatial`, and Müller–Watson `SCPC` workflows with Class A numerical parity (`max |diff| = 4.60e-14` vs symmetric C `-O3`, `5.20e-14` vs R `fixest`, `1.42e-12` vs Python SciPy, `1.87e-10` vs StataNow 19.5 SE Mata) and **399x–749x** speedups over actual StataNow 19.5 SE `acreg` on real U.S. Census and county homicide data.

## Estimators & Inference Surface

- **Conley (1999) Spatial & Spatio-Temporal HAC (`Bartlett`, `Uniform`, `Epanechnikov`, `BartlettProduct`):** Geodesic spherical Haversine (configurable Earth radius), WGS84 ellipsoid (Vincenty inverse), Conley rectangular projection, and 2D Euclidean distances combined multiplicatively with Newey-West Bartlett / continuous Bartlett / uniform serial-correlation lags across panel periods, plus `vcov_fix` PSD eigenvalue clipping.
- **Factored Tree-Permuted SoA Ball-Tree (`BallTree`):** Eliminates $O(N^2)$ distance matrices and indirect gathers via tree-permuted Structure-of-Arrays coordinates, squared-distance upper-triangle pruning, zero-trig chord-to-geodesic Haversine evaluation, and factored $O(M K + N K^2)$ score-vector accumulation (`ws_acc[k]` per observation + one $K \times K$ outer product per $i$) across single-pass multi-cutoff sweeps with `std::thread::scope` atomic chunk work-stealing.
- **Multi-Way HDFE Absorption, Pivoted QR & 2SLS/IV (`hdfe`, `linalg`, `estimator`):** Iterative singleton dropping across arbitrary fixed-effect dimensions, Gauss-Seidel alternating projections, exact bipartite connected-component `df_a`, column-pivoted Householder QR automatic collinearity dropping with exact leverage $h_{ii}$, structural 2SLS projection, first-stage partial/Cragg-Donald $F$, and Sargan overidentification $\chi^2$ test.
- **Publication-Grade Variance & Diagnostic Suite (`inference`, `scpc`):**
  - Heteroskedasticity-consistent **HC0, HC1, HC2, HC3** (MacKinnon & White 1985).
  - Cluster-robust **CRV1** (Liang-Zeger), **CRV2** (Bell-McCaffrey / Pustejovsky-Tipton BRL with exact $K \times K$ spectral dual for large clusters), **CRV3** (MacKinnon, Nielsen & Webb 2023 cluster jackknife via exact $O(K^3)$ Woodbury block downdates), and **Cameron–Gelbach–Miller (2011) two-way clustering**.
  - **Driscoll & Kraay (1998)** spatial-correlation-consistent (`SCC`) panel HAC (`xtscc`).
  - **Wild Cluster & Spatial-Block Bootstrap** (Rademacher and Webb 6-point weights, studentized wild-$t$ $p$-values and percentile CIs).
  - **Moran's $I$** residual spatial autocorrelation diagnostic (Cliff & Ord 1981 randomization variance in $O(N \log N + M)$ with zero $O(N^2)$ memory).
  - **Weighted Network Shortest-Path HAC (`NetworkGraph`):** Cutoff-pruned Dijkstra per unique active node (`acreg`-style network inference).
  - **Müller & Watson (2022, 2024) Spatial Correlation Robust (`SCPC`):** Bisection calibration of decay $c$ to target average pairwise correlation $\bar{\rho}$, co-located panel aggregation, spatial eigenbasis projection, Satterthwaite $\nu_{\text{eff}}$, and Student-$t$ critical values and CIs.
- **Robust Real-World Ingestion (`conley-cli`):** Native RFC-4180 CSV (quoted commas/escapes) and JSON array-of-objects ingestion with automatic listwise deletion of `NA`/`NaN`/`null`/`.` missing values.
- **Apple Silicon ARM64+NEON Mach-O Kernel (`silicon/kernel_conley.py`):** Byte-reproducible `build/silicon_conley` (`16,635` B, `1,484` instructions, `29` 128-bit NEON `.2d` ops, `svc #0x80` direct XNU syscalls, `CNTVCT_EL0` cycle timing, empty `nm -u`, valid ad-hoc `LC_CODE_SIGNATURE`).

## Same-Host 6-Engine Real-Data Benchmarks (Apple M4)

All timings and parity figures below are measured directly on the same **Apple M4** host (`10` logical cores, `16 GiB` RAM, macOS arm64; `rustc 1.101.0`, `Apple clang 21.0.0`, `Python 3.12.13 / NumPy 2.6.0 / SciPy`, `R 4.6.2 / fixest`, `StataNow/SE 19.5` with SSC `acreg v1.1.0`) and committed in [`benchmarks/results.json`](benchmarks/results.json). Native engines report 7-repeat in-process compute-only medians (zero spawn/I/O overhead) alongside end-to-end wall-clock medians and peak RSS.

### 1. Real 1990 California Census Block Groups (`data/california_housing_1990.csv`)

Pace & Barry (1997), $N = 20{,}640$ block groups, $K = 7$, `cutoff = 25 km`, **`13,698,380` active undirected neighbor pairs** (`1,327.4` mean neighbors/obs).

| Engine | Kernel | Threads | Compute Median (ms) | Wall Median (ms) | Peak RSS (MiB) | Compute Speedup (Rust MT) | Max $\|\Delta\|$ vs Rust |
|---|---|---:|---:|---:|---:|---:|---:|
| **Pure Rust (`conley-rs`)** | Bartlett | 10 | **31.24** | **33.57** | **12.25** | 1.00x | — |
| Symmetric C `-O3 -mcpu=native` | Bartlett | 1 | 112.00 | 115.28 | 6.73 | 3.59x | `4.60e-14` |
| Pure Rust (`--threads 1`) | Bartlett | 1 | 124.94 | 127.04 | 12.00 | 4.00x | `0.00e+00` |
| Silicon ARM64+NEON Mach-O | Bartlett | 1 | 280.03 | 281.65 | 8.08 | 8.96x | `3.63e-12` |
| Python 3.12 NumPy + SciPy `cKDTree` | Bartlett | 1 | 861.44 | 1,164.77 | 3,141.27 | **27.58x** | `1.42e-12` |
| **StataNow 19.5 SE `acreg`** | Bartlett | 1 | **23,395.00** | 23,570.82 | — | **748.9x** | `2.40e-14` ($\hat{\beta}$)* |
| **Pure Rust (`conley-rs`, `R=6376`)** | Uniform | 10 | **18.79** | **21.24** | **12.25** | 1.00x | — |
| R 4.6.2 `fixest::vcov_conley` (default) | Uniform | 5 | 39.00 | 312.63 | 108.80 | 2.08x (14.7x wall) | `5.20e-14` |
| R 4.6.2 `fixest::vcov_conley` (1T) | Uniform | 1 | 74.00 | 385.23 | 108.88 | 3.94x (18.1x wall) | `5.20e-14` |
| Pure Rust (`--threads 1`, `R=6376`) | Uniform | 1 | 81.77 | 84.65 | 12.00 | 4.35x | `0.00e+00` |

*\*Stata `acreg` v1.1.0 matches $\hat{\beta}$ to `2.40e-14` and differs on SE by `0.014%` (`0.019842` vs `0.019839`) because `acreg` approximates distance with asymmetric flat-earth `111*cos(lat_i)` rather than spherical Haversine and omits small-sample DoF scaling.*

### 2. Real U.S. Southern County Homicides (`data/homicide_1960_1990.csv`) & 103k Stress Panel

| Workload | Pure Rust MT (10T) | Pure Rust 1T | Symmetric C `-O3` (1T) | Python SciPy (1T) | StataNow 19.5 SE (1T) | Rust MT vs Stata | Rust 1T vs C `-O3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Homicide 1990** ($N=1{,}412$, 150 km, 31.8k pairs) | **0.36 ms** | **0.59 ms** | 0.62 ms | 2.02 ms | **144.0 ms** (`acreg`) / **83.0 ms** (Mata exact†) | **398.9x** (`acreg`) / **229.9x** (Mata) | **1.06x** |
| **Homicide Panel 1960–1990** ($N=5{,}648$, 150 km, $L=1$, 321.8k pairs) | **2.07 ms** | **5.43 ms** | 6.37 ms | 25.52 ms | **1,480.0 ms** (`acreg`) | **713.6x** | **1.17x** |
| **CA Panel 103k Stress** ($N=103{,}200$, 10 km, $L=1$, **41.97M pairs**) | **126.92 ms** (54.9 MiB) | **497.01 ms** | 624.83 ms | 5,716.91 ms (**10.0 GiB** RSS) | $O(N^2)$ infeasible | — | **1.26x** (MT **4.92x**, **45.0x** vs Py) |

*†StataNow 19.5 SE Mata exact spherical Haversine (`asdouble`) matches `conley-rs` with `max |diff| = 1.87e-10` (relative `1.11e-12` on `beta_0 = -168.21`).*

## Real Empirical Findings (`benchmarks/results.json`)

### Application A: 1990 California Census Housing Values (`data/california_housing_1990.csv`, $N = 20{,}640$, $R^2 = 0.5397$)

Residual Moran's $I$ at `10 km` is **`0.3811`** ($z = 581.86$, $p < 10^{-15}$), confirming severe spatial autocorrelation. Under naive heteroskedasticity-robust SEs (`HC1`/`HC3`), `PopK` (population in thousands) appears statistically significant at $p < 0.001$ ($t = 4.31$); once spatial correlation is accounted for via Conley 25–50 km, Müller–Watson SCPC, or spatial-block wild bootstrap, `PopK` loses 5% significance and `HouseAge` SEs inflate **5.35x**:

| Regressor | $\hat{\beta}$ | HC1 SE | HC3 SE | Conley 10 km | Conley 25 km | Conley 50 km | SCPC ($\bar{\rho}=0.03$) | Wild Spatial Boot ($B=499$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MedInc` | `0.53691` | `0.01060` | `0.01238` | `0.01642` | `0.01984` | `0.02238` | `0.02173` ($cv=1.984$) | `0.02280` ($p=0.002$) |
| `HouseAge` | `0.01650` | `0.00063` | `0.00068` | `0.00281` | `0.00328` | `0.00335` | `0.00246` ($cv=1.987$) | `0.00281` ($p=0.002$) |
| `AveRooms` | `-0.21174` | `0.01895` | `0.02261` | `0.03071` | `0.04085` | `0.04626` | `0.04965` ($cv=1.981$) | `0.05137` ($p=0.002$) |
| `AveBedrms` | `0.99373` | `0.10308` | `0.13284` | `0.15105` | `0.18630` | `0.20466` | `0.22252` ($cv=1.980$) | `0.22875` ($p=0.002$) |
| `PopK` | `0.02211` | `0.00513` | `0.00553` | `0.00945` | `0.01141` ($p=0.053$) | `0.01324` ($p=0.095$) | `0.01212` ($cv=2.015$) | `0.01703` ($p=0.208$) |
| `AveOccup` | `-0.00488` | `0.00114` | `0.00259` | `0.00120` | `0.00127` | `0.00137` | `0.00147` ($cv=1.982$) | `0.00113` ($p=0.002$) |

### Application B: U.S. Southern County Homicide Panel 1960–1990 (`data/homicide_1960_1990.csv`, Two-Way HDFE)

Balanced panel of `1,412` counties × `4` decades ($N = 5{,}648$, `county_id + year` FE absorbed, `df_a = 1,415`, `df_resid = 4,228`, `within R^2 = 0.00291`), comparing spatio-temporal Conley (`time_lags = 1`), state-clustered CRV1/CRV2/CRV3 ($G = 17$ states), Driscoll–Kraay SCC, SCPC, and wild state-cluster bootstrap:

| Regressor | $\hat{\beta}$ | HC1 SE | Conley 50 km | Conley 150 km | Conley 300 km | State CRV1 | State CRV2 | State CRV3 | SCPC ($\bar{\rho}=0.03$) | Wild Boot ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ln_income` | `2.3368` | `1.6271` | `1.7565` | `1.8976` | `2.0303` | `2.2987` | `2.0233` | `2.0602` | `1.9187` | `2.0064` (`0.274`) |
| `poverty` | `0.0186` | `0.0346` | `0.0359` | `0.0363` | `0.0398` | `0.0433` | `0.0379` | `0.0384` | `0.0407` | `0.0377` (`0.656`) |
| `unemployment` | `0.1158` | `0.0701` | `0.0709` | `0.0760` | `0.0795` | `0.0842` | `0.0736` | `0.0744` | `0.0716` | `0.0716` (`0.138`) |
| `divorce` | `0.1722` | `0.1783` | `0.1772` | `0.1953` | `0.1999` | `0.1243` | `0.1108` | `0.1143` | `0.1996` | `0.1036` (`0.120`) |
| `gini` | `10.1634` | `7.2854` | `7.3934` | `7.7312` | `8.0198` | `6.2999` | `5.5095` | `5.5776` | `7.5041` | `5.3198` (`0.100`) |

## Usage

```bash
cargo build --release

# 1. Real California housing OLS + multi-cutoff Conley + HC0-HC3 + Moran's I + Wild Boot + SCPC
./target/release/conley fit \
  --input data/california_housing_1990.csv \
  --y MedHouseVal --x MedInc,HouseAge,AveRooms,AveBedrms,Population,AveOccup --intercept \
  --lat Latitude --lon Longitude --cutoff 10,25,50 --kernel bartlett \
  --hc-suite --moran --wild-boot 499 --scpc --json

# 2. Real US Southern counties Two-Way HDFE + Spatio-Temporal Conley + State CRV1-CRV3 + Driscoll-Kraay
./target/release/conley fit \
  --input data/homicide_1960_1990.csv \
  --y hrate --x ln_income,poverty,unemployment,divorce,gini \
  --fe county_id,year --lat lat --lon lon --time year --time-lags 10 \
  --cutoff 50,150,300 --kernel bartlett --cluster sfips --dk-lags 10 --vcov-fix --scpc --json

# 3. In-process kernel benchmark (zero CLI spawn overhead)
./target/release/conley bench-bin build/california_housing_20640.bin --warmup 2 --repeats 7
```

## Local Verification & Data Provenance

- **Data sources & SHA-256 checksums:** See [`data/MANIFEST.md`](data/MANIFEST.md) and [`data/manifest.json`](data/manifest.json).
- **Architecture & numerical conventions:** See [`docs/CODEBASE_LEDGER.md`](docs/CODEBASE_LEDGER.md).
- **Full 6-gate local verification (zero hosted CI):**

```bash
./scripts/verify.sh
```

## Honest Limitations

- **Unweighted OLS / 2SLS only:** Analytic / probability weights (`aweight` / `pweight`) are not yet wired into `fit_conley`.
- **SCPC spatial aggregation for large $N$:** When unique spatial locations exceed `max_spatial_nodes` (default `256`), SCPC aggregates scores onto spatial grid centroids before Jacobi eigendecomposition so complexity stays $O(256^3)$ rather than $O(N^3)$.
- **Silicon ARM64+NEON kernel scope:** `build/silicon_conley` implements the core OLS + spherical Haversine Conley/panel HAC kernel on Apple Silicon (`arm64` macOS only); HDFE, 2SLS, CRV1–CRV3, SCPC, Moran's $I$, and wild bootstrap live in portable `#![forbid(unsafe_code)]` Rust (`conley-core`).
- **Stata `acreg` comparison caveat:** Stata SSC `acreg` (`v1.1.0`) uses an asymmetric flat-earth `111 * cos(lat_i)` distance formula and fails with `W not found` when `small` is passed on pure spatial cross-sections without `id()`/`time()`. Exact `<= 1e-10` StataNow parity is verified against our Mata spherical Haversine script (`benchmarks/bench_stata.do`).
