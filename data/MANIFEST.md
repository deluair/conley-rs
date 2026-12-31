# Data Manifest (`conley-rs`)

All committed empirical datasets are public, reproducible, and verified via SHA-256 in [`data/manifest.json`](manifest.json) during `./scripts/verify.sh`.

## Canonical Real Empirical Datasets

### 1. `data/california_housing_1990.csv`

- **Source:** Pace, R. Kelley & Ronald Barry (1997), *"Sparse Spatial Autoregressions,"* Statistics & Probability Letters 33(3): 291–297; derived from the 1990 U.S. Census Summary Tape File 3A (STF3A) California block groups (distributed via Carnegie Mellon StatLib / `scikit-learn` `fetch_california_housing`).
- **Vintage:** 1990 U.S. Decennial Census (published 1997).
- **Dimensions:** `20,640` rows × `9` columns (`0` missing values).
- **File size:** `1,827,967` bytes (`1.74 MiB`).
- **SHA-256:** `e2078592ea6782b0cf2bf10814fe043477a43780cae0e585ec080bd934fe1d69`
- **Columns:** `MedInc` (median income in $10k), `HouseAge` (median house age), `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude` (degrees N, `32.54`–`41.95`), `Longitude` (degrees E, `-124.35`–`-114.31`), `MedHouseVal` (median house value in $100k, dependent variable).
- **Spatial density:** At a `25 km` spherical Haversine cutoff, there are `27,396,760` directed (`13,698,380` undirected) neighbor pairs (mean `1,327.4` neighbors per block group).

### 2. `data/homicide_1960_1990.csv`

- **Source:** Messner, S., L. Anselin, R. Baller, D. Hawkins, G. Deane & S. Tolnay (2000), *"The Spatial Patterning of County Homicide Rates: An Application of Exploratory Spatial Data Analysis,"* Journal of Quantitative Criminology 15(4): 423–450; exported directly from StataNow 19.5 SE official spatial dataset `webuse homicide_1960_1990` (`https://www.stata-press.com/data/r19/homicide_1960_1990.dta`, dataset timestamp 27 Apr 2024).
- **Vintage:** 1960, 1970, 1980, and 1990 U.S. Census decades (4-decade balanced county panel across 16 U.S. Southern states).
- **Dimensions:** `5,648` rows (`1,412` counties × `4` decades) × `22` columns (`0` missing values).
- **File size:** `1,227,143` bytes (`1.17 MiB`).
- **SHA-256:** `70d41f15d44b654f8c7f50f184b86c06ab3aca1a5b5c8340080a918acc369461`
- **Columns:** `county_id` (`_ID`), `lon` (`_CX`, `-106.24` to `-75.37`), `lat` (`_CY`, `25.49` to `40.52`), `year` (`1960`, `1970`, `1980`, `1990`), `sfips` (state FIPS), `cfips` (county FIPS), `fips`, `south`, `hrate` (homicide rate per 100,000, dependent variable), `hcount`, `population`, `ln_population`, `ln_pdensity`, `age`, `black`, `femalehead`, `divorce`, `unemployment`, `ln_income`, `poverty`, `gini`, `edeprivation`.
- **Spatial density:** At a `150 km` spherical Haversine cutoff across the full panel, there are `1,033,200` directed (`516,600` undirected) neighbor pairs (mean `182.9` neighbors per county-decade).

## Deterministic Unit Parity Fixtures

Used for compact sub-millisecond CI verification across Pure Rust, Silicon ARM64+NEON, C `-O3`, and Python brute-force oracles:

| File | Rows | Features | Cutoff (km) | Size (B) | SHA-256 |
|---|---:|---:|---:|---:|---|
| `data/conley_parity_500.bin` | 500 | 4 | 150.0 | 28,064 | `37223b8386d4f3f40709c406ef8614e328e9621a0129e2d6225e1ad5fc4a22e0` |
| `data/conley_panel_1k.bin` | 1,000 | 4 | 150.0 | 64,064 | `c2ea30ffd2c5abeda3f224c52f9bb4c37d14565a888f93bc4b68eb2ab88924f1` |

## Generated Real-Data Benchmark Workloads (`build/*.bin`, gitignored)

Built deterministically from the committed CSVs via `python3 data/generate_data.py --build-real-bins`:

- `build/homicide_1990_1412.bin`: 1990 cross-section of `homicide_1960_1990.csv` ($N = 1{,}412$, $K = 6$, `cutoff = 150 km`).
- `build/homicide_panel_5648.bin`: Full 1960–1990 panel of `homicide_1960_1990.csv` ($N = 5{,}648$, $K = 6$, `cutoff = 150 km`, `time_lags = 1`).
- `build/california_housing_20640.bin`: Full 1990 California Census block groups (`california_housing_1990.csv`, $N = 20{,}640$, $K = 7$, `cutoff = 25 km`).
- `build/california_panel_103k.bin`: 5-period spatio-temporal stress workload expanded deterministically on the `20,640` real California Census block group coordinates and covariates ($N = 103{,}200$, $K = 7$, `cutoff = 10 km`, `time_lags = 1`).
