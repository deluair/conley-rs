* Same-host StataNow 19.5 SE benchmark script for conley-rs
* Measures actual SSC `acreg` (Colella et al. 2019) and exact Mata spherical Haversine Conley HAC
* Run from repository root:
*   /Applications/StataNow/StataSE.app/Contents/MacOS/stata-se -b do benchmarks/bench_stata.do

clear all
set more off

* -----------------------------------------------------------------------------
* Workload 1: US Southern Counties 1990 Cross-Section (N = 1,412, K = 6, 150 km)
* -----------------------------------------------------------------------------
import delimited "data/homicide_1960_1990.csv", asdouble clear
keep if year == 1990

* 1A. Actual SSC acreg (1 warmup + 7 timed compute-only repeats)
qui acreg hrate ln_income poverty unemployment divorce gini, ///
    latitude(lat) longitude(lon) dist(150) spatial bartlett

forvalues r = 1/7 {
    timer clear 1
    timer on 1
    qui acreg hrate ln_income poverty unemployment divorce gini, ///
        latitude(lat) longitude(lon) dist(150) spatial bartlett
    timer off 1
    qui timer list 1
    display "STATA_ACREG_1990_MS_" `r' "=" %12.6f (r(t1) * 1000)
}
display "STATA_ACREG_1990_BETA_1=" %20.15f e(b)[1,1]
display "STATA_ACREG_1990_SE_1="   %20.15f sqrt(e(V)[1,1])
display "STATA_ACREG_1990_BETA_0=" %20.15f e(b)[1,6]
display "STATA_ACREG_1990_SE_0="   %20.15f sqrt(e(V)[6,6])

* 1B. Exact StataNow Mata Spherical Haversine Conley HAC (exact parity <= 1e-11)
mata:
void conley_spherical_1990(real scalar emit_vals) {
    real colvector y, lat, lon, u, lat_r, lon_r, ux, uy, uz, c2, d, w
    real matrix X, XtX, bread, scores, meat, V
    real colvector beta
    real scalar n, k, R, cutoff, deg2rad, i, dof
    y = st_data(., "hrate")
    n = rows(y)
    X = (J(n, 1, 1), st_data(., ("ln_income", "poverty", "unemployment", "divorce", "gini")))
    k = cols(X)
    lat = st_data(., "lat")
    lon = st_data(., "lon")

    XtX = cross(X, X)
    bread = invsym(XtX)
    beta = bread * cross(X, y)
    u = y - X * beta
    scores = X :* u

    deg2rad = pi() / 180.0
    R = 6371.0
    cutoff = 150.0
    lat_r = lat * deg2rad
    lon_r = lon * deg2rad
    ux = cos(lat_r) :* cos(lon_r)
    uy = cos(lat_r) :* sin(lon_r)
    uz = sin(lat_r)

    meat = J(k, k, 0)
    for (i = 1; i <= n; i++) {
        c2 = (ux :- ux[i]):^2 + (uy :- uy[i]):^2 + (uz :- uz[i]):^2
        d = 2.0 * R * asin(rowmin((0.5 * sqrt(c2), J(n, 1, 1.0))))
        w = (1.0 :- d / cutoff) :* (d :<= cutoff)
        meat = meat + scores[i, .]' * cross(w, scores)
    }
    meat = 0.5 * (meat + meat')
    dof = n / (n - k)
    V = dof * (bread * meat * bread')
    if (emit_vals) {
        for (i = 1; i <= k; i++) {
            printf("STATA_MATA_1990_BETA_%g=%22.15f\n", i - 1, beta[i])
            printf("STATA_MATA_1990_SE_%g=%22.15f\n", i - 1, sqrt(V[i, i]))
        }
    }
}
end

mata: conley_spherical_1990(0)
forvalues r = 1/7 {
    timer clear 2
    timer on 2
    mata: conley_spherical_1990(0)
    timer off 2
    qui timer list 2
    display "STATA_MATA_1990_MS_" `r' "=" %12.6f (r(t2) * 1000)
}
mata: conley_spherical_1990(1)

* -----------------------------------------------------------------------------
* Workload 2: US Southern Counties 1960-1990 Panel (N = 5,648, K = 6, 150 km, L=1)
* -----------------------------------------------------------------------------
import delimited "data/homicide_1960_1990.csv", asdouble clear
gen t_idx = (year - 1960) / 10

* 1 warmup + 7 timed compute-only repeats of actual SSC acreg
qui acreg hrate ln_income poverty unemployment divorce gini, ///
    id(county_id) time(t_idx) latitude(lat) longitude(lon) ///
    dist(150) lag(1) spatial bartlett hac

forvalues r = 1/7 {
    timer clear 3
    timer on 3
    qui acreg hrate ln_income poverty unemployment divorce gini, ///
        id(county_id) time(t_idx) latitude(lat) longitude(lon) ///
        dist(150) lag(1) spatial bartlett hac
    timer off 3
    qui timer list 3
    display "STATA_ACREG_PANEL_MS_" `r' "=" %12.6f (r(t3) * 1000)
}
display "STATA_ACREG_PANEL_BETA_1=" %20.15f e(b)[1,1]
display "STATA_ACREG_PANEL_SE_1="   %20.15f sqrt(e(V)[1,1])
