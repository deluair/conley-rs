* StataNow 19.5 SE scale benchmark on 1990 California Census Block Groups (N = 20,640)
* Measures actual SSC `acreg` (Colella et al. 2019) compute-only time across 3 repeats
* Run from repository root:
*   /Applications/StataNow/StataSE.app/Contents/MacOS/stata-se -b do benchmarks/bench_stata_ca20k.do

clear all
set more off

import delimited "data/california_housing_1990.csv", asdouble clear
replace population = population / 1000.0

forvalues r = 1/3 {
    timer clear 1
    timer on 1
    qui acreg medhouseval medinc houseage averooms avebedrms population aveoccup, ///
        latitude(latitude) longitude(longitude) dist(25) spatial bartlett
    timer off 1
    qui timer list 1
    display "STATA_ACREG_CA20K_MS_" `r' "=" %12.6f (r(t1) * 1000)
}
display "STATA_ACREG_CA20K_BETA_1=" %20.15f e(b)[1,1]
display "STATA_ACREG_CA20K_SE_1="   %20.15f sqrt(e(V)[1,1])
display "STATA_ACREG_CA20K_BETA_0=" %20.15f e(b)[1,7]
display "STATA_ACREG_CA20K_SE_0="   %20.15f sqrt(e(V)[7,7])
