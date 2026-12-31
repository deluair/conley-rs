//! Integrated OLS / 2SLS / Multi-way HDFE estimator with Conley (1999) spatial,
//! spatio-temporal, and weighted-network HAC variance-covariance matrices,
//! pivoted-QR rank-deficiency handling, HC0–HC3, CRV1–CRV3, Driscoll-Kraay SCC,
//! Moran's I spatial diagnostics, and Sargan overidentification tests.

use std::collections::HashMap;

use crate::distance::{DistanceMetric, NetworkGraph, SpatialKernel, TemporalKernel};
use crate::error::{ConleyError, Result};
use crate::hdfe::{absorb_hdfe, HdfeSpec};
use crate::inference::{compute_hc_vcov, compute_sargan_overid, HcType, SarganResult};
use crate::linalg::{
    clip_psd_with_min, invert_matrix, mat_mul, normal_two_sided_p, qr_solve_pivoted, sandwich,
    solve_linear, student_t_two_sided_p, xt_x, xt_y,
};
use crate::spatial_index::{BallTree, MoranResult};

/// Configuration for `fit_conley`.
#[derive(Debug, Clone)]
pub struct ConleyConfig {
    /// Spatial distance metric (`Haversine`, `Wgs84`, `Euclidean`, `RectangularConley`).
    pub distance: DistanceMetric,
    /// Spatial HAC kernel (`Bartlett`, `Uniform`, `Epanechnikov`, `BartlettProduct`).
    pub kernel: SpatialKernel,
    /// One or more spatial/network cutoffs evaluated in a single sweep.
    pub cutoffs: Vec<f64>,
    /// Optional Newey-West temporal kernel for panel spatio-temporal HAC.
    pub time_kernel: Option<TemporalKernel>,
    /// Whether to apply finite-sample DoF correction `N / (N - rank - df_a)`.
    pub dof_adj: bool,
    /// Whether to project non-PSD Conley VCEs onto the PSD cone (`fixest::vcov_fix`).
    pub vcov_fix: bool,
    /// Whether to drop singleton observations in HDFE models.
    pub drop_singletons: bool,
    /// Alternating-projection tolerance for HDFE absorption.
    pub hdfe_tol: f64,
    /// Maximum alternating-projection iterations.
    pub hdfe_max_iter: usize,
    /// Optional explicit worker thread count (`None` = auto).
    pub threads: Option<usize>,
    /// If `true`, collinear regressors are automatically detected and dropped via column-pivoted QR
    /// (matching Stata `reghdfe` / R `fixest`). If `false`, rank-deficient designs return `SingularMatrix`.
    pub allow_rank_deficient: bool,
    /// Whether to compute HC0, HC2, and HC3 leverage-adjusted standard errors alongside HC1.
    pub compute_hc_suite: bool,
    /// Whether to compute Moran's I spatial residual autocorrelation diagnostic at the first cutoff.
    pub compute_moran: bool,
}

impl Default for ConleyConfig {
    fn default() -> Self {
        Self {
            distance: DistanceMetric::default(),
            kernel: SpatialKernel::Bartlett,
            cutoffs: vec![150.0],
            time_kernel: None,
            dof_adj: true,
            vcov_fix: false,
            drop_singletons: true,
            hdfe_tol: 1e-12,
            hdfe_max_iter: 2000,
            threads: None,
            allow_rank_deficient: false,
            compute_hc_suite: false,
            compute_moran: false,
        }
    }
}

/// Complete regression & coordinate input for `fit_conley`.
#[derive(Debug, Clone)]
pub struct ConleyInput<'a> {
    /// Dependent variable vector of length `N`.
    pub y: &'a [f64],
    /// Row-major regressor matrix of shape `N x K` (exogenous + endogenous, in order).
    pub x: &'a [f64],
    /// Number of columns `K` in `x`.
    pub k: usize,
    /// Primary spatial coordinate (`lat` in degrees or `y` for Euclidean).
    pub coord_a: &'a [f64],
    /// Secondary spatial coordinate (`lon` in degrees or `x` for Euclidean).
    pub coord_b: &'a [f64],
    /// Optional panel time period per observation (`N`).
    pub time: Option<&'a [i64]>,
    /// Optional fixed-effect group ID columns (each of length `N`).
    pub fe_cols: Vec<Vec<u64>>,
    /// Optional 0-based column indices in `x` that are endogenous (for 2SLS/IV).
    pub endog_cols: Vec<usize>,
    /// Excluded instruments matrix (`N x K_z`, row-major) when `endog_cols` is non-empty.
    pub z_excl: Option<(&'a [f64], usize)>,
    /// Optional weighted network graph + node ID (`0..n_nodes`) per observation.
    pub network: Option<(&'a NetworkGraph, &'a [usize])>,
}

/// Conley HAC inference result for a single spatial/network cutoff.
#[derive(Debug, Clone)]
pub struct CutoffResult {
    /// Spatial or network distance cutoff.
    pub cutoff: f64,
    /// Raw Conley HAC variance-covariance matrix (`K x K`).
    pub vcov_raw: Vec<f64>,
    /// Final VCE matrix (`vcov_raw` or PSD-repaired if `vcov_fix = true`).
    pub vcov: Vec<f64>,
    /// Standard errors (`sqrt(diag(vcov))`, length `K`).
    pub se: Vec<f64>,
    /// Wald `t` / `z` statistics `beta / se`.
    pub t_stat: Vec<f64>,
    /// Two-sided `p`-values.
    pub p_value: Vec<f64>,
    /// `true` if negative eigenvalues were clipped when `vcov_fix = true`.
    pub was_psd_fixed: bool,
    /// Minimum eigenvalue of `vcov_raw` (`None` unless `vcov_fix` or diagnostics computed).
    pub min_eigenvalue: Option<f64>,
    /// Number of active undirected neighbor pairs (`i < j` with `w_ij > 0`).
    pub n_pairs: u64,
    /// Average spatial neighbors per observation (`2 * n_pairs / n_obs`).
    pub avg_neighbors: f64,
}

/// Full estimation output from `fit_conley`.
#[derive(Debug, Clone)]
pub struct ConleyResult {
    /// Effective number of observations after singleton dropping.
    pub n_obs: usize,
    /// Number of singleton observations dropped across FE dimensions.
    pub n_dropped_singletons: usize,
    /// Number of regressors `K`.
    pub k: usize,
    /// Numerical column rank of the design matrix (`<= k`).
    pub rank: usize,
    /// 0-based indices of collinear columns dropped via pivoted QR (`empty` when full rank).
    pub dropped_collinear: Vec<usize>,
    /// Absorbed fixed-effect degrees of freedom (`df_a`).
    pub df_a: usize,
    /// Residual degrees of freedom (`n_obs - rank - df_a`, clamped to `>= 1`).
    pub df_resid: usize,
    /// Estimated regression coefficients (`K`).
    pub beta: Vec<f64>,
    /// Embedded `K x K` bread matrix `(X_hat^T X_hat)^{-1}` (zeros for collinear columns).
    pub bread: Vec<f64>,
    /// Diagonal hat-matrix leverages `h_ii` (`n_obs`, computed when `compute_hc_suite` or QR used).
    pub leverage: Vec<f64>,
    /// Structural residuals `y_tilde - X_tilde * beta` (length `n_obs`).
    pub residuals: Vec<f64>,
    /// Model `R^2` (within `R^2` when fixed effects are present).
    pub r2_within: f64,
    /// First-stage Cragg-Donald / partial F-statistic for 2SLS models (`None` for OLS).
    pub first_stage_f: Option<f64>,
    /// Sargan overidentification chi-square test when overidentified (`K_z > K_endog`).
    pub sargan_overid: Option<SarganResult>,
    /// HC1 heteroskedasticity-robust VCE (`K x K`).
    pub vcov_hc1: Vec<f64>,
    /// HC1 standard errors (`K`).
    pub se_hc1: Vec<f64>,
    /// Optional HC0 standard errors (`K`).
    pub se_hc0: Option<Vec<f64>>,
    /// Optional HC2 leverage-adjusted standard errors (`K`).
    pub se_hc2: Option<Vec<f64>>,
    /// Optional HC3 MacKinnon-White standard errors (`K`).
    pub se_hc3: Option<Vec<f64>>,
    /// Optional Moran's I residual spatial autocorrelation test (evaluated at `cutoffs[0]`).
    pub moran: Option<MoranResult>,
    /// Spatial / network Conley HAC results, one per configured cutoff.
    pub cutoff_results: Vec<CutoffResult>,
    /// Retained observation indices (for downstream SCPC / diagnostics).
    pub kept_indices: Vec<usize>,
    /// Demeaned `X_tilde` matrix (`n_obs x k`) used for bread/scores.
    pub x_tilde: Vec<f64>,
    /// Effective instrument-projected `X_hat` (`n_obs x k`) (equals `x_tilde` for OLS).
    pub x_hat: Vec<f64>,
}

/// Estimate OLS or 2SLS/IV with optional multi-way HDFE absorption and Conley spatial/network HAC VCEs.
pub fn fit_conley(input: &ConleyInput<'_>, config: &ConleyConfig) -> Result<ConleyResult> {
    config.distance.validate()?;
    if let Some(tk) = config.time_kernel {
        tk.validate()?;
    }
    if config.cutoffs.is_empty() {
        return Err(ConleyError::InvalidParameter(
            "cutoffs cannot be empty".into(),
        ));
    }
    for &c in &config.cutoffs {
        if !c.is_finite() || c <= 0.0 {
            return Err(ConleyError::InvalidParameter(format!(
                "cutoff must be finite and > 0, got {c}"
            )));
        }
    }

    let n_raw = input.y.len();
    let k = input.k;
    if n_raw == 0 || k == 0 {
        return Err(ConleyError::DimensionMismatch("empty y or k == 0".into()));
    }
    if input.x.len() != n_raw * k {
        return Err(ConleyError::DimensionMismatch("X length != n * k".into()));
    }
    if input.coord_a.len() != n_raw || input.coord_b.len() != n_raw {
        return Err(ConleyError::DimensionMismatch(
            "coordinate lengths != n".into(),
        ));
    }
    if let Some(t) = input.time {
        if t.len() != n_raw {
            return Err(ConleyError::DimensionMismatch("time length != n".into()));
        }
    }
    if let Some((_, node_ids)) = input.network {
        if node_ids.len() != n_raw {
            return Err(ConleyError::DimensionMismatch(
                "network node_ids length != n".into(),
            ));
        }
    }

    for (i, &val) in input.y.iter().enumerate() {
        if !val.is_finite() {
            return Err(ConleyError::NonFiniteInput(format!(
                "non-finite y at index {i}"
            )));
        }
    }
    for (i, &val) in input.x.iter().enumerate() {
        if !val.is_finite() {
            return Err(ConleyError::NonFiniteInput(format!(
                "non-finite X at index {i}"
            )));
        }
    }

    let (z_raw, k_z) = match (input.endog_cols.is_empty(), input.z_excl) {
        (true, None) => (&[][..], 0usize),
        (true, Some(_)) => {
            return Err(ConleyError::InvalidParameter(
                "z_excl provided without endog_cols".into(),
            ));
        }
        (false, None) => {
            return Err(ConleyError::InvalidParameter(
                "endog_cols provided without excluded instruments z_excl".into(),
            ));
        }
        (false, Some((z, kz))) => {
            if kz < input.endog_cols.len() {
                return Err(ConleyError::InvalidParameter(
                    "underidentified 2SLS model: fewer excluded instruments than endogenous regressors".into(),
                ));
            }
            if z.len() != n_raw * kz {
                return Err(ConleyError::DimensionMismatch(
                    "z_excl length != n * k_z".into(),
                ));
            }
            for (i, &val) in z.iter().enumerate() {
                if !val.is_finite() {
                    return Err(ConleyError::NonFiniteInput(format!(
                        "non-finite z_excl at index {i}"
                    )));
                }
            }
            for &ec in &input.endog_cols {
                if ec >= k {
                    return Err(ConleyError::InvalidParameter(format!(
                        "endogenous column index {ec} >= k {k}"
                    )));
                }
            }
            (z, kz)
        }
    };

    let hdfe_spec = HdfeSpec {
        fe_cols: input.fe_cols.clone(),
        drop_singletons: config.drop_singletons,
        tol: config.hdfe_tol,
        max_iter: config.hdfe_max_iter,
    };
    let hdfe = absorb_hdfe(input.y, input.x, k, z_raw, k_z, &hdfe_spec)?;
    let n = hdfe.kept_indices.len();
    if n <= k {
        return Err(ConleyError::SingularMatrix(format!(
            "insufficient observations ({n}) for {k} regressors"
        )));
    }

    let y_tilde = &hdfe.y_tilde;
    let x_tilde = &hdfe.x_tilde;

    // OLS or 2SLS / IV estimation (Colella et al. 2019 acreg)
    let (beta, bread, x_hat, rank, dropped_collinear, leverage, first_stage_f, z_all_for_sargan) =
        if input.endog_cols.is_empty() {
            if config.allow_rank_deficient {
                let qr = qr_solve_pivoted(x_tilde, y_tilde, n, k, 1e-11)?;
                (
                    qr.beta,
                    qr.bread,
                    x_tilde.clone(),
                    qr.rank,
                    qr.dropped_cols,
                    qr.leverage,
                    None,
                    None,
                )
            } else {
                // Fast normal-equation path for full-rank benchmarks (identical to C -O3 & Silicon)
                let xtx = xt_x(x_tilde, n, k);
                let xty = xt_y(x_tilde, y_tilde, n, k);
                let beta = solve_linear(&xtx, &xty, k)?;
                let bread = invert_matrix(&xtx, k)?;
                let lev = if config.compute_hc_suite {
                    compute_leverage(x_tilde, &bread, n, k)
                } else {
                    Vec::new()
                };
                (beta, bread, x_tilde.clone(), k, Vec::new(), lev, None, None)
            }
        } else {
            // Full instrument matrix Z_all = [X_exog, Z_excl]
            let mut is_endog = vec![false; k];
            for &ec in &input.endog_cols {
                is_endog[ec] = true;
            }
            let exog_cols: Vec<usize> = (0..k).filter(|&c| !is_endog[c]).collect();
            let k_exog = exog_cols.len();
            let k_all = k_exog + k_z;
            let mut z_all = vec![0.0_f64; n * k_all];
            for i in 0..n {
                for (pos, &ec) in exog_cols.iter().enumerate() {
                    z_all[i * k_all + pos] = x_tilde[i * k + ec];
                }
                z_all[i * k_all + k_exog..i * k_all + k_all]
                    .copy_from_slice(&hdfe.z_tilde[i * k_z..(i + 1) * k_z]);
            }

            let ztz = xt_x(&z_all, n, k_all);
            let ztz_inv = invert_matrix(&ztz, k_all)?;

            // Project each column of X_tilde onto span(Z_all) -> X_hat
            let mut ztx = vec![0.0_f64; k_all * k];
            for i in 0..n {
                let zr = &z_all[i * k_all..(i + 1) * k_all];
                let xr = &x_tilde[i * k..(i + 1) * k];
                for a in 0..k_all {
                    let za = zr[a];
                    for b in 0..k {
                        ztx[a * k + b] += za * xr[b];
                    }
                }
            }
            let gamma = mat_mul(&ztz_inv, &ztx, k_all, k_all, k);
            let x_hat = mat_mul(&z_all, &gamma, n, k_all, k);

            // Second-stage normal equations
            let (beta, bread, rank, dropped_cols, lev) = if config.allow_rank_deficient {
                let qr = qr_solve_pivoted(&x_hat, y_tilde, n, k, 1e-11)?;
                (qr.beta, qr.bread, qr.rank, qr.dropped_cols, qr.leverage)
            } else {
                let xh_txh = xt_x(&x_hat, n, k);
                let xh_ty = xt_y(&x_hat, y_tilde, n, k);
                let beta = solve_linear(&xh_txh, &xh_ty, k)?;
                let bread = invert_matrix(&xh_txh, k)?;
                let lev = if config.compute_hc_suite {
                    compute_leverage(&x_hat, &bread, n, k)
                } else {
                    Vec::new()
                };
                (beta, bread, k, Vec::new(), lev)
            };

            let f_stat = compute_first_stage_f(
                x_tilde,
                k,
                &exog_cols,
                &input.endog_cols,
                &z_all,
                &x_hat,
                k_all,
                k_z,
                n,
                hdfe.df_a,
            );
            let df_overid = k_z.saturating_sub(input.endog_cols.len());
            (
                beta,
                bread,
                x_hat,
                rank,
                dropped_cols,
                lev,
                f_stat,
                if df_overid > 0 {
                    Some((z_all, k_all, df_overid))
                } else {
                    None
                },
            )
        };

    // Structural residuals u_i = y_tilde_i - x_tilde_i^T beta and scores s_i = x_hat_i * u_i
    let mut residuals = vec![0.0_f64; n];
    let mut scores = vec![0.0_f64; n * k];
    let mut sse = 0.0_f64;
    let mut sst = 0.0_f64;
    let y_mean = y_tilde.iter().sum::<f64>() / (n as f64);

    for i in 0..n {
        let xr = &x_tilde[i * k..(i + 1) * k];
        let mut yhat = 0.0_f64;
        for c in 0..k {
            yhat += xr[c] * beta[c];
        }
        let u = y_tilde[i] - yhat;
        residuals[i] = u;
        sse += u * u;
        let dy = if input.fe_cols.is_empty() {
            y_tilde[i] - y_mean
        } else {
            y_tilde[i]
        };
        sst += dy * dy;

        let xh = &x_hat[i * k..(i + 1) * k];
        let s_row = &mut scores[i * k..(i + 1) * k];
        for c in 0..k {
            s_row[c] = xh[c] * u;
        }
    }
    let r2_within = if sst > 0.0 { 1.0 - sse / sst } else { 0.0 };

    let sargan_overid = z_all_for_sargan.as_ref().and_then(|(z_all, k_all, df_ov)| {
        compute_sargan_overid(&residuals, z_all, n, *k_all, *df_ov)
    });

    let total_params = rank + hdfe.df_a;
    let df_resid = n.saturating_sub(total_params).max(1);
    let dof_scale = if config.dof_adj {
        if n > total_params {
            (n as f64) / ((n - total_params) as f64)
        } else {
            (n as f64) / (df_resid as f64)
        }
    } else {
        1.0
    };

    // HC1 VCE (always computed) and optional HC0/HC2/HC3 suite
    let meat_hc = xt_x(&scores, n, k);
    let hc1_scale = if n > total_params {
        (n as f64) / ((n - total_params) as f64)
    } else {
        1.0
    };
    let vcov_hc1 = sandwich(&bread, &meat_hc, k, hc1_scale);
    let se_hc1: Vec<f64> = (0..k)
        .map(|j| vcov_hc1[j * k + j].max(0.0).sqrt())
        .collect();

    let (se_hc0, se_hc2, se_hc3) = if config.compute_hc_suite {
        let lev_ref = if leverage.len() == n {
            leverage.clone()
        } else {
            compute_leverage(&x_hat, &bread, n, k)
        };
        let v0 = sandwich(&bread, &meat_hc, k, 1.0);
        let v2 = compute_hc_vcov(
            &x_hat,
            &residuals,
            &bread,
            &lev_ref,
            n,
            k,
            rank,
            hdfe.df_a,
            HcType::Hc2,
        )?;
        let v3 = compute_hc_vcov(
            &x_hat,
            &residuals,
            &bread,
            &lev_ref,
            n,
            k,
            rank,
            hdfe.df_a,
            HcType::Hc3,
        )?;
        let s0: Vec<f64> = (0..k).map(|j| v0[j * k + j].max(0.0).sqrt()).collect();
        let s2: Vec<f64> = (0..k).map(|j| v2[j * k + j].max(0.0).sqrt()).collect();
        let s3: Vec<f64> = (0..k).map(|j| v3[j * k + j].max(0.0).sqrt()).collect();
        (Some(s0), Some(s2), Some(s3))
    } else {
        (None, None, None)
    };

    // Filter coordinates, time, and network node IDs to kept observations
    let time_kept: Option<Vec<i64>> = input
        .time
        .map(|t| hdfe.kept_indices.iter().map(|&idx| t[idx]).collect());

    let (meats, pair_counts, moran) = if let Some((graph, node_ids)) = input.network {
        let kept_nodes: Vec<usize> = hdfe.kept_indices.iter().map(|&idx| node_ids[idx]).collect();
        let (m_list, p_cnts) = accumulate_network_meats(
            graph,
            &kept_nodes,
            &scores,
            k,
            &config.cutoffs,
            config.kernel,
            time_kept.as_deref(),
            config.time_kernel,
        )?;
        (m_list, p_cnts, None)
    } else {
        let ca: Vec<f64> = hdfe
            .kept_indices
            .iter()
            .map(|&idx| input.coord_a[idx])
            .collect();
        let cb: Vec<f64> = hdfe
            .kept_indices
            .iter()
            .map(|&idx| input.coord_b[idx])
            .collect();
        let tree = BallTree::build(config.distance, &ca, &cb)?;
        let (m_list, p_cnts) = tree.accumulate_multi_cutoff_meats_with_counts(
            &scores,
            k,
            &config.cutoffs,
            config.kernel,
            time_kept.as_deref(),
            config.time_kernel,
            config.threads,
        )?;
        let moran_res = if config.compute_moran {
            Some(tree.morans_i(&residuals, config.cutoffs[0], config.kernel)?)
        } else {
            None
        };
        (m_list, p_cnts, moran_res)
    };

    let mut is_dropped = vec![false; k];
    for &dc in &dropped_collinear {
        is_dropped[dc] = true;
    }

    let mut cutoff_results = Vec::with_capacity(config.cutoffs.len());
    for (m, &cutoff) in config.cutoffs.iter().enumerate() {
        let vcov_raw = sandwich(&bread, &meats[m], k, dof_scale);
        let (vcov, was_psd_fixed, min_ev) = if config.vcov_fix {
            let (v, fixed, mev) = clip_psd_with_min(&vcov_raw, k)?;
            (v, fixed, Some(mev))
        } else {
            (vcov_raw.clone(), false, None)
        };
        let mut se = Vec::with_capacity(k);
        let mut t_stat = Vec::with_capacity(k);
        let mut p_value = Vec::with_capacity(k);
        for j in 0..k {
            if is_dropped[j] {
                se.push(f64::NAN);
                t_stat.push(f64::NAN);
                p_value.push(f64::NAN);
                continue;
            }
            let vjj = vcov[j * k + j];
            let sej = if vjj >= 0.0 { vjj.sqrt() } else { f64::NAN };
            let tj = if sej > 0.0 && sej.is_finite() {
                beta[j] / sej
            } else {
                f64::NAN
            };
            let pj = if tj.is_finite() {
                if config.dof_adj {
                    student_t_two_sided_p(tj, df_resid as f64)
                } else {
                    normal_two_sided_p(tj)
                }
            } else {
                f64::NAN
            };
            se.push(sej);
            t_stat.push(tj);
            p_value.push(pj);
        }
        let n_pairs = pair_counts[m];
        let avg_neighbors = (2.0 * (n_pairs as f64)) / (n as f64);
        cutoff_results.push(CutoffResult {
            cutoff,
            vcov_raw,
            vcov,
            se,
            t_stat,
            p_value,
            was_psd_fixed,
            min_eigenvalue: min_ev,
            n_pairs,
            avg_neighbors,
        });
    }

    Ok(ConleyResult {
        n_obs: n,
        n_dropped_singletons: hdfe.n_dropped_singletons,
        k,
        rank,
        dropped_collinear,
        df_a: hdfe.df_a,
        df_resid,
        beta,
        bread,
        leverage,
        residuals,
        r2_within,
        first_stage_f,
        sargan_overid,
        vcov_hc1,
        se_hc1,
        se_hc0,
        se_hc2,
        se_hc3,
        moran,
        cutoff_results,
        kept_indices: hdfe.kept_indices,
        x_tilde: hdfe.x_tilde,
        x_hat,
    })
}

fn compute_leverage(x: &[f64], bread: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut lev = vec![0.0_f64; n];
    for i in 0..n {
        let row = &x[i * k..(i + 1) * k];
        let mut hii = 0.0_f64;
        for a in 0..k {
            let xa = row[a];
            let mut acc = 0.0_f64;
            for b in 0..k {
                acc += bread[a * k + b] * row[b];
            }
            hii += xa * acc;
        }
        lev[i] = hii.clamp(0.0, 1.0);
    }
    lev
}

#[allow(clippy::too_many_arguments)]
fn compute_first_stage_f(
    x_tilde: &[f64],
    k: usize,
    exog_cols: &[usize],
    endog_cols: &[usize],
    z_all: &[f64],
    x_hat: &[f64],
    k_all: usize,
    k_z: usize,
    n: usize,
    df_a: usize,
) -> Option<f64> {
    if endog_cols.is_empty() || n <= k_all + df_a {
        return None;
    }
    let k_exog = exog_cols.len();
    let mut x_exog = vec![0.0_f64; n * k_exog];
    for i in 0..n {
        for (pos, &ec) in exog_cols.iter().enumerate() {
            x_exog[i * k_exog + pos] = x_tilde[i * k + ec];
        }
    }
    let exog_inv = if k_exog > 0 {
        invert_matrix(&xt_x(&x_exog, n, k_exog), k_exog).ok()
    } else {
        None
    };

    let mut f_sum = 0.0_f64;
    for &ec in endog_cols {
        let mut rss_full = 0.0_f64;
        let mut y_endog = Vec::with_capacity(n);
        for i in 0..n {
            let val = x_tilde[i * k + ec];
            let res = val - x_hat[i * k + ec];
            rss_full += res * res;
            y_endog.push(val);
        }
        let rss_restr = if let Some(ref inv) = exog_inv {
            let xty = xt_y(&x_exog, &y_endog, n, k_exog);
            let b_ex = mat_mul(inv, &xty, k_exog, k_exog, 1);
            let mut s = 0.0_f64;
            for i in 0..n {
                let mut pred = 0.0_f64;
                for p in 0..k_exog {
                    pred += x_exog[i * k_exog + p] * b_ex[p];
                }
                let r = y_endog[i] - pred;
                s += r * r;
            }
            s
        } else {
            y_endog.iter().map(|v| v * v).sum()
        };
        if rss_full <= 0.0 {
            return None;
        }
        let df_num = k_z as f64;
        let df_den = (n - k_all - df_a) as f64;
        let f_col = ((rss_restr - rss_full) / df_num) / (rss_full / df_den);
        f_sum += f_col;
    }
    let _ = z_all;
    Some(f_sum / (endog_cols.len() as f64))
}

#[allow(clippy::too_many_arguments)]
fn accumulate_network_meats(
    graph: &NetworkGraph,
    node_ids: &[usize],
    scores: &[f64],
    k: usize,
    cutoffs: &[f64],
    kernel: SpatialKernel,
    time: Option<&[i64]>,
    time_kernel: Option<TemporalKernel>,
) -> Result<(Vec<Vec<f64>>, Vec<u64>)> {
    let n = node_ids.len();
    let max_cutoff = cutoffs.iter().copied().fold(0.0_f64, f64::max);

    let mut node_obs: HashMap<usize, Vec<usize>> = HashMap::new();
    for (obs_idx, &nid) in node_ids.iter().enumerate() {
        if nid >= graph.num_nodes() {
            return Err(ConleyError::DimensionMismatch(format!(
                "observation {obs_idx} node_id {nid} >= graph.num_nodes() {}",
                graph.num_nodes()
            )));
        }
        node_obs.entry(nid).or_default().push(obs_idx);
    }

    let mut unique_nodes: Vec<usize> = node_obs.keys().copied().collect();
    unique_nodes.sort_unstable();

    let m_cutoffs = cutoffs.len();
    let kk = k * k;
    let mut meats = vec![vec![0.0_f64; kk]; m_cutoffs];
    let mut pair_counts = vec![0u64; m_cutoffs];

    for &src_node in &unique_nodes {
        let reached = graph.shortest_paths_within_cutoff(src_node, max_cutoff)?;
        let obs_src = &node_obs[&src_node];
        for &(dst_node, dist_sd) in &reached {
            if dst_node < src_node {
                continue;
            }
            let Some(obs_dst) = node_obs.get(&dst_node) else {
                continue;
            };
            if src_node == dst_node {
                for (pos_a, &i) in obs_src.iter().enumerate() {
                    let si = &scores[i * k..(i + 1) * k];
                    for dst in &mut meats {
                        for a in 0..k {
                            for b in a..k {
                                dst[a * k + b] += si[a] * si[b];
                            }
                        }
                    }
                    for &j in &obs_src[(pos_a + 1)..] {
                        let wt = match (time, time_kernel) {
                            (Some(t), Some(tk)) => tk.weight(t[i].abs_diff(t[j])),
                            _ => 1.0,
                        };
                        if wt <= 0.0 {
                            continue;
                        }
                        let sj = &scores[j * k..(j + 1) * k];
                        for (m, dst) in meats.iter_mut().enumerate() {
                            pair_counts[m] += 1;
                            for a in 0..k {
                                for b in a..k {
                                    dst[a * k + b] += wt * (si[a] * sj[b] + sj[a] * si[b]);
                                }
                            }
                        }
                    }
                }
            } else {
                for &i in obs_src {
                    let si = &scores[i * k..(i + 1) * k];
                    for &j in obs_dst {
                        let wt = match (time, time_kernel) {
                            (Some(t), Some(tk)) => tk.weight(t[i].abs_diff(t[j])),
                            _ => 1.0,
                        };
                        if wt <= 0.0 {
                            continue;
                        }
                        let sj = &scores[j * k..(j + 1) * k];
                        for (m, &c) in cutoffs.iter().enumerate() {
                            let w = kernel.weight(dist_sd, c) * wt;
                            if w <= 0.0 {
                                continue;
                            }
                            pair_counts[m] += 1;
                            let dst = &mut meats[m];
                            for a in 0..k {
                                for b in a..k {
                                    dst[a * k + b] += w * (si[a] * sj[b] + sj[a] * si[b]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let _ = n;
    for meat in &mut meats {
        for a in 0..k {
            for b in 0..a {
                meat[a * k + b] = meat[b * k + a];
            }
        }
    }
    Ok((meats, pair_counts))
}
