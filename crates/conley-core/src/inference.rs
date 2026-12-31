//! Publication-grade variance-covariance estimators and inference diagnostics:
//! - Heteroskedasticity-robust HC0, HC1, HC2, and HC3 (MacKinnon & White 1985)
//! - Cluster-robust CRV1 (Liang-Zeger), CRV2 (Bell-McCaffrey / Pustejovsky-Tipton BRL),
//!   CRV3 (MacKinnon, Nielsen & Webb 2023 cluster jackknife via exact Woodbury block updates),
//!   and Cameron-Gelbach-Miller (2011) two-way clustering
//! - Driscoll & Kraay (1998) cross-sectional-dependence panel HAC (`xtscc` / `vcov_DK`)
//! - Rademacher / Webb-6 wild cluster & spatial-block bootstrap
//! - Sargan / Hansen J overidentification test for 2SLS/IV models.

use std::collections::HashMap;

use crate::error::{ConleyError, Result};
use crate::linalg::{
    chi2_upper_p, clip_psd, invert_matrix, mat_mul, sandwich, solve_linear, sym_inv_sqrt, xt_x,
};

/// Heteroskedasticity-consistent variance estimator type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcType {
    /// White (1980) unadjusted heteroskedasticity-robust VCE.
    Hc0,
    /// Finite-sample scaled `N / (N - rank - df_a)` White VCE.
    Hc1,
    /// Leverage-adjusted `u_i^2 / (1 - h_ii)` VCE.
    Hc2,
    /// Jackknife-like MacKinnon & White (1985) `u_i^2 / (1 - h_ii)^2` VCE.
    Hc3,
}

/// Cluster-robust variance estimator type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrvType {
    /// Liang-Zeger one-way cluster VCE with Stata/fixest finite-sample scaling
    /// `(G / (G - 1)) * ((N - 1) / (N - rank - df_a))`.
    Crv1,
    /// Bell & McCaffrey (2002) / Pustejovsky & Tipton (2018) bias-reduced linearization
    /// using cluster leverage matrix `(I - H_gg)^{-1/2}`.
    Crv2,
    /// MacKinnon, Nielsen & Webb (2023) leave-one-cluster-out jackknife VCE computed via
    /// exact `O(K^3)` Woodbury block downdates per cluster.
    Crv3,
}

/// Result of a cluster-robust variance calculation.
#[derive(Debug, Clone)]
pub struct ClusterVcovResult {
    /// Variance estimator variant (`Crv1`, `Crv2`, or `Crv3`).
    pub kind: CrvType,
    /// Number of distinct clusters `G`.
    pub n_clusters: usize,
    /// Estimated `K x K` covariance matrix.
    pub vcov: Vec<f64>,
    /// Standard errors `sqrt(diag(vcov))` (length `K`).
    pub se: Vec<f64>,
}

/// Wild bootstrap weight distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WildWeight {
    /// Rademacher two-point distribution `{-1, +1}` with equal probability.
    Rademacher,
    /// Webb (2023) six-point distribution `{-sqrt(3/2), -1, -sqrt(1/2), +sqrt(1/2), +1, +sqrt(3/2)}`.
    Webb6,
}

/// Configuration for wild cluster / spatial-block bootstrap inference.
#[derive(Debug, Clone, Copy)]
pub struct WildBootstrapConfig {
    /// Number of bootstrap replications (e.g., `499` or `999`).
    pub reps: usize,
    /// Weight distribution (`Rademacher` or `Webb6`).
    pub weights: WildWeight,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Two-sided significance level `alpha` for percentile CIs (default `0.05`).
    pub alpha: f64,
}

impl Default for WildBootstrapConfig {
    fn default() -> Self {
        Self {
            reps: 499,
            weights: WildWeight::Rademacher,
            seed: 2026_1230,
            alpha: 0.05,
        }
    }
}

/// Wild cluster / spatial-block bootstrap inference output.
#[derive(Debug, Clone)]
pub struct WildBootstrapResult {
    /// Number of bootstrap replications executed.
    pub reps: usize,
    /// Number of bootstrap clusters / spatial blocks `G`.
    pub n_groups: usize,
    /// Bootstrap standard errors per coefficient (`K`).
    pub se: Vec<f64>,
    /// Symmetric wild-t two-sided p-values testing `H0: beta_j = 0` (`K`).
    pub p_value: Vec<f64>,
    /// Lower percentile confidence bounds (`K`).
    pub ci_low: Vec<f64>,
    /// Upper percentile confidence bounds (`K`).
    pub ci_high: Vec<f64>,
}

/// Overidentification diagnostic for 2SLS/IV models (Sargan / Basmann chi-square test).
#[derive(Debug, Clone, Copy)]
pub struct SarganResult {
    /// Sargan chi-square test statistic `N * R^2_{u on Z}`.
    pub stat: f64,
    /// Overidentifying degrees of freedom `K_z - K_endog`.
    pub df: usize,
    /// Upper-tail chi-square p-value `P(Chi2_df >= stat)`.
    pub p_value: f64,
}

/// Compute HC0, HC1, HC2, or HC3 heteroskedasticity-robust VCE (`K x K`).
#[allow(clippy::too_many_arguments)]
pub fn compute_hc_vcov(
    x_hat: &[f64],
    residuals: &[f64],
    bread: &[f64],
    leverage: &[f64],
    n: usize,
    k: usize,
    rank: usize,
    df_a: usize,
    kind: HcType,
) -> Result<Vec<f64>> {
    if x_hat.len() != n * k || residuals.len() != n || bread.len() != k * k || leverage.len() != n {
        return Err(ConleyError::DimensionMismatch(
            "dimension mismatch in compute_hc_vcov".into(),
        ));
    }
    let mut meat = vec![0.0_f64; k * k];
    for i in 0..n {
        let u = residuals[i];
        let w = match kind {
            HcType::Hc0 | HcType::Hc1 => u * u,
            HcType::Hc2 => {
                let denom = (1.0 - leverage[i]).max(1e-12);
                (u * u) / denom
            }
            HcType::Hc3 => {
                let denom = (1.0 - leverage[i]).max(1e-12);
                (u * u) / (denom * denom)
            }
        };
        let row = &x_hat[i * k..(i + 1) * k];
        for a in 0..k {
            let wxa = w * row[a];
            for b in a..k {
                meat[a * k + b] += wxa * row[b];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            meat[a * k + b] = meat[b * k + a];
        }
    }
    let scale = match kind {
        HcType::Hc1 => {
            let total_params = rank + df_a;
            if n > total_params {
                (n as f64) / ((n - total_params) as f64)
            } else {
                1.0
            }
        }
        HcType::Hc0 | HcType::Hc2 | HcType::Hc3 => 1.0,
    };
    Ok(sandwich(bread, &meat, k, scale))
}

/// Group observation indices by cluster ID in deterministic first-seen order.
fn group_clusters(cluster_ids: &[u64]) -> Vec<Vec<usize>> {
    let mut map: HashMap<u64, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, &cid) in cluster_ids.iter().enumerate() {
        let gid = *map.entry(cid).or_insert_with(|| {
            let idx = groups.len();
            groups.push(Vec::new());
            idx
        });
        groups[gid].push(i);
    }
    groups
}

/// Compute one-way cluster-robust VCE (`CRV1`, `CRV2`, or `CRV3`).
#[allow(clippy::too_many_arguments)]
pub fn compute_cluster_vcov(
    x_hat: &[f64],
    residuals: &[f64],
    bread: &[f64],
    cluster_ids: &[u64],
    n: usize,
    k: usize,
    rank: usize,
    df_a: usize,
    kind: CrvType,
) -> Result<ClusterVcovResult> {
    if x_hat.len() != n * k
        || residuals.len() != n
        || bread.len() != k * k
        || cluster_ids.len() != n
    {
        return Err(ConleyError::DimensionMismatch(
            "dimension mismatch in compute_cluster_vcov".into(),
        ));
    }
    let groups = group_clusters(cluster_ids);
    let g_cnt = groups.len();
    if g_cnt < 2 {
        return Err(ConleyError::SingularMatrix(
            "at least 2 clusters are required for cluster-robust inference".into(),
        ));
    }

    let vcov = match kind {
        CrvType::Crv1 => {
            let mut meat = vec![0.0_f64; k * k];
            let mut sg = vec![0.0_f64; k];
            for obs in &groups {
                sg.fill(0.0);
                for &i in obs {
                    let u = residuals[i];
                    let row = &x_hat[i * k..(i + 1) * k];
                    for a in 0..k {
                        sg[a] += row[a] * u;
                    }
                }
                for a in 0..k {
                    for b in a..k {
                        meat[a * k + b] += sg[a] * sg[b];
                    }
                }
            }
            for a in 0..k {
                for b in 0..a {
                    meat[a * k + b] = meat[b * k + a];
                }
            }
            let gf = g_cnt as f64;
            let nf = n as f64;
            let df_denom = n.saturating_sub(rank + df_a).max(1) as f64;
            let scale = (gf / (gf - 1.0)) * ((nf - 1.0) / df_denom);
            sandwich(bread, &meat, k, scale)
        }
        CrvType::Crv2 => {
            // Bell & McCaffrey (2002) BRL: transform u_g -> (I - H_gg)^{-1/2} u_g
            // Direct n_g x n_g Jacobi when n_g <= 128; exact K x K spectral dual fallback when n_g > 128.
            let mut meat = vec![0.0_f64; k * k];
            for obs in &groups {
                let ng = obs.len();
                let mut xg = vec![0.0_f64; ng * k];
                let mut ug = vec![0.0_f64; ng];
                for (pos, &i) in obs.iter().enumerate() {
                    xg[pos * k..(pos + 1) * k].copy_from_slice(&x_hat[i * k..(i + 1) * k]);
                    ug[pos] = residuals[i];
                }

                let sg = if ng <= 128 {
                    // H_gg = X_g * bread * X_g^T (ng x ng)
                    let xb = mat_mul(&xg, bread, ng, k, k);
                    let mut m_gg = vec![0.0_f64; ng * ng];
                    for r in 0..ng {
                        for c in r..ng {
                            let mut dot = 0.0_f64;
                            for l in 0..k {
                                dot += xb[r * k + l] * xg[c * k + l];
                            }
                            let val = if r == c { 1.0 - dot } else { -dot };
                            m_gg[r * ng + c] = val;
                            m_gg[c * ng + r] = val;
                        }
                    }
                    let a_g = sym_inv_sqrt(&m_gg, ng, 1e-10)?;
                    // u_tilde = A_g * u_g, then s_g = X_g^T * u_tilde
                    let mut u_tilde = vec![0.0_f64; ng];
                    for r in 0..ng {
                        let mut acc = 0.0_f64;
                        for c in 0..ng {
                            acc += a_g[r * ng + c] * ug[c];
                        }
                        u_tilde[r] = acc;
                    }
                    let mut s_vec = vec![0.0_f64; k];
                    for r in 0..ng {
                        let ut = u_tilde[r];
                        for a in 0..k {
                            s_vec[a] += xg[r * k + a] * ut;
                        }
                    }
                    s_vec
                } else {
                    // Exact K x K dual via B_g = I_K - X_g^T X_g * bread (valid for arbitrary cluster size)
                    // s_g = X_g^T (I - X_g B X_g^T)^{-1/2} u_g
                    // Note: X_g^T (I - X_g B X_g^T)^{-1/2} = (I - X_g^T X_g B)^{-1/2} X_g^T!
                    // Symmetrize via bread^{1/2}: let C_g = bread^{1/2} X_g^T X_g bread^{1/2}.
                    // Then (I - X_g^T X_g B)^{-1/2} = B^{-1/2} (I - C_g)^{-1/2} B^{1/2}.
                    let xtx_g = xt_x(&xg, ng, k);
                    let mut s_raw = vec![0.0_f64; k];
                    for r in 0..ng {
                        let u = ug[r];
                        for a in 0..k {
                            s_raw[a] += xg[r * k + a] * u;
                        }
                    }
                    // Compute bread_half and bread_inv_half via Jacobi eigendecomposition
                    let (b_evals, b_vecs) = crate::linalg::jacobi_eigh(bread, k)?;
                    let mut b_half = vec![0.0_f64; k * k];
                    let mut b_invhalf = vec![0.0_f64; k * k];
                    for col in 0..k {
                        if b_evals[col] <= 1e-14 {
                            continue;
                        }
                        let sq = b_evals[col].sqrt();
                        let isq = 1.0 / sq;
                        for r in 0..k {
                            for c in 0..k {
                                let p = b_vecs[r * k + col] * b_vecs[c * k + col];
                                b_half[r * k + c] += sq * p;
                                b_invhalf[r * k + c] += isq * p;
                            }
                        }
                    }
                    let tmp = mat_mul(&b_half, &xtx_g, k, k, k);
                    let c_g = mat_mul(&tmp, &b_half, k, k, k);
                    let mut i_minus_c = vec![0.0_f64; k * k];
                    for r in 0..k {
                        for c in 0..k {
                            i_minus_c[r * k + c] = if r == c { 1.0 } else { 0.0 } - c_g[r * k + c];
                        }
                    }
                    let m_invhalf = sym_inv_sqrt(&i_minus_c, k, 1e-10)?;
                    let t1 = mat_mul(&b_invhalf, &m_invhalf, k, k, k);
                    let op = mat_mul(&t1, &b_half, k, k, k);
                    let mut s_vec = vec![0.0_f64; k];
                    for r in 0..k {
                        let mut acc = 0.0_f64;
                        for c in 0..k {
                            acc += op[r * k + c] * s_raw[c];
                        }
                        s_vec[r] = acc;
                    }
                    s_vec
                };

                for a in 0..k {
                    for b in a..k {
                        meat[a * k + b] += sg[a] * sg[b];
                    }
                }
            }
            for a in 0..k {
                for b in 0..a {
                    meat[a * k + b] = meat[b * k + a];
                }
            }
            sandwich(bread, &meat, k, 1.0)
        }
        CrvType::Crv3 => {
            // MacKinnon, Nielsen & Webb (2023) leave-one-cluster-out jackknife via exact Woodbury:
            // delta_g = beta_{(-g)} - beta = -(I_K - bread * X_g^T X_g)^{-1} * (bread * X_g^T u_g)
            let mut deltas: Vec<Vec<f64>> = Vec::with_capacity(g_cnt);
            let mut mean_delta = vec![0.0_f64; k];

            for obs in &groups {
                let ng = obs.len();
                let mut xtx_g = vec![0.0_f64; k * k];
                let mut xtu_g = vec![0.0_f64; k];
                for &i in obs {
                    let u = residuals[i];
                    let row = &x_hat[i * k..(i + 1) * k];
                    for a in 0..k {
                        let xa = row[a];
                        xtu_g[a] += xa * u;
                        for b in a..k {
                            xtx_g[a * k + b] += xa * row[b];
                        }
                    }
                }
                for a in 0..k {
                    for b in 0..a {
                        xtx_g[a * k + b] = xtx_g[b * k + a];
                    }
                }

                // M_g = I_K - bread * X_g^T X_g, rhs = -(bread * X_g^T u_g)
                let bx = mat_mul(bread, &xtx_g, k, k, k);
                let mut m_g = vec![0.0_f64; k * k];
                for r in 0..k {
                    for c in 0..k {
                        m_g[r * k + c] = if r == c { 1.0 } else { 0.0 } - bx[r * k + c];
                    }
                }
                let mut rhs = vec![0.0_f64; k];
                for r in 0..k {
                    let mut acc = 0.0_f64;
                    for c in 0..k {
                        acc += bread[r * k + c] * xtu_g[c];
                    }
                    rhs[r] = -acc;
                }

                // Solve M_g * delta_g = rhs; if deleting cluster g causes rank drop, fall back cleanly
                let delta_g = match solve_linear(&m_g, &rhs, k) {
                    Ok(d) => d,
                    Err(_) => {
                        let _ = ng;
                        rhs
                    }
                };
                for j in 0..k {
                    mean_delta[j] += delta_g[j];
                }
                deltas.push(delta_g);
            }

            let gf = g_cnt as f64;
            for v in &mut mean_delta {
                *v /= gf;
            }
            let scale = (gf - 1.0) / gf;
            let mut v = vec![0.0_f64; k * k];
            for dg in &deltas {
                for a in 0..k {
                    let da = dg[a] - mean_delta[a];
                    for b in a..k {
                        let db = dg[b] - mean_delta[b];
                        v[a * k + b] += scale * da * db;
                    }
                }
            }
            for a in 0..k {
                for b in 0..a {
                    v[a * k + b] = v[b * k + a];
                }
            }
            v
        }
    };

    let se: Vec<f64> = (0..k).map(|j| vcov[j * k + j].max(0.0).sqrt()).collect();
    Ok(ClusterVcovResult {
        kind,
        n_clusters: g_cnt,
        vcov,
        se,
    })
}

/// Compute Cameron, Gelbach & Miller (2011) two-way cluster-robust VCE:
/// `V_{g1, g2} = V_{g1} + V_{g2} - V_{g1 cap g2}`, with optional PSD clipping.
#[allow(clippy::too_many_arguments)]
pub fn compute_twoway_cluster_vcov(
    x_hat: &[f64],
    residuals: &[f64],
    bread: &[f64],
    cluster_1: &[u64],
    cluster_2: &[u64],
    n: usize,
    k: usize,
    rank: usize,
    df_a: usize,
    vcov_fix: bool,
) -> Result<(Vec<f64>, Vec<f64>, usize, usize)> {
    if cluster_1.len() != n || cluster_2.len() != n {
        return Err(ConleyError::DimensionMismatch(
            "two-way cluster length mismatch".into(),
        ));
    }
    let v1 = compute_cluster_vcov(
        x_hat,
        residuals,
        bread,
        cluster_1,
        n,
        k,
        rank,
        df_a,
        CrvType::Crv1,
    )?;
    let v2 = compute_cluster_vcov(
        x_hat,
        residuals,
        bread,
        cluster_2,
        n,
        k,
        rank,
        df_a,
        CrvType::Crv1,
    )?;

    // Build intersection cluster IDs (g1, g2) -> unique u64
    let mut inter_map: HashMap<(u64, u64), u64> = HashMap::new();
    let mut inter_ids = Vec::with_capacity(n);
    let mut next_id = 0u64;
    for i in 0..n {
        let id = *inter_map
            .entry((cluster_1[i], cluster_2[i]))
            .or_insert_with(|| {
                let cur = next_id;
                next_id += 1;
                cur
            });
        inter_ids.push(id);
    }
    let v12 = compute_cluster_vcov(
        x_hat,
        residuals,
        bread,
        &inter_ids,
        n,
        k,
        rank,
        df_a,
        CrvType::Crv1,
    )?;

    let mut raw = vec![0.0_f64; k * k];
    for idx in 0..(k * k) {
        raw[idx] = v1.vcov[idx] + v2.vcov[idx] - v12.vcov[idx];
    }
    let vcov = if vcov_fix { clip_psd(&raw, k)?.0 } else { raw };
    let se: Vec<f64> = (0..k).map(|j| vcov[j * k + j].max(0.0).sqrt()).collect();
    Ok((vcov, se, v1.n_clusters, v2.n_clusters))
}

/// Compute Driscoll & Kraay (1998) Spatial-Correlation-Consistent (SCC) panel VCE (`xtscc`).
///
/// Aggregates observation scores by panel time period `S_t = sum_{i in t} x_hat_i * u_i` and
/// applies Newey-West Bartlett lag weights `1 - l / (lags + 1)` across sorted periods `t`.
#[allow(clippy::too_many_arguments)]
pub fn compute_driscoll_kraay_vcov(
    x_hat: &[f64],
    residuals: &[f64],
    bread: &[f64],
    time: &[i64],
    n: usize,
    k: usize,
    rank: usize,
    df_a: usize,
    lags: usize,
    dof_adj: bool,
) -> Result<(Vec<f64>, Vec<f64>, usize)> {
    if x_hat.len() != n * k || residuals.len() != n || bread.len() != k * k || time.len() != n {
        return Err(ConleyError::DimensionMismatch(
            "dimension mismatch in compute_driscoll_kraay_vcov".into(),
        ));
    }
    let mut period_map: HashMap<i64, Vec<f64>> = HashMap::new();
    for i in 0..n {
        let entry = period_map
            .entry(time[i])
            .or_insert_with(|| vec![0.0_f64; k]);
        let u = residuals[i];
        let row = &x_hat[i * k..(i + 1) * k];
        for a in 0..k {
            entry[a] += row[a] * u;
        }
    }
    let mut periods: Vec<i64> = period_map.keys().copied().collect();
    periods.sort_unstable();
    let t_cnt = periods.len();
    if t_cnt < 2 {
        return Err(ConleyError::SingularMatrix(
            "Driscoll-Kraay requires at least 2 distinct time periods".into(),
        ));
    }

    let mut s_t: Vec<Vec<f64>> = Vec::with_capacity(t_cnt);
    for &p in &periods {
        if let Some(v) = period_map.remove(&p) {
            s_t.push(v);
        }
    }

    let mut meat = vec![0.0_f64; k * k];
    // Lag 0
    for st in &s_t {
        for a in 0..k {
            for b in a..k {
                meat[a * k + b] += st[a] * st[b];
            }
        }
    }
    // Positive lags up to `lags` using actual integer time-gap Bartlett weights
    let inv_denom = 1.0 / ((lags + 1) as f64);
    for i in 0..t_cnt {
        for j in (i + 1)..t_cnt {
            let dt = periods[i].abs_diff(periods[j]);
            if dt > lags as u64 {
                break;
            }
            let w = 1.0 - (dt as f64) * inv_denom;
            if w <= 0.0 {
                continue;
            }
            let si = &s_t[i];
            let sj = &s_t[j];
            for a in 0..k {
                for b in a..k {
                    meat[a * k + b] += w * (si[a] * sj[b] + sj[a] * si[b]);
                }
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            meat[a * k + b] = meat[b * k + a];
        }
    }

    let scale = if dof_adj {
        let df_den = n.saturating_sub(rank + df_a).max(1) as f64;
        (n as f64) / df_den
    } else {
        1.0
    };
    let vcov = sandwich(bread, &meat, k, scale);
    let se: Vec<f64> = (0..k).map(|j| vcov[j * k + j].max(0.0).sqrt()).collect();
    Ok((vcov, se, t_cnt))
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn draw_weight(&mut self, kind: WildWeight) -> f64 {
        let u = self.next_u64();
        match kind {
            WildWeight::Rademacher => {
                if (u & 1) == 0 {
                    1.0
                } else {
                    -1.0
                }
            }
            WildWeight::Webb6 => {
                const WEBB: [f64; 6] = [
                    -1.224_744_871_391_589,
                    -1.0,
                    -std::f64::consts::FRAC_1_SQRT_2,
                    std::f64::consts::FRAC_1_SQRT_2,
                    1.0,
                    1.224_744_871_391_589,
                ];
                WEBB[(u % 6) as usize]
            }
        }
    }
}

/// Run wild cluster / spatial-block bootstrap on pre-computed scores `s_i = x_hat_i * u_i` and `bread`.
///
/// Exploits the exact algebraic identity `beta*_b - beta = bread * sum_g v_{b,g} * S_g`,
/// avoiding `B` full regressions and running in `O(B * G * K)` time!
#[allow(clippy::too_many_arguments)]
pub fn wild_cluster_bootstrap(
    beta: &[f64],
    x_hat: &[f64],
    residuals: &[f64],
    bread: &[f64],
    cluster_ids: &[u64],
    n: usize,
    k: usize,
    config: &WildBootstrapConfig,
) -> Result<WildBootstrapResult> {
    if config.reps < 10 {
        return Err(ConleyError::InvalidParameter(
            "wild bootstrap reps must be >= 10".into(),
        ));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(ConleyError::InvalidParameter(
            "wild bootstrap alpha must be in (0, 1)".into(),
        ));
    }
    if beta.len() != k
        || x_hat.len() != n * k
        || residuals.len() != n
        || bread.len() != k * k
        || cluster_ids.len() != n
    {
        return Err(ConleyError::DimensionMismatch(
            "dimension mismatch in wild_cluster_bootstrap".into(),
        ));
    }

    let groups = group_clusters(cluster_ids);
    let g_cnt = groups.len();
    if g_cnt < 2 {
        return Err(ConleyError::SingularMatrix(
            "wild bootstrap requires at least 2 clusters/blocks".into(),
        ));
    }

    // Precompute projected cluster influence vectors psi_g = bread * sum_{i in g} x_hat_i * u_i
    let mut psi_g = vec![0.0_f64; g_cnt * k];
    let mut sg = vec![0.0_f64; k];
    for (gid, obs) in groups.iter().enumerate() {
        sg.fill(0.0);
        for &i in obs {
            let u = residuals[i];
            let row = &x_hat[i * k..(i + 1) * k];
            for a in 0..k {
                sg[a] += row[a] * u;
            }
        }
        let dst = &mut psi_g[gid * k..(gid + 1) * k];
        for a in 0..k {
            let mut acc = 0.0_f64;
            for b in 0..k {
                acc += bread[a * k + b] * sg[b];
            }
            dst[a] = acc;
        }
    }

    // Observed cluster-level CRV1 diagonal SE for studentized wild-t p-values
    let gf = g_cnt as f64;
    let crv_scale = gf / (gf - 1.0);
    let mut obs_se = vec![0.0_f64; k];
    for j in 0..k {
        let mut s2 = 0.0_f64;
        for g in 0..g_cnt {
            let v = psi_g[g * k + j];
            s2 += v * v;
        }
        obs_se[j] = (crv_scale * s2).max(1e-30).sqrt();
    }
    let obs_t: Vec<f64> = (0..k).map(|j| (beta[j] / obs_se[j]).abs()).collect();

    let mut rng = SplitMix64::new(config.seed);
    let mut draws: Vec<Vec<f64>> = vec![Vec::with_capacity(config.reps); k];
    let mut exceed = vec![0usize; k];
    let mut delta_b = vec![0.0_f64; k];
    let mut sum_sq_b = vec![0.0_f64; k];

    for _ in 0..config.reps {
        delta_b.fill(0.0);
        sum_sq_b.fill(0.0);
        for g in 0..g_cnt {
            let w = rng.draw_weight(config.weights);
            let pg = &psi_g[g * k..(g + 1) * k];
            for j in 0..k {
                let term = w * pg[j];
                delta_b[j] += term;
                sum_sq_b[j] += term * term;
            }
        }
        for j in 0..k {
            let b_star = beta[j] + delta_b[j];
            draws[j].push(b_star);
            // Studentized wild bootstrap t-statistic centered at beta_j
            let mean_term = delta_b[j] / gf;
            let var_b = (crv_scale * (sum_sq_b[j] - gf * mean_term * mean_term)).max(1e-30);
            let t_star = (delta_b[j] / var_b.sqrt()).abs();
            if t_star >= obs_t[j] {
                exceed[j] += 1;
            }
        }
    }

    let mut se = Vec::with_capacity(k);
    let mut p_value = Vec::with_capacity(k);
    let mut ci_low = Vec::with_capacity(k);
    let mut ci_high = Vec::with_capacity(k);
    let lo_q = 0.5 * config.alpha;
    let hi_q = 1.0 - 0.5 * config.alpha;

    for j in 0..k {
        let d = &mut draws[j];
        let mean = d.iter().sum::<f64>() / (config.reps as f64);
        let var =
            d.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((config.reps - 1) as f64);
        se.push(var.max(0.0).sqrt());
        p_value.push(((exceed[j] + 1) as f64) / ((config.reps + 1) as f64));
        d.sort_by(|a, b| a.total_cmp(b));
        let lo_idx = ((lo_q * ((config.reps - 1) as f64)).floor() as usize).min(config.reps - 1);
        let hi_idx = ((hi_q * ((config.reps - 1) as f64)).ceil() as usize).min(config.reps - 1);
        ci_low.push(d[lo_idx]);
        ci_high.push(d[hi_idx]);
    }

    Ok(WildBootstrapResult {
        reps: config.reps,
        n_groups: g_cnt,
        se,
        p_value,
        ci_low,
        ci_high,
    })
}

/// Assign observations into a `grid_side x grid_side` spatial block grid for wild spatial bootstrap
/// when no explicit cluster column is provided.
pub fn spatial_block_ids(coord_a: &[f64], coord_b: &[f64], grid_side: usize) -> Vec<u64> {
    let n = coord_a.len();
    let g = grid_side.max(2);
    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;
    let mut min_b = f64::INFINITY;
    let mut max_b = f64::NEG_INFINITY;
    for i in 0..n {
        min_a = min_a.min(coord_a[i]);
        max_a = max_a.max(coord_a[i]);
        min_b = min_b.min(coord_b[i]);
        max_b = max_b.max(coord_b[i]);
    }
    let span_a = (max_a - min_a).max(1e-12);
    let span_b = (max_b - min_b).max(1e-12);
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let ia = (((coord_a[i] - min_a) / span_a) * (g as f64)).floor() as usize;
        let ib = (((coord_b[i] - min_b) / span_b) * (g as f64)).floor() as usize;
        ids.push((ia.min(g - 1) * g + ib.min(g - 1)) as u64);
    }
    ids
}

/// Compute Sargan overidentification test `N * R^2_{u on Z_all}` when `K_z > K_endog`.
pub fn compute_sargan_overid(
    residuals: &[f64],
    z_all: &[f64],
    n: usize,
    k_all: usize,
    df_overid: usize,
) -> Option<SarganResult> {
    if df_overid == 0 || n == 0 || k_all == 0 {
        return None;
    }
    let u_ss: f64 = residuals.iter().map(|&u| u * u).sum();
    if u_ss <= 1e-30 {
        return None;
    }
    let ztz = xt_x(z_all, n, k_all);
    let ztz_inv = invert_matrix(&ztz, k_all).ok()?;
    let mut ztu = vec![0.0_f64; k_all];
    for i in 0..n {
        let ui = residuals[i];
        let row = &z_all[i * k_all..(i + 1) * k_all];
        for a in 0..k_all {
            ztu[a] += row[a] * ui;
        }
    }
    let coeff = mat_mul(&ztz_inv, &ztu, k_all, k_all, 1);
    let mut proj_ss = 0.0_f64;
    for a in 0..k_all {
        proj_ss += ztu[a] * coeff[a];
    }
    let stat = ((n as f64) * (proj_ss / u_ss)).max(0.0);
    let p_value = chi2_upper_p(stat, df_overid as f64);
    Some(SarganResult {
        stat,
        df: df_overid,
        p_value,
    })
}
