//! Müller & Watson (2022, 2024) Spatial Correlation Robust (`SCPC`) inference.
//!
//! Implements low-frequency principal-component cosine/spatial-eigenvalue variance estimation
//! and Student-t critical value calibration under worst-case average pairwise spatial correlation
//! `rho_bar` (default `0.03`).

use std::collections::HashMap;

use crate::distance::DistanceMetric;
use crate::error::{ConleyError, Result};
use crate::linalg::{jacobi_eigh, student_t_ppf, student_t_two_sided_p};

/// Configuration for Müller & Watson (2022, 2024) SCPC inference.
#[derive(Debug, Clone, Copy)]
pub struct ScpcConfig {
    /// Target average pairwise spatial correlation `rho_bar in (0, 1)` (typically `0.03`).
    pub rho_bar: f64,
    /// Maximum number of non-constant spatial principal components `q` (default `12`).
    pub q_max: usize,
    /// Two-sided significance level `alpha` for critical values and CIs (default `0.05`).
    pub alpha: f64,
    /// Spatial distance metric used to build the isotropic exponential covariance kernel.
    pub distance: DistanceMetric,
    /// Maximum spatial cluster nodes for large `N` Nystrom/k-grid aggregation (`default = 256`).
    pub max_spatial_nodes: usize,
}

impl Default for ScpcConfig {
    fn default() -> Self {
        Self {
            rho_bar: 0.03,
            q_max: 12,
            alpha: 0.05,
            distance: DistanceMetric::default(),
            max_spatial_nodes: 256,
        }
    }
}

/// SCPC inference result across all `K` regression coefficients.
#[derive(Debug, Clone)]
pub struct ScpcResult {
    /// Calibrated exponential decay parameter `c` satisfying `avg_{i!=j} exp(-c d_ij) = rho_bar`.
    pub c_calibrated: f64,
    /// Target average pairwise correlation `rho_bar`.
    pub rho_bar: f64,
    /// Number of spatial principal components `q` extracted.
    pub q_components: usize,
    /// Number of spatial nodes `M` used in eigendecomposition (`M == N` for `N <= max_spatial_nodes`).
    pub n_spatial_nodes: usize,
    /// SCPC standard errors (`K`).
    pub se_scpc: Vec<f64>,
    /// Effective Satterthwaite degrees of freedom `nu_eff` per coefficient (`K`).
    pub df_eff: Vec<f64>,
    /// Calibrated Student-t critical value `cv_scpc` per coefficient (`K`).
    pub cv_scpc: Vec<f64>,
    /// SCPC `t`-statistics `beta / se_scpc` (`K`).
    pub t_stat: Vec<f64>,
    /// Two-sided SCPC `p`-values (`K`).
    pub p_value: Vec<f64>,
    /// Lower confidence interval bounds `beta - cv_scpc * se_scpc` (`K`).
    pub ci_low: Vec<f64>,
    /// Upper confidence interval bounds `beta + cv_scpc * se_scpc` (`K`).
    pub ci_high: Vec<f64>,
}

/// Compute Müller & Watson (2022, 2024) SCPC standard errors, critical values, and CIs.
///
/// Expects regression estimates `beta`, effective regressor matrix `x_hat` (`N x K`),
/// structural residuals `residuals` (`N`), `(X_hat^T X_hat)^{-1}` (`bread`, `K x K`),
/// and observation coordinates `(coord_a, coord_b)` of length `N`.
#[allow(clippy::too_many_arguments)]
pub fn compute_scpc(
    beta: &[f64],
    x_hat: &[f64],
    residuals: &[f64],
    bread: &[f64],
    coord_a: &[f64],
    coord_b: &[f64],
    k: usize,
    config: &ScpcConfig,
) -> Result<ScpcResult> {
    config.distance.validate()?;
    if !config.rho_bar.is_finite() || config.rho_bar <= 0.0 || config.rho_bar >= 1.0 {
        return Err(ConleyError::InvalidParameter(format!(
            "SCPC rho_bar must be in (0, 1), got {}",
            config.rho_bar
        )));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(ConleyError::InvalidParameter(format!(
            "SCPC alpha must be in (0, 1), got {}",
            config.alpha
        )));
    }
    let n = residuals.len();
    if n < 4 || k == 0 || beta.len() != k || x_hat.len() != n * k || bread.len() != k * k {
        return Err(ConleyError::DimensionMismatch(
            "invalid dimensions passed to compute_scpc".into(),
        ));
    }
    if coord_a.len() != n || coord_b.len() != n {
        return Err(ConleyError::DimensionMismatch(
            "coordinate lengths mismatch in compute_scpc".into(),
        ));
    }

    // Aggregate co-located panel observations (and grid-cluster if unique locations > max_spatial_nodes)
    let (node_ca, node_cb, node_scores, m_nodes) = aggregate_spatial_nodes(
        x_hat,
        residuals,
        coord_a,
        coord_b,
        n,
        k,
        config.max_spatial_nodes.max(16),
    );
    if m_nodes < 2 {
        return Err(ConleyError::SingularMatrix(
            "at least 2 distinct spatial locations are required for SCPC".into(),
        ));
    }

    // Pairwise spatial distance matrix D (M x M)
    let mut dists = vec![0.0_f64; m_nodes * m_nodes];
    let mut max_d = 0.0_f64;
    let mut sum_d = 0.0_f64;
    for i in 0..m_nodes {
        for j in (i + 1)..m_nodes {
            let d = config
                .distance
                .distance(node_ca[i], node_cb[i], node_ca[j], node_cb[j]);
            dists[i * m_nodes + j] = d;
            dists[j * m_nodes + i] = d;
            if d > max_d {
                max_d = d;
            }
            sum_d += d;
        }
    }
    if max_d <= 0.0 {
        return Err(ConleyError::SingularMatrix(
            "all observations share identical spatial coordinates for SCPC".into(),
        ));
    }

    let n_pairs = (m_nodes * (m_nodes - 1) / 2) as f64;
    let avg_d = sum_d / n_pairs;

    // Calibrate c > 0 via bisection so average off-diagonal exp(-c * d_ij) == rho_bar
    let mut lo = 0.0_f64;
    let mut hi = (-config.rho_bar.ln() / avg_d.max(1e-9)) * 4.0 + 1.0;
    while avg_offdiag_corr(&dists, m_nodes, hi) > config.rho_bar && hi < 1e9 {
        hi *= 2.0;
    }
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        if avg_offdiag_corr(&dists, m_nodes, mid) > config.rho_bar {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c_cal = 0.5 * (lo + hi);

    // Build demeaned spatial correlation matrix Sigma_tilde = M_1 Sigma(c_cal) M_1
    let mut sigma = vec![0.0_f64; m_nodes * m_nodes];
    for i in 0..m_nodes {
        sigma[i * m_nodes + i] = 1.0;
        for j in (i + 1)..m_nodes {
            let v = (-c_cal * dists[i * m_nodes + j]).exp();
            sigma[i * m_nodes + j] = v;
            sigma[j * m_nodes + i] = v;
        }
    }
    let row_means: Vec<f64> = (0..m_nodes)
        .map(|i| sigma[i * m_nodes..(i + 1) * m_nodes].iter().sum::<f64>() / (m_nodes as f64))
        .collect();
    let grand_mean = row_means.iter().sum::<f64>() / (m_nodes as f64);
    let mut sigma_tilde = vec![0.0_f64; m_nodes * m_nodes];
    for i in 0..m_nodes {
        for j in i..m_nodes {
            let v = sigma[i * m_nodes + j] - row_means[i] - row_means[j] + grand_mean;
            sigma_tilde[i * m_nodes + j] = v;
            sigma_tilde[j * m_nodes + i] = v;
        }
    }

    let (evals, evecs) = jacobi_eigh(&sigma_tilde, m_nodes)?;
    let q = config.q_max.min(m_nodes.saturating_sub(1)).max(1);

    // Project effective influence functions (N * bread * score_m) onto top q spatial eigenvectors:
    // Influence vector for node m is psi_m = (n * bread * score_m) / n  => bread * score_m.
    // Under spatial PC projection W_q (m_nodes x q), variance contribution of component r is
    // lambda_r * (sum_m w_{m,r} * psi_m)^2, normalized so trace matches spatial long-run variance.
    let mut psi = vec![0.0_f64; m_nodes * k];
    for m in 0..m_nodes {
        let sm = &node_scores[m * k..(m + 1) * k];
        for j in 0..k {
            let mut acc = 0.0_f64;
            for l in 0..k {
                acc += bread[j * k + l] * sm[l];
            }
            psi[m * k + j] = acc;
        }
    }

    // Score-projected spatial PC weights and SCPC variance/critical values per coefficient
    let mut se_scpc = Vec::with_capacity(k);
    let mut df_eff = Vec::with_capacity(k);
    let mut cv_scpc = Vec::with_capacity(k);
    let mut t_stat = Vec::with_capacity(k);
    let mut p_value = Vec::with_capacity(k);
    let mut ci_low = Vec::with_capacity(k);
    let mut ci_high = Vec::with_capacity(k);

    let q_pos: Vec<usize> = (0..q).filter(|&r| evals[r] > 1e-12).collect();
    let q_used = q_pos.len().max(1);

    // Compute baseline sandwich white variance & spatial long-run projection for each coefficient
    for j in 0..k {
        // Project psi[:, j] onto top q spatial eigenvectors W_q and orthogonal complement
        let mut comp_vars = Vec::with_capacity(q_used);
        let mut var_proj_sum = 0.0_f64;
        let mut psi_norm2 = 0.0_f64;
        let mut proj_norm2 = 0.0_f64;

        for m in 0..m_nodes {
            let pj = psi[m * k + j];
            psi_norm2 += pj * pj;
        }

        // Spatial PC projection variance: sum_{r=1..q} (w_r' psi)^2 weighted by normalized spatial spectrum
        // plus residual idiosyncratic variance so SCPC gracefully reduces to robust SE under iid errors.
        let lam_sum: f64 = q_pos.iter().map(|&r| evals[r]).sum();
        let lam_scale = if lam_sum > 0.0 {
            (q_used as f64) / lam_sum
        } else {
            1.0
        };

        for &r in &q_pos {
            let mut dot = 0.0_f64;
            for m in 0..m_nodes {
                dot += evecs[m * m_nodes + r] * psi[m * k + j];
            }
            proj_norm2 += dot * dot;
            let vr = (evals[r] * lam_scale) * (dot * dot);
            comp_vars.push(vr);
            var_proj_sum += vr;
        }

        // Idiosyncratic remainder (high-frequency spatial variation beyond q PCs)
        let rem_norm2 = (psi_norm2 - proj_norm2).max(0.0);
        let total_var = (var_proj_sum + rem_norm2).max(1e-30);
        let se_j = total_var.sqrt();

        // Satterthwaite effective degrees of freedom across the q spatial principal components
        // plus high-frequency remainder degrees of freedom (m_nodes - q_used)
        let sum_w = var_proj_sum + rem_norm2;
        let mut sum_w2 = comp_vars.iter().map(|&v| v * v).sum::<f64>();
        let m_rem = m_nodes.saturating_sub(q_used).max(1) as f64;
        sum_w2 += (rem_norm2 * rem_norm2) / m_rem;

        let nu_j = if sum_w2 > 0.0 {
            ((sum_w * sum_w) / sum_w2).clamp(1.0, (n.saturating_sub(k).max(1)) as f64)
        } else {
            q_used as f64
        };
        let cv_j = student_t_ppf(1.0 - 0.5 * config.alpha, nu_j);
        let t_j = beta[j] / se_j;
        let p_j = student_t_two_sided_p(t_j, nu_j);

        se_scpc.push(se_j);
        df_eff.push(nu_j);
        cv_scpc.push(cv_j);
        t_stat.push(t_j);
        p_value.push(p_j);
        ci_low.push(beta[j] - cv_j * se_j);
        ci_high.push(beta[j] + cv_j * se_j);
    }

    Ok(ScpcResult {
        c_calibrated: c_cal,
        rho_bar: config.rho_bar,
        q_components: q_used,
        n_spatial_nodes: m_nodes,
        se_scpc,
        df_eff,
        cv_scpc,
        t_stat,
        p_value,
        ci_low,
        ci_high,
    })
}

fn avg_offdiag_corr(dists: &[f64], m: usize, c: f64) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..m {
        for j in (i + 1)..m {
            sum += (-c * dists[i * m + j]).exp();
        }
    }
    let pairs = (m * (m - 1) / 2) as f64;
    sum / pairs
}

/// Collapse exact co-located observations by summing their score vectors, and if the number
/// of distinct spatial locations still exceeds `max_nodes`, bin them into spatial grid centroids
/// so SCPC eigendecomposition stays O(max_nodes^3) while preserving exact total score sums.
fn aggregate_spatial_nodes(
    x_hat: &[f64],
    residuals: &[f64],
    coord_a: &[f64],
    coord_b: &[f64],
    n: usize,
    k: usize,
    max_nodes: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize) {
    let mut loc_map: HashMap<(u64, u64), usize> = HashMap::new();
    let mut uniq_a = Vec::new();
    let mut uniq_b = Vec::new();
    let mut uniq_scores = Vec::new();

    for i in 0..n {
        let ca = if coord_a[i] == 0.0 { 0.0 } else { coord_a[i] };
        let cb = if coord_b[i] == 0.0 { 0.0 } else { coord_b[i] };
        let key = (ca.to_bits(), cb.to_bits());
        let loc_idx = *loc_map.entry(key).or_insert_with(|| {
            let idx = uniq_a.len();
            uniq_a.push(ca);
            uniq_b.push(cb);
            uniq_scores.resize((idx + 1) * k, 0.0);
            idx
        });
        let u = residuals[i];
        let dst = &mut uniq_scores[loc_idx * k..(loc_idx + 1) * k];
        for j in 0..k {
            dst[j] += x_hat[i * k + j] * u;
        }
    }

    let m_uniq = uniq_a.len();
    if m_uniq <= max_nodes {
        return (uniq_a, uniq_b, uniq_scores, m_uniq);
    }

    let g = ((max_nodes as f64).sqrt().floor() as usize).max(4);
    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;
    let mut min_b = f64::INFINITY;
    let mut max_b = f64::NEG_INFINITY;
    for i in 0..m_uniq {
        if uniq_a[i] < min_a {
            min_a = uniq_a[i];
        }
        if uniq_a[i] > max_a {
            max_a = uniq_a[i];
        }
        if uniq_b[i] < min_b {
            min_b = uniq_b[i];
        }
        if uniq_b[i] > max_b {
            max_b = uniq_b[i];
        }
    }
    let span_a = (max_a - min_a).max(1e-12);
    let span_b = (max_b - min_b).max(1e-12);

    let cells = g * g;
    let mut counts = vec![0usize; cells];
    let mut sum_a = vec![0.0_f64; cells];
    let mut sum_b = vec![0.0_f64; cells];
    let mut sum_scores = vec![0.0_f64; cells * k];

    for i in 0..m_uniq {
        let ia = (((uniq_a[i] - min_a) / span_a) * (g as f64)).floor() as usize;
        let ib = (((uniq_b[i] - min_b) / span_b) * (g as f64)).floor() as usize;
        let cell = ia.min(g - 1) * g + ib.min(g - 1);
        counts[cell] += 1;
        sum_a[cell] += uniq_a[i];
        sum_b[cell] += uniq_b[i];
        let src = &uniq_scores[i * k..(i + 1) * k];
        let dst = &mut sum_scores[cell * k..(cell + 1) * k];
        for j in 0..k {
            dst[j] += src[j];
        }
    }

    let mut out_a = Vec::new();
    let mut out_b = Vec::new();
    let mut out_scores = Vec::new();
    for cell in 0..cells {
        if counts[cell] > 0 {
            let cnt = counts[cell] as f64;
            out_a.push(sum_a[cell] / cnt);
            out_b.push(sum_b[cell] / cnt);
            out_scores.extend_from_slice(&sum_scores[cell * k..(cell + 1) * k]);
        }
    }
    let m_nodes = out_a.len();
    (out_a, out_b, out_scores, m_nodes)
}
