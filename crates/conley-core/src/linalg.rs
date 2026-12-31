//! Dense linear algebra, pivoted Householder QR, matrix sandwiches, symmetric Jacobi
//! eigendecomposition, and distribution helpers.

use crate::error::{ConleyError, Result};

/// Result of column-pivoted Householder QR least-squares solve.
#[derive(Debug, Clone)]
pub struct QrSolution {
    /// Full-length coefficient vector (`k`), with `0.0` for dropped collinear columns.
    pub beta: Vec<f64>,
    /// Embedded `k x k` bread matrix `(X_active^T X_active)^{-1}` (zeros in dropped rows/cols).
    pub bread: Vec<f64>,
    /// Diagonal hat-matrix leverages `h_ii = x_i^T bread x_i` (length `n`).
    pub leverage: Vec<f64>,
    /// Numerical column rank `r <= k`.
    pub rank: usize,
    /// Original 0-based column indices kept in the active basis (sorted ascending).
    pub active_cols: Vec<usize>,
    /// Original 0-based column indices dropped due to exact or numerical collinearity (sorted ascending).
    pub dropped_cols: Vec<usize>,
}

/// Compute `X^T X` for row-major `x` of shape `n x k`.
pub fn xt_x(x: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; k * k];
    for i in 0..n {
        let row = &x[i * k..(i + 1) * k];
        for a in 0..k {
            let xa = row[a];
            let out_row = &mut out[a * k..];
            for b in a..k {
                out_row[b] += xa * row[b];
            }
        }
    }
    for a in 0..k {
        for b in 0..a {
            out[a * k + b] = out[b * k + a];
        }
    }
    out
}

/// Compute `X^T y` for row-major `x` (`n x k`) and `y` (`n`).
pub fn xt_y(x: &[f64], y: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; k];
    for i in 0..n {
        let yi = y[i];
        let row = &x[i * k..(i + 1) * k];
        for a in 0..k {
            out[a] += row[a] * yi;
        }
    }
    out
}

/// Multiply dense row-major matrices `A (m x k)` and `B (k x n)`.
pub fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for l in 0..k {
            let ail = a[i * k + l];
            if ail == 0.0 {
                continue;
            }
            let b_row = &b[l * n..(l + 1) * n];
            let o_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                o_row[j] += ail * b_row[j];
            }
        }
    }
    out
}

/// Solve ordinary least squares `min ||X beta - y||_2` via column-pivoted Householder QR.
///
/// Automatically identifies numerically collinear columns (relative pivot threshold `tol`,
/// typically `1e-11`), sets their coefficients and bread entries to `0.0`, and computes
/// exact diagonal hat-matrix leverages `h_ii = x_i^T (X_act^T X_act)^{-1} x_i`.
pub fn qr_solve_pivoted(x: &[f64], y: &[f64], n: usize, k: usize, tol: f64) -> Result<QrSolution> {
    if n == 0 || k == 0 {
        return Err(ConleyError::InvalidParameter(
            "empty matrix in qr_solve_pivoted".into(),
        ));
    }
    if x.len() != n * k || y.len() != n {
        return Err(ConleyError::DimensionMismatch(
            "qr_solve_pivoted dimension mismatch".into(),
        ));
    }

    // Store column-major copy of X for cache-friendly Householder reflections
    let mut a_cols = vec![0.0_f64; k * n];
    for i in 0..n {
        let row = &x[i * k..(i + 1) * k];
        for j in 0..k {
            a_cols[j * n + i] = row[j];
        }
    }
    let mut qty = y.to_vec();
    let mut perm: Vec<usize> = (0..k).collect();
    let mut col_norms_sq = vec![0.0_f64; k];
    for j in 0..k {
        let col = &a_cols[j * n..(j + 1) * n];
        col_norms_sq[j] = col.iter().map(|&v| v * v).sum();
    }

    let max_r = n.min(k);
    let mut r_diag = vec![0.0_f64; max_r];
    let mut max_pivot = 0.0_f64;
    let mut rank = 0usize;

    for step in 0..max_r {
        // Select column with largest remaining Euclidean norm
        let mut piv_col = step;
        let mut best_sq = col_norms_sq[step];
        for (j, &sq) in col_norms_sq.iter().enumerate().take(k).skip(step + 1) {
            if sq > best_sq {
                best_sq = sq;
                piv_col = j;
            }
        }
        // Recompute exact remaining norm to prevent cancellation drift
        let recomputed_sq: f64 = a_cols[piv_col * n + step..(piv_col + 1) * n]
            .iter()
            .map(|&v| v * v)
            .sum();
        let norm = recomputed_sq.sqrt();
        if !norm.is_finite() {
            return Err(ConleyError::NonFiniteInput(
                "non-finite norm during pivoted QR".into(),
            ));
        }
        if step == 0 {
            max_pivot = norm;
            if max_pivot <= 1e-14 {
                return Err(ConleyError::SingularMatrix(
                    "all regressor columns are identically zero".into(),
                ));
            }
        }
        if norm <= tol * max_pivot.max(1.0) {
            break;
        }

        if piv_col != step {
            perm.swap(step, piv_col);
            col_norms_sq.swap(step, piv_col);
            for i in 0..n {
                a_cols.swap(step * n + i, piv_col * n + i);
            }
        }

        // Construct Householder vector v on a_cols[step][step..n]
        let x0 = a_cols[step * n + step];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        a_cols[step * n + step] = v0;
        let mut v_norm_sq = v0 * v0;
        for i in (step + 1)..n {
            let vi = a_cols[step * n + i];
            v_norm_sq += vi * vi;
        }
        let tau = if v_norm_sq > 0.0 {
            2.0 / v_norm_sq
        } else {
            0.0
        };

        // Reflect remaining columns j = step+1..k
        for j in (step + 1)..k {
            let mut dot = 0.0_f64;
            for i in step..n {
                dot += a_cols[step * n + i] * a_cols[j * n + i];
            }
            let scale = tau * dot;
            for i in step..n {
                let vi = a_cols[step * n + i];
                a_cols[j * n + i] -= scale * vi;
            }
            let r_val = a_cols[j * n + step];
            let rem = col_norms_sq[j] - r_val * r_val;
            if rem <= 1e-6 * col_norms_sq[j] {
                col_norms_sq[j] = a_cols[j * n + (step + 1)..(j + 1) * n]
                    .iter()
                    .map(|&v| v * v)
                    .sum();
            } else {
                col_norms_sq[j] = rem.max(0.0);
            }
        }

        // Reflect right-hand side y
        let mut dot_y = 0.0_f64;
        for i in step..n {
            dot_y += a_cols[step * n + i] * qty[i];
        }
        let scale_y = tau * dot_y;
        for i in step..n {
            qty[i] -= scale_y * a_cols[step * n + i];
        }

        r_diag[step] = alpha;
        rank = step + 1;
    }

    if rank == 0 {
        return Err(ConleyError::SingularMatrix(
            "design matrix has numerical rank 0".into(),
        ));
    }

    // Back-substitute R[0..rank, 0..rank] * beta_perm = qty[0..rank]
    let mut beta_perm = vec![0.0_f64; rank];
    for step in (0..rank).rev() {
        let mut s = qty[step];
        for j in (step + 1)..rank {
            s -= a_cols[j * n + step] * beta_perm[j];
        }
        beta_perm[step] = s / r_diag[step];
    }

    // Invert upper triangular R[0..rank, 0..rank] to get R^{-1}, then bread_act = R^{-1} R^{-T}
    let mut r_inv = vec![0.0_f64; rank * rank];
    for i in (0..rank).rev() {
        let inv_d = 1.0 / r_diag[i];
        r_inv[i * rank + i] = inv_d;
        for j in (i + 1)..rank {
            let mut s = 0.0_f64;
            for l in (i + 1)..=j {
                s += a_cols[l * n + i] * r_inv[l * rank + j];
            }
            r_inv[i * rank + j] = -s * inv_d;
        }
    }

    let mut bread_perm = vec![0.0_f64; rank * rank];
    for i in 0..rank {
        for j in i..rank {
            let mut s = 0.0_f64;
            for l in j..rank {
                s += r_inv[i * rank + l] * r_inv[j * rank + l];
            }
            bread_perm[i * rank + j] = s;
            bread_perm[j * rank + i] = s;
        }
    }

    // Map back to original column order
    let mut beta = vec![0.0_f64; k];
    for p in 0..rank {
        beta[perm[p]] = beta_perm[p];
    }
    let mut bread = vec![0.0_f64; k * k];
    for a in 0..rank {
        let oa = perm[a];
        for b in 0..rank {
            let ob = perm[b];
            bread[oa * k + ob] = bread_perm[a * rank + b];
        }
    }

    // Compute exact hat-matrix diagonal leverages h_ii = x_i^T bread x_i
    let mut leverage = vec![0.0_f64; n];
    for i in 0..n {
        let row = &x[i * k..(i + 1) * k];
        let mut hii = 0.0_f64;
        for a in 0..rank {
            let oa = perm[a];
            let xa = row[oa];
            let mut acc = 0.0_f64;
            for b in 0..rank {
                let ob = perm[b];
                acc += bread_perm[a * rank + b] * row[ob];
            }
            hii += xa * acc;
        }
        leverage[i] = hii.clamp(0.0, 1.0);
    }

    let mut active_cols: Vec<usize> = perm[..rank].to_vec();
    active_cols.sort_unstable();
    let mut dropped_cols: Vec<usize> = perm[rank..].to_vec();
    dropped_cols.sort_unstable();

    Ok(QrSolution {
        beta,
        bread,
        leverage,
        rank,
        active_cols,
        dropped_cols,
    })
}

/// Solve `A x = b` via Gaussian elimination with partial pivoting (`A` is `n x n`).
pub fn solve_linear(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(ConleyError::InvalidParameter(
            "zero-size linear system".into(),
        ));
    }
    if a.len() != n * n || b.len() != n {
        return Err(ConleyError::DimensionMismatch(
            "solve_linear matrix/rhs dimensions do not match".into(),
        ));
    }
    let mut mat_scale = 0.0_f64;
    let mut m = vec![0.0_f64; n * (n + 1)];
    for i in 0..n {
        for j in 0..n {
            let v = a[i * n + j];
            if v.abs() > mat_scale {
                mat_scale = v.abs();
            }
            m[i * (n + 1) + j] = v;
        }
        m[i * (n + 1) + n] = b[i];
    }
    let piv_tol = 1e-12 * mat_scale.max(1.0);

    for col in 0..n {
        let mut piv = col;
        let mut max_val = m[col * (n + 1) + col].abs();
        for row in (col + 1)..n {
            let v = m[row * (n + 1) + col].abs();
            if v > max_val {
                max_val = v;
                piv = row;
            }
        }
        if !max_val.is_finite() || max_val < piv_tol {
            return Err(ConleyError::SingularMatrix(format!(
                "singular linear system at pivot column {col}"
            )));
        }
        if piv != col {
            for j in col..=n {
                let idx1 = col * (n + 1) + j;
                let idx2 = piv * (n + 1) + j;
                m.swap(idx1, idx2);
            }
        }
        let inv_piv = 1.0 / m[col * (n + 1) + col];
        for j in col..=n {
            m[col * (n + 1) + j] *= inv_piv;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = m[row * (n + 1) + col];
            if factor == 0.0 {
                continue;
            }
            for j in col..=n {
                let sub = factor * m[col * (n + 1) + j];
                m[row * (n + 1) + j] -= sub;
            }
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        x[i] = m[i * (n + 1) + n];
    }
    Ok(x)
}

/// Invert a square matrix `A (n x n)` via Gauss-Jordan elimination with partial pivoting.
pub fn invert_matrix(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(ConleyError::InvalidParameter(
            "zero-size matrix inversion".into(),
        ));
    }
    if a.len() != n * n {
        return Err(ConleyError::DimensionMismatch(
            "invert_matrix input size mismatch".into(),
        ));
    }
    let w = 2 * n;
    let mut mat_scale = 0.0_f64;
    let mut aug = vec![0.0_f64; n * w];
    for i in 0..n {
        for j in 0..n {
            let v = a[i * n + j];
            if v.abs() > mat_scale {
                mat_scale = v.abs();
            }
            aug[i * w + j] = v;
        }
        aug[i * w + n + i] = 1.0;
    }
    let piv_tol = 1e-12 * mat_scale.max(1.0);

    for col in 0..n {
        let mut piv = col;
        let mut max_val = aug[col * w + col].abs();
        for row in (col + 1)..n {
            let v = aug[row * w + col].abs();
            if v > max_val {
                max_val = v;
                piv = row;
            }
        }
        if !max_val.is_finite() || max_val < piv_tol {
            return Err(ConleyError::SingularMatrix(format!(
                "singular matrix at column {col}"
            )));
        }
        if piv != col {
            for j in 0..w {
                aug.swap(col * w + j, piv * w + j);
            }
        }
        let inv_piv = 1.0 / aug[col * w + col];
        for j in 0..w {
            aug[col * w + j] *= inv_piv;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row * w + col];
            if factor == 0.0 {
                continue;
            }
            for j in 0..w {
                let sub = factor * aug[col * w + j];
                aug[row * w + j] -= sub;
            }
        }
    }

    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        inv[i * n..(i + 1) * n].copy_from_slice(&aug[i * w + n..i * w + w]);
    }
    Ok(inv)
}

/// Compute symmetric sandwich `scale * bread * meat * bread^T` for `k x k` matrices.
pub fn sandwich(bread: &[f64], meat: &[f64], k: usize, scale: f64) -> Vec<f64> {
    let tmp = mat_mul(bread, meat, k, k, k);
    let mut out = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in i..k {
            let mut s = 0.0_f64;
            for l in 0..k {
                s += tmp[i * k + l] * bread[j * k + l];
            }
            let val = scale * s;
            out[i * k + j] = val;
            out[j * k + i] = val;
        }
    }
    out
}

/// Symmetric Jacobi eigendecomposition returning `(eigenvalues_desc, eigenvectors_row_major)`.
///
/// Column `j` of the returned `n x n` eigenvector matrix corresponds to `eigenvalues_desc[j]`.
pub fn jacobi_eigh(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(ConleyError::InvalidParameter(
            "empty matrix in jacobi_eigh".into(),
        ));
    }
    if a.len() != n * n {
        return Err(ConleyError::DimensionMismatch(
            "jacobi_eigh matrix size mismatch".into(),
        ));
    }
    let mut mat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let v = 0.5 * (a[i * n + j] + a[j * n + i]);
            if !v.is_finite() {
                return Err(ConleyError::NonFiniteInput(
                    "non-finite entry in symmetric matrix".into(),
                ));
            }
            mat[i * n + j] = v;
            mat[j * n + i] = v;
        }
    }

    let mut vecs = vec![0.0_f64; n * n];
    for i in 0..n {
        vecs[i * n + i] = 1.0;
    }

    let max_sweeps = 64 * n.max(1);
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        let mut p = 0usize;
        let mut q = 1usize.min(n - 1);
        for i in 0..n {
            for j in (i + 1)..n {
                let v = mat[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = mat[p * n + p];
        let aqq = mat[q * n + q];
        let apq = mat[p * n + q];
        if apq == 0.0 {
            continue;
        }
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        mat[p * n + p] = app - t * apq;
        mat[q * n + q] = aqq + t * apq;
        mat[p * n + q] = 0.0;
        mat[q * n + p] = 0.0;

        for r in 0..n {
            if r == p || r == q {
                continue;
            }
            let arp = mat[r * n + p];
            let arq = mat[r * n + q];
            let nrp = c * arp - s * arq;
            let nrq = s * arp + c * arq;
            mat[r * n + p] = nrp;
            mat[p * n + r] = nrp;
            mat[r * n + q] = nrq;
            mat[q * n + r] = nrq;
        }
        for r in 0..n {
            let vrp = vecs[r * n + p];
            let vrq = vecs[r * n + q];
            vecs[r * n + p] = c * vrp - s * vrq;
            vecs[r * n + q] = s * vrp + c * vrq;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (mat[i * n + i], i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut evals = Vec::with_capacity(n);
    let mut sorted_vecs = vec![0.0_f64; n * n];
    for (new_col, &(lam, old_col)) in pairs.iter().enumerate() {
        evals.push(lam);
        for r in 0..n {
            sorted_vecs[r * n + new_col] = vecs[r * n + old_col];
        }
    }
    Ok((evals, sorted_vecs))
}

/// Compute symmetric Moore-Penrose inverse square root `A^{+1/2}` (eigenvalues `<= floor` mapped to `0`).
pub fn sym_inv_sqrt(a: &[f64], n: usize, floor: f64) -> Result<Vec<f64>> {
    let (evals, vecs) = jacobi_eigh(a, n)?;
    let mut out = vec![0.0_f64; n * n];
    for col in 0..n {
        if evals[col] <= floor {
            continue;
        }
        let inv_sq = 1.0 / evals[col].sqrt();
        for i in 0..n {
            let vi = vecs[i * n + col] * inv_sq;
            for j in i..n {
                out[i * n + j] += vi * vecs[j * n + col];
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            out[i * n + j] = out[j * n + i];
        }
    }
    Ok(out)
}

/// Clip negative eigenvalues of a symmetric `k x k` covariance matrix to `0.0` (`fixest::vcov_fix`).
///
/// Returns `(fixed_matrix, was_modified, min_eigenvalue)`.
pub fn clip_psd_with_min(mat: &[f64], k: usize) -> Result<(Vec<f64>, bool, f64)> {
    let (evals, vecs) = jacobi_eigh(mat, k)?;
    let min_ev = evals.last().copied().unwrap_or(0.0);
    let has_neg = evals.iter().any(|&v| v < -1e-15);
    if !has_neg {
        return Ok((mat.to_vec(), false, min_ev));
    }
    let mut out = vec![0.0_f64; k * k];
    for col in 0..k {
        let lam = evals[col].max(0.0);
        if lam == 0.0 {
            continue;
        }
        for i in 0..k {
            let vi = vecs[i * k + col];
            for j in i..k {
                let val = lam * vi * vecs[j * k + col];
                out[i * k + j] += val;
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            out[i * k + j] = out[j * k + i];
        }
    }
    Ok((out, true, min_ev))
}

/// Clip negative eigenvalues of a symmetric `k x k` covariance matrix to `0.0` (`fixest::vcov_fix`).
///
/// Returns `(fixed_matrix, was_modified)`.
pub fn clip_psd(mat: &[f64], k: usize) -> Result<(Vec<f64>, bool)> {
    let (out, fixed, _) = clip_psd_with_min(mat, k)?;
    Ok((out, fixed))
}

/// Error function `erf(x)` via Abramowitz & Stegun 7.1.26 (max error `< 1.5e-7`, plus Taylor near 0).
pub fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 1e-8 {
        return (2.0 / std::f64::consts::PI.sqrt()) * x;
    }
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Standard normal two-sided p-value `2 * (1 - Phi(|z|))`.
pub fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    let cdf_tail = 0.5 * (1.0 - erf_approx(z.abs() / std::f64::consts::SQRT_2));
    (2.0 * cdf_tail).clamp(0.0, 1.0)
}

/// Inverse standard normal CDF `Phi^-1(p)` (Acklam's rational approximation, accuracy `< 1.15e-9`).
pub fn normal_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383_577_518_672_69e2,
        -3.066479806614716e1,
        2.506628277459239e0,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
        4.374664141464968e0,
        2.938163982698783e0,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996e0,
        3.754408661907416e0,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Student's t critical value `t_{1 - alpha/2, df}` via regularized incomplete beta bisection.
pub fn student_t_ppf(p: f64, df: f64) -> f64 {
    if df > 1e6 {
        return normal_ppf(p);
    }
    let z = normal_ppf(p);
    if df <= 1.0 {
        return (std::f64::consts::PI * (p - 0.5)).tan();
    }
    let target = if p >= 0.5 { p } else { 1.0 - p };
    let mut lo = 0.0_f64;
    let mut hi = z.abs().max(1.0) * (1.0 + 15.0 / df) + 20.0;
    while student_t_cdf(hi, df) < target && hi < 1e8 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if student_t_cdf(mid, df) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let ans = 0.5 * (lo + hi);
    if p >= 0.5 {
        ans
    } else {
        -ans
    }
}

/// Two-sided Student's t p-value `P(|T_df| >= |t|)`.
pub fn student_t_two_sided_p(t: f64, df: f64) -> f64 {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    if df > 1e7 {
        return normal_two_sided_p(t);
    }
    let x = df / (df + t * t);
    reg_inc_beta(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

/// Student's t CDF `P(T_df <= t)`.
pub fn student_t_cdf(t: f64, df: f64) -> f64 {
    if t == 0.0 {
        return 0.5;
    }
    let p_two = student_t_two_sided_p(t, df);
    if t > 0.0 {
        1.0 - 0.5 * p_two
    } else {
        0.5 * p_two
    }
}

/// Upper-tail chi-square p-value `P(Chi2_df >= x)` via regularized upper incomplete gamma `Q(df/2, x/2)`.
pub fn chi2_upper_p(x: f64, df: f64) -> f64 {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let a = 0.5 * df;
    let z = 0.5 * x;
    if z < a + 1.0 {
        // Series representation for P(a, z) -> Q = 1 - P
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..300 {
            ap += 1.0;
            term *= z / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-z + a * z.ln() - lgamma(a)).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Lentz continued fraction for Q(a, z)
        const TINY: f64 = 1e-30;
        let mut b = z + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=300 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        let q = (-z + a * z.ln() - lgamma(a)).exp() * h;
        q.clamp(0.0, 1.0)
    }
}

fn lgamma(x: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        let s = (std::f64::consts::PI * x).sin();
        return std::f64::consts::PI.ln() - s.abs().ln() - lgamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Regularized incomplete beta `I_x(a, b)` via Lentz continued fraction.
pub fn reg_inc_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-30;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-14 {
            break;
        }
    }
    h
}
