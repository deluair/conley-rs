//! Dense linear algebra, matrix sandwiches, symmetric Jacobi eigendecomposition, and distribution helpers.

use crate::error::{ConleyError, Result};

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
    let mut m = vec![0.0_f64; n * (n + 1)];
    for i in 0..n {
        m[i * (n + 1)..i * (n + 1) + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        m[i * (n + 1) + n] = b[i];
    }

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
        if !max_val.is_finite() || max_val < 1e-14 {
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
    let mut aug = vec![0.0_f64; n * w];
    for i in 0..n {
        aug[i * w..i * w + n].copy_from_slice(&a[i * n..(i + 1) * n]);
        aug[i * w + n + i] = 1.0;
    }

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
        if !max_val.is_finite() || max_val < 1e-14 {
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

/// Clip negative eigenvalues of a symmetric `k x k` covariance matrix to `0.0` (`fixest::vcov_fix`).
///
/// Returns `(fixed_matrix, was_modified)`.
pub fn clip_psd(mat: &[f64], k: usize) -> Result<(Vec<f64>, bool)> {
    let (evals, vecs) = jacobi_eigh(mat, k)?;
    let has_neg = evals.iter().any(|&v| v < -1e-15);
    if !has_neg {
        return Ok((mat.to_vec(), false));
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
    Ok((out, true))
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

/// Student's t critical value `t_{1 - alpha/2, df}` via Cornish-Fisher / Wallace-Peizer expansion + normal tail.
///
/// Accurate to `< 1e-4` for all `df >= 1` and exact as `df -> inf`.
pub fn student_t_ppf(p: f64, df: f64) -> f64 {
    if df > 1e6 {
        return normal_ppf(p);
    }
    let z = normal_ppf(p);
    if df <= 1.0 {
        return (std::f64::consts::PI * (p - 0.5)).tan();
    }
    // 5-term Cornish-Fisher asymptotic expansion in 1/df refined by numeric bisection on regularised beta CDF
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
