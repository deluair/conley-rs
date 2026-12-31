//! Multi-way High-Dimensional Fixed Effects (HDFE) absorption with singleton dropping,
//! alternating projections, and exact absorbed degrees-of-freedom calculation.

use std::collections::{HashMap, HashSet};

use crate::error::{ConleyError, Result};

/// Configuration for multi-way HDFE absorption.
#[derive(Debug, Clone)]
pub struct HdfeSpec {
    /// Fixed-effect group ID vectors, one `Vec<u64>` of length `N` per FE dimension.
    pub fe_cols: Vec<Vec<u64>>,
    /// Whether to iteratively drop singleton observations across all FE dimensions.
    pub drop_singletons: bool,
    /// Convergence tolerance on maximum absolute demeaned update.
    pub tol: f64,
    /// Maximum alternating projection iterations.
    pub max_iter: usize,
}

impl Default for HdfeSpec {
    fn default() -> Self {
        Self {
            fe_cols: Vec::new(),
            drop_singletons: true,
            tol: 1e-12,
            max_iter: 2000,
        }
    }
}

/// Result of HDFE singleton pruning and demeaning.
#[derive(Debug, Clone)]
pub struct HdfeResult {
    /// Retained observation indices (relative to original input `0..N_raw`).
    pub kept_indices: Vec<usize>,
    /// Number of observations dropped as singletons.
    pub n_dropped_singletons: usize,
    /// Absorbed degrees of freedom (`df_a`), accounting for connected components.
    pub df_a: usize,
    /// Demeaned `y` of length `n_kept`.
    pub y_tilde: Vec<f64>,
    /// Demeaned row-major `X` of shape `n_kept x k_x`.
    pub x_tilde: Vec<f64>,
    /// Demeaned row-major `Z_excl` of shape `n_kept x k_z` (empty if `k_z == 0`).
    pub z_tilde: Vec<f64>,
    /// Number of alternating projection iterations executed.
    pub iters: usize,
}

fn dense_remap(raw: &[u64], active: &[usize]) -> (Vec<usize>, usize) {
    let mut map: HashMap<u64, usize> = HashMap::new();
    let mut ids = Vec::with_capacity(active.len());
    let mut next_id = 0usize;
    for &idx in active {
        let g = raw[idx];
        let id = *map.entry(g).or_insert_with(|| {
            let cur = next_id;
            next_id += 1;
            cur
        });
        ids.push(id);
    }
    (ids, next_id)
}

/// Compute bipartite connected components between two dense FE columns `a` and `b` of length `n`.
fn bipartite_components(a: &[usize], ga: usize, b: &[usize], gb: usize) -> usize {
    let total = ga + gb;
    let mut parent: Vec<usize> = (0..total).collect();
    let mut rank = vec![0u8; total];

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for (&u_raw, &v_raw) in a.iter().zip(b.iter()) {
        let u = find(&mut parent, u_raw);
        let v = find(&mut parent, ga + v_raw);
        if u != v {
            if rank[u] < rank[v] {
                parent[u] = v;
            } else if rank[u] > rank[v] {
                parent[v] = u;
            } else {
                parent[v] = u;
                rank[u] += 1;
            }
        }
    }

    let mut roots = HashSet::new();
    for &u_raw in a {
        roots.insert(find(&mut parent, u_raw));
    }
    roots.len()
}

/// Absorb multi-way fixed effects on `(y, X, Z_excl)` using singleton dropping and alternating projections.
pub fn absorb_hdfe(
    y: &[f64],
    x: &[f64],
    k_x: usize,
    z: &[f64],
    k_z: usize,
    spec: &HdfeSpec,
) -> Result<HdfeResult> {
    let n_raw = y.len();
    if n_raw == 0 {
        return Err(ConleyError::DimensionMismatch(
            "empty y in absorb_hdfe".into(),
        ));
    }
    if x.len() != n_raw * k_x {
        return Err(ConleyError::DimensionMismatch(
            "X length mismatch in absorb_hdfe".into(),
        ));
    }
    if z.len() != n_raw * k_z {
        return Err(ConleyError::DimensionMismatch(
            "Z length mismatch in absorb_hdfe".into(),
        ));
    }
    for (dim, col) in spec.fe_cols.iter().enumerate() {
        if col.len() != n_raw {
            return Err(ConleyError::DimensionMismatch(format!(
                "FE dimension {dim} has length {}, expected {n_raw}",
                col.len()
            )));
        }
    }

    let mut kept: Vec<usize> = (0..n_raw).collect();
    if spec.drop_singletons && !spec.fe_cols.is_empty() {
        loop {
            let mut drop_mask = vec![false; kept.len()];
            let mut any_dropped = false;
            for col in &spec.fe_cols {
                let mut counts: HashMap<u64, usize> = HashMap::new();
                for &orig_idx in &kept {
                    *counts.entry(col[orig_idx]).or_insert(0) += 1;
                }
                for (pos, &orig_idx) in kept.iter().enumerate() {
                    if counts.get(&col[orig_idx]).copied().unwrap_or(0) <= 1 {
                        drop_mask[pos] = true;
                        any_dropped = true;
                    }
                }
            }
            if !any_dropped {
                break;
            }
            let mut next_kept = Vec::with_capacity(kept.len());
            for (pos, &orig_idx) in kept.iter().enumerate() {
                if !drop_mask[pos] {
                    next_kept.push(orig_idx);
                }
            }
            kept = next_kept;
            if kept.is_empty() {
                return Err(ConleyError::EmptyAfterPruning(
                    "all observations dropped as fixed-effect singletons".into(),
                ));
            }
        }
    }

    let n = kept.len();
    let n_dropped = n_raw - n;

    let mut y_tilde = Vec::with_capacity(n);
    let mut x_tilde = Vec::with_capacity(n * k_x);
    let mut z_tilde = Vec::with_capacity(n * k_z);
    for &idx in &kept {
        y_tilde.push(y[idx]);
        x_tilde.extend_from_slice(&x[idx * k_x..(idx + 1) * k_x]);
        if k_z > 0 {
            z_tilde.extend_from_slice(&z[idx * k_z..(idx + 1) * k_z]);
        }
    }

    if spec.fe_cols.is_empty() {
        return Ok(HdfeResult {
            kept_indices: kept,
            n_dropped_singletons: 0,
            df_a: 0,
            y_tilde,
            x_tilde,
            z_tilde,
            iters: 0,
        });
    }

    let mut remapped: Vec<(Vec<usize>, usize)> = Vec::with_capacity(spec.fe_cols.len());
    for col in &spec.fe_cols {
        remapped.push(dense_remap(col, &kept));
    }

    let df_a = if remapped.len() == 1 {
        remapped[0].1
    } else {
        let comps =
            bipartite_components(&remapped[0].0, remapped[0].1, &remapped[1].0, remapped[1].1);
        let mut df = remapped[0].1 + remapped[1].1 - comps;
        for (_, g) in remapped.iter().skip(2) {
            df += g.saturating_sub(1);
        }
        df
    };

    // Pack all columns into contiguous column-major buffer for fast cache-friendly alternating projections
    let total_cols = 1 + k_x + k_z;
    let mut cols_buf = vec![0.0_f64; total_cols * n];
    cols_buf[..n].copy_from_slice(&y_tilde);
    for c in 0..k_x {
        let dst = &mut cols_buf[(1 + c) * n..(2 + c) * n];
        for i in 0..n {
            dst[i] = x_tilde[i * k_x + c];
        }
    }
    for c in 0..k_z {
        let dst = &mut cols_buf[(1 + k_x + c) * n..(2 + k_x + c) * n];
        for i in 0..n {
            dst[i] = z_tilde[i * k_z + c];
        }
    }

    let max_g = remapped.iter().map(|r| r.1).max().unwrap_or(1);
    let mut group_sums = vec![0.0_f64; max_g];
    let mut group_counts = vec![0usize; max_g];

    let mut iters = 0usize;
    if remapped.len() == 1 {
        let (ref ids, g) = remapped[0];
        group_counts[..g].fill(0);
        for &id in ids {
            group_counts[id] += 1;
        }
        for c in 0..total_cols {
            let col_slice = &mut cols_buf[c * n..(c + 1) * n];
            group_sums[..g].fill(0.0);
            for (i, &id) in ids.iter().enumerate() {
                group_sums[id] += col_slice[i];
            }
            for grp in 0..g {
                if group_counts[grp] > 0 {
                    group_sums[grp] /= group_counts[grp] as f64;
                }
            }
            for (i, &id) in ids.iter().enumerate() {
                col_slice[i] -= group_sums[id];
            }
        }
        iters = 1;
    } else {
        // Precompute group counts per dimension
        let counts_per_dim: Vec<Vec<usize>> = remapped
            .iter()
            .map(|(ids, g)| {
                let mut cnt = vec![0usize; *g];
                for &id in ids {
                    cnt[id] += 1;
                }
                cnt
            })
            .collect();

        for it in 1..=spec.max_iter {
            iters = it;
            let mut max_delta = 0.0_f64;
            for (dim_idx, (ids, g)) in remapped.iter().enumerate() {
                let cnts = &counts_per_dim[dim_idx];
                for c in 0..total_cols {
                    let col_slice = &mut cols_buf[c * n..(c + 1) * n];
                    group_sums[..*g].fill(0.0);
                    for (i, &id) in ids.iter().enumerate() {
                        group_sums[id] += col_slice[i];
                    }
                    for grp in 0..*g {
                        if cnts[grp] > 0 {
                            let mean = group_sums[grp] / (cnts[grp] as f64);
                            group_sums[grp] = mean;
                            if mean.abs() > max_delta {
                                max_delta = mean.abs();
                            }
                        }
                    }
                    for (i, &id) in ids.iter().enumerate() {
                        col_slice[i] -= group_sums[id];
                    }
                }
            }
            if max_delta <= spec.tol {
                break;
            }
        }
    }

    y_tilde.copy_from_slice(&cols_buf[..n]);
    for c in 0..k_x {
        let src = &cols_buf[(1 + c) * n..(2 + c) * n];
        for i in 0..n {
            x_tilde[i * k_x + c] = src[i];
        }
    }
    for c in 0..k_z {
        let src = &cols_buf[(1 + k_x + c) * n..(2 + k_x + c) * n];
        for i in 0..n {
            z_tilde[i * k_z + c] = src[i];
        }
    }

    Ok(HdfeResult {
        kept_indices: kept,
        n_dropped_singletons: n_dropped,
        df_a,
        y_tilde,
        x_tilde,
        z_tilde,
        iters,
    })
}
