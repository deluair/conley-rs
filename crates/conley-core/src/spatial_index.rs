//! Cache-blocked, tree-permuted SoA Ball-tree spatial index and factored O(M K + N K^2)
//! multi-threaded multi-cutoff Conley HAC meat accumulator + Moran's I diagnostic.
//!
//! Key algorithmic optimizations:
//! 1. Tree-permuted Structure-of-Arrays (SoA) storage (`px`, `py`, `pz`, `ca`, `cb`) so leaf scans
//!    are strictly sequential with zero indirect index gathers.
//! 2. Subtree upper-triangle pruning (`node.end <= i + 1`) and squared-distance bounding-ball
//!    pruning (`dist2 > (bound + radius)^2`), avoiding `sqrt` during tree traversal.
//! 3. Chord-to-geodesic Haversine fast path (`2 * R * asin(0.5 * sqrt(c2))` on unit-sphere SoA)
//!    eliminating per-pair `sin`/`cos` calls, plus exact trig-free chord pruning for Uniform kernels.
//! 4. Factored linear-algebra accumulation: accumulates weighted neighbor score vector
//!    `v_i = sum_{j>i} w_ij * s_j` (`O(K)` FMAs per pair) and executes ONE `K x K` outer product
//!    `s_i * v_i^T + v_i * s_i^T` per observation `i`, cutting inner-loop FLOPs by `4x-8x`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::distance::{DistanceMetric, SpatialKernel, TemporalKernel};
use crate::error::{ConleyError, Result};
use crate::linalg::normal_two_sided_p;

const LEAF_SIZE: usize = 32;
const WORK_CHUNK: usize = 64;

#[derive(Debug, Clone, Copy)]
struct Node {
    cx: f64,
    cy: f64,
    cz: f64,
    radius: f64,
    start: usize,
    end: usize,
    left: usize,
    right: usize,
    is_leaf: bool,
}

/// Residual spatial autocorrelation diagnostic (Moran's I, Cliff & Ord 1981).
#[derive(Debug, Clone, Copy)]
pub struct MoranResult {
    /// Spatial cutoff used to define the weight matrix `W`.
    pub cutoff: f64,
    /// Observed Moran's `I = (N / S0) * (u^T W u) / (u^T u)`.
    pub moran_i: f64,
    /// Expected value under null of no spatial autocorrelation `-1 / (N - 1)`.
    pub expected_i: f64,
    /// Analytical variance under randomization assumption (Cliff & Ord 1981).
    pub variance_i: f64,
    /// Standardized normal `z`-statistic `(I - E[I]) / sqrt(Var[I])`.
    pub z_stat: f64,
    /// Two-sided asymptotic normal `p`-value.
    pub p_value: f64,
    /// Sum of spatial weights `S0 = sum_{i!=j} w_ij`.
    pub s0: f64,
    /// Number of active undirected spatial neighbor pairs (`i < j` with `w_ij > 0`).
    pub n_pairs: u64,
}

/// Tree-permuted SoA 3D bounding-ball spatial index over `N` observations.
#[derive(Debug, Clone)]
pub struct BallTree {
    metric: DistanceMetric,
    /// Original observation index at each tree-permuted position `0..n`.
    perm: Vec<usize>,
    /// Tree-permuted primary coordinate (`lat` or `y`).
    ca_perm: Vec<f64>,
    /// Tree-permuted secondary coordinate (`lon` or `x`).
    cb_perm: Vec<f64>,
    /// Tree-permuted 3D embedding coordinates (unit sphere for Haversine; km sphere for WGS84/Rect; planar for Euclidean).
    px: Vec<f64>,
    py: Vec<f64>,
    pz: Vec<f64>,
    nodes: Vec<Node>,
}

#[inline]
fn embed_point(metric: DistanceMetric, a: f64, b: f64) -> [f64; 3] {
    match metric {
        DistanceMetric::Haversine { .. } => {
            // Unit sphere so c2 = ||p - q||^2 in [0, 4] and geodesic d = 2*R*asin(0.5*sqrt(c2))
            let lat = a.to_radians();
            let lon = b.to_radians();
            let (slat, clat) = lat.sin_cos();
            let (slon, clon) = lon.sin_cos();
            [clat * clon, clat * slon, slat]
        }
        DistanceMetric::Wgs84 | DistanceMetric::RectangularConley => {
            const R_CONSERVATIVE: f64 = 6378.137;
            let lat = a.to_radians();
            let lon = b.to_radians();
            let (slat, clat) = lat.sin_cos();
            let (slon, clon) = lon.sin_cos();
            [
                R_CONSERVATIVE * clat * clon,
                R_CONSERVATIVE * clat * slon,
                R_CONSERVATIVE * slat,
            ]
        }
        DistanceMetric::Euclidean => [a, b, 0.0],
    }
}

#[inline]
fn dist3_sq(p: [f64; 3], q: [f64; 3]) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    dx * dx + dy * dy + dz * dz
}

fn chord_bound(metric: DistanceMetric, kernel: SpatialKernel, max_cutoff: f64) -> f64 {
    let is_prod = matches!(kernel, SpatialKernel::BartlettProduct);
    match metric {
        DistanceMetric::Haversine { radius_km } => {
            // Unit-sphere chord length in [0, 2]
            let theta = if is_prod {
                (std::f64::consts::SQRT_2 * max_cutoff / 6_359.0) * 1.05
            } else {
                max_cutoff / radius_km
            };
            let half_theta = (0.5 * theta).min(std::f64::consts::FRAC_PI_2);
            2.0 * half_theta.sin() + 1e-12
        }
        DistanceMetric::Wgs84 => {
            const B_KM: f64 = 6_356.752_314_245;
            const A_KM: f64 = 6_378.137;
            let half_theta = if is_prod {
                ((0.5 * std::f64::consts::SQRT_2 * max_cutoff / 6_359.0) * 1.05)
                    .min(std::f64::consts::FRAC_PI_2)
            } else {
                (max_cutoff / (2.0 * B_KM)).min(std::f64::consts::FRAC_PI_2)
            };
            2.0 * A_KM * half_theta.sin() * 1.005 + 1e-6
        }
        DistanceMetric::Euclidean => {
            let mult = if is_prod {
                std::f64::consts::SQRT_2
            } else {
                1.0
            };
            max_cutoff * mult + 1e-9
        }
        DistanceMetric::RectangularConley => {
            const A_KM: f64 = 6_378.137;
            let scale = if is_prod {
                std::f64::consts::SQRT_2
            } else {
                1.0
            };
            let half_theta =
                ((0.5 * scale * max_cutoff / 6_359.0) * 1.05).min(std::f64::consts::FRAC_PI_2);
            2.0 * A_KM * half_theta.sin() + 1e-6
        }
    }
}

impl BallTree {
    /// Build a tree-permuted SoA Ball-tree over coordinate vectors `coords_a` (`lat`/`y`) and `coords_b` (`lon`/`x`).
    pub fn build(metric: DistanceMetric, coords_a: &[f64], coords_b: &[f64]) -> Result<Self> {
        let n = coords_a.len();
        if n == 0 || coords_b.len() != n {
            return Err(ConleyError::DimensionMismatch(
                "coordinate arrays must be non-empty and equal length".into(),
            ));
        }
        let mut embed = Vec::with_capacity(n);
        for i in 0..n {
            if !coords_a[i].is_finite() || !coords_b[i].is_finite() {
                return Err(ConleyError::NonFiniteInput(format!(
                    "non-finite coordinate at observation {i}"
                )));
            }
            embed.push(embed_point(metric, coords_a[i], coords_b[i]));
        }

        let mut perm: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity((2 * n / LEAF_SIZE).max(8));
        build_recursive(&embed, &mut perm, 0, n, &mut nodes);

        // Permute all coordinate arrays into contiguous tree order (SoA)
        let mut ca_perm = Vec::with_capacity(n);
        let mut cb_perm = Vec::with_capacity(n);
        let mut px = Vec::with_capacity(n);
        let mut py = Vec::with_capacity(n);
        let mut pz = Vec::with_capacity(n);
        for &orig in &perm {
            ca_perm.push(coords_a[orig]);
            cb_perm.push(coords_b[orig]);
            let p = embed[orig];
            px.push(p[0]);
            py.push(p[1]);
            pz.push(p[2]);
        }

        Ok(Self {
            metric,
            perm,
            ca_perm,
            cb_perm,
            px,
            py,
            pz,
            nodes,
        })
    }

    /// Return all `(orig_j, dist_ij)` neighbors within `max_cutoff` of original observation `query_idx`
    /// (including `query_idx` itself with distance `0.0`).
    pub fn query_radius(&self, query_idx: usize, max_cutoff: f64) -> Result<Vec<(usize, f64)>> {
        let n = self.perm.len();
        if query_idx >= n {
            return Err(ConleyError::DimensionMismatch(format!(
                "query_idx {query_idx} >= n {n}"
            )));
        }
        let pos = self
            .perm
            .iter()
            .position(|&p| p == query_idx)
            .ok_or_else(|| ConleyError::DimensionMismatch("query_idx missing in perm".into()))?;

        let qx = self.px[pos];
        let qy = self.py[pos];
        let qz = self.pz[pos];
        let qa = self.ca_perm[pos];
        let qb = self.cb_perm[pos];
        let bound = chord_bound(self.metric, SpatialKernel::Bartlett, max_cutoff);
        let bound_sq = bound * bound;

        let mut out = Vec::new();
        let mut stack = [0usize; 128];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            let dx = qx - node.cx;
            let dy = qy - node.cy;
            let dz = qz - node.cz;
            let max_r = bound + node.radius;
            if dx * dx + dy * dy + dz * dz > max_r * max_r {
                continue;
            }
            if node.is_leaf {
                for j in node.start..node.end {
                    let jx = qx - self.px[j];
                    let jy = qy - self.py[j];
                    let jz = qz - self.pz[j];
                    let c2 = jx * jx + jy * jy + jz * jz;
                    if c2 <= bound_sq {
                        let d = match self.metric {
                            DistanceMetric::Haversine { radius_km } => {
                                2.0 * radius_km * (0.5 * c2.sqrt()).min(1.0).asin()
                            }
                            DistanceMetric::Euclidean => c2.sqrt(),
                            _ => self
                                .metric
                                .distance(qa, qb, self.ca_perm[j], self.cb_perm[j]),
                        };
                        if d <= max_cutoff {
                            out.push((self.perm[j], d));
                        }
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left;
                stack[sp + 1] = node.right;
                sp += 2;
            }
        }
        Ok(out)
    }

    /// Accumulate Conley spatial (and optionally spatio-temporal) HAC meat matrices AND active
    /// undirected neighbor pair counts for all `cutoffs` in a single Ball-tree traversal.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_multi_cutoff_meats_with_counts(
        &self,
        scores: &[f64],
        k: usize,
        cutoffs: &[f64],
        kernel: SpatialKernel,
        time: Option<&[i64]>,
        time_kernel: Option<TemporalKernel>,
        threads: Option<usize>,
    ) -> Result<(Vec<Vec<f64>>, Vec<u64>)> {
        let n = self.perm.len();
        if scores.len() != n * k {
            return Err(ConleyError::DimensionMismatch(
                "scores length mismatch in BallTree::accumulate_multi_cutoff_meats".into(),
            ));
        }
        if cutoffs.is_empty() {
            return Err(ConleyError::InvalidParameter(
                "cutoffs cannot be empty".into(),
            ));
        }
        for &c in cutoffs {
            if !c.is_finite() || c <= 0.0 {
                return Err(ConleyError::InvalidParameter(format!(
                    "spatial cutoff must be finite and > 0, got {c}"
                )));
            }
        }
        if let Some(t) = time {
            if t.len() != n {
                return Err(ConleyError::DimensionMismatch(
                    "time column length mismatch".into(),
                ));
            }
        }

        // Permute scores and optional time into contiguous tree order once (O(N K))
        let mut s_scores = vec![0.0_f64; n * k];
        for (pos, &orig) in self.perm.iter().enumerate() {
            s_scores[pos * k..(pos + 1) * k].copy_from_slice(&scores[orig * k..(orig + 1) * k]);
        }
        let s_time: Option<Vec<i64>> =
            time.map(|t| self.perm.iter().map(|&orig| t[orig]).collect());

        let max_cutoff = cutoffs.iter().copied().fold(0.0_f64, f64::max);
        let bound = chord_bound(self.metric, kernel, max_cutoff);
        let bound_sq = bound * bound;
        let m_cutoffs = cutoffs.len();

        let n_threads = match threads {
            Some(t) => t.max(1),
            None => {
                if n < 512 {
                    1
                } else {
                    thread::available_parallelism()
                        .map(|p| p.get())
                        .unwrap_or(1)
                }
            }
        }
        .min(n.max(1));

        let next_idx = AtomicUsize::new(0);
        let per_thread: Vec<(Vec<f64>, Vec<u64>)> = if n_threads == 1 {
            vec![accumulate_worker(
                self,
                &s_scores,
                k,
                cutoffs,
                kernel,
                s_time.as_deref(),
                time_kernel,
                bound,
                bound_sq,
                &next_idx,
            )]
        } else {
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for _ in 0..n_threads {
                    handles.push(s.spawn(|| {
                        accumulate_worker(
                            self,
                            &s_scores,
                            k,
                            cutoffs,
                            kernel,
                            s_time.as_deref(),
                            time_kernel,
                            bound,
                            bound_sq,
                            &next_idx,
                        )
                    }));
                }
                let mut out = Vec::with_capacity(n_threads);
                for h in handles {
                    if let Ok(res) = h.join() {
                        out.push(res);
                    }
                }
                out
            })
        };

        if per_thread.len() != n_threads {
            return Err(ConleyError::InvalidParameter(
                "worker thread failed during meat accumulation".into(),
            ));
        }

        let kk = k * k;
        let mut meats = vec![vec![0.0_f64; kk]; m_cutoffs];
        let mut pair_counts = vec![0u64; m_cutoffs];
        for (buf, cnts) in &per_thread {
            for m in 0..m_cutoffs {
                pair_counts[m] += cnts[m];
                let src = &buf[m * kk..(m + 1) * kk];
                let dst = &mut meats[m];
                for idx in 0..kk {
                    dst[idx] += src[idx];
                }
            }
        }
        for meat in &mut meats {
            for a in 0..k {
                for b in 0..a {
                    meat[a * k + b] = meat[b * k + a];
                }
            }
        }
        Ok((meats, pair_counts))
    }

    /// Accumulate Conley spatial (and optionally spatio-temporal) HAC meat matrices for all
    /// `cutoffs` in a single Ball-tree traversal.
    #[allow(clippy::too_many_arguments)]
    pub fn accumulate_multi_cutoff_meats(
        &self,
        scores: &[f64],
        k: usize,
        cutoffs: &[f64],
        kernel: SpatialKernel,
        time: Option<&[i64]>,
        time_kernel: Option<TemporalKernel>,
        threads: Option<usize>,
    ) -> Result<Vec<Vec<f64>>> {
        let (meats, _) = self.accumulate_multi_cutoff_meats_with_counts(
            scores,
            k,
            cutoffs,
            kernel,
            time,
            time_kernel,
            threads,
        )?;
        Ok(meats)
    }

    /// Compute Moran's I spatial autocorrelation test on residual vector `residuals` (`N`)
    /// using the spatial weight matrix `w_ij = kernel(d_ij, cutoff)` for `i != j` (`w_ii = 0`).
    ///
    /// Uses Cliff & Ord (1981) randomization variance formula with zero `O(N^2)` memory.
    pub fn morans_i(
        &self,
        residuals: &[f64],
        cutoff: f64,
        kernel: SpatialKernel,
    ) -> Result<MoranResult> {
        let n = self.perm.len();
        if residuals.len() != n || n < 3 {
            return Err(ConleyError::DimensionMismatch(
                "residuals length mismatch or n < 3 in morans_i".into(),
            ));
        }
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(ConleyError::InvalidParameter(
                "Moran's I cutoff must be finite and > 0".into(),
            ));
        }

        // Center residuals into tree-permuted order
        let mean = residuals.iter().sum::<f64>() / (n as f64);
        let mut z = Vec::with_capacity(n);
        let mut m2 = 0.0_f64;
        let mut m4 = 0.0_f64;
        for &orig in &self.perm {
            let zi = residuals[orig] - mean;
            z.push(zi);
            let z2 = zi * zi;
            m2 += z2;
            m4 += z2 * z2;
        }
        if m2 <= 1e-30 {
            return Err(ConleyError::SingularMatrix(
                "zero residual variance in morans_i".into(),
            ));
        }

        let bound = chord_bound(self.metric, kernel, cutoff);
        let bound_sq = bound * bound;
        let is_rect_prod = matches!(kernel, SpatialKernel::BartlettProduct);

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut row_sums = vec![0.0_f64; n];
        let mut num = 0.0_f64;
        let mut n_pairs = 0u64;
        let mut stack = [0usize; 128];

        for i in 0..n {
            let qx = self.px[i];
            let qy = self.py[i];
            let qz = self.pz[i];
            let qa = self.ca_perm[i];
            let qb = self.cb_perm[i];
            let zi = z[i];

            let mut sp = 1usize;
            stack[0] = 0;
            while sp > 0 {
                sp -= 1;
                let node = self.nodes[stack[sp]];
                if node.end <= i + 1 {
                    continue;
                }
                let dx = qx - node.cx;
                let dy = qy - node.cy;
                let dz = qz - node.cz;
                let max_r = bound + node.radius;
                if dx * dx + dy * dy + dz * dz > max_r * max_r {
                    continue;
                }
                if node.is_leaf {
                    let j_start = node.start.max(i + 1);
                    for j in j_start..node.end {
                        let jx = qx - self.px[j];
                        let jy = qy - self.py[j];
                        let jz = qz - self.pz[j];
                        let c2 = jx * jx + jy * jy + jz * jz;
                        if c2 > bound_sq {
                            continue;
                        }
                        let w = if is_rect_prod {
                            kernel.pair_weight(
                                self.metric,
                                qa,
                                qb,
                                self.ca_perm[j],
                                self.cb_perm[j],
                                cutoff,
                            )
                        } else {
                            let d = match self.metric {
                                DistanceMetric::Haversine { radius_km } => {
                                    2.0 * radius_km * (0.5 * c2.sqrt()).min(1.0).asin()
                                }
                                DistanceMetric::Euclidean => c2.sqrt(),
                                _ => self
                                    .metric
                                    .distance(qa, qb, self.ca_perm[j], self.cb_perm[j]),
                            };
                            kernel.weight(d, cutoff)
                        };
                        if w <= 0.0 {
                            continue;
                        }
                        // Symmetric weights w_ij = w_ji = w
                        n_pairs += 1;
                        s0 += 2.0 * w;
                        s1 += 4.0 * w * w;
                        row_sums[i] += w;
                        row_sums[j] += w;
                        num += 2.0 * w * zi * z[j];
                    }
                } else if sp + 2 <= stack.len() {
                    stack[sp] = node.left;
                    stack[sp + 1] = node.right;
                    sp += 2;
                }
            }
        }

        if s0 <= 0.0 {
            return Ok(MoranResult {
                cutoff,
                moran_i: 0.0,
                expected_i: -1.0 / ((n - 1) as f64),
                variance_i: 0.0,
                z_stat: 0.0,
                p_value: 1.0,
                s0: 0.0,
                n_pairs: 0,
            });
        }

        let nf = n as f64;
        let moran_i = (nf / s0) * (num / m2);
        let expected_i = -1.0 / (nf - 1.0);

        // S2 = sum_i (w_{i.} + w_{.i})^2 = sum_i (2 * row_sums[i])^2 (symmetric W)
        let s2: f64 = row_sums.iter().map(|&r| 4.0 * r * r).sum();
        let b2 = nf * m4 / (m2 * m2);
        let s0_sq = s0 * s0;

        // Cliff & Ord (1981) randomization E[I^2]
        let term1 = nf * ((nf * nf - 3.0 * nf + 3.0) * s1 - nf * s2 + 3.0 * s0_sq);
        let term2 = b2 * ((nf * nf - nf) * s1 - 2.0 * nf * s2 + 6.0 * s0_sq);
        let denom = (nf - 1.0) * (nf - 2.0) * (nf - 3.0) * s0_sq;
        let e_i2 = if denom > 0.0 {
            (term1 - term2) / denom
        } else {
            expected_i * expected_i
        };
        let variance_i = (e_i2 - expected_i * expected_i).max(0.0);
        let z_stat = if variance_i > 0.0 {
            (moran_i - expected_i) / variance_i.sqrt()
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_stat);

        Ok(MoranResult {
            cutoff,
            moran_i,
            expected_i,
            variance_i,
            z_stat,
            p_value,
            s0,
            n_pairs,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_worker(
    tree: &BallTree,
    s_scores: &[f64],
    k: usize,
    cutoffs: &[f64],
    kernel: SpatialKernel,
    s_time: Option<&[i64]>,
    time_kernel: Option<TemporalKernel>,
    bound: f64,
    bound_sq: f64,
    next_idx: &AtomicUsize,
) -> (Vec<f64>, Vec<u64>) {
    let n = tree.perm.len();
    let m_cutoffs = cutoffs.len();
    let kk = k * k;
    let mut local_meats = vec![0.0_f64; m_cutoffs * kk];
    let mut local_pairs = vec![0u64; m_cutoffs];

    // Fast path for single cutoff + Haversine (non-product) — the primary high-scale workload!
    if m_cutoffs == 1 && !matches!(kernel, SpatialKernel::BartlettProduct) {
        if let DistanceMetric::Haversine { radius_km } = tree.metric {
            accumulate_haversine_single(
                tree,
                s_scores,
                k,
                cutoffs[0],
                radius_km,
                kernel,
                s_time,
                time_kernel,
                bound,
                bound_sq,
                next_idx,
                &mut local_meats,
                &mut local_pairs[0],
            );
            return (local_meats, local_pairs);
        }
    }

    let is_rect_prod = matches!(kernel, SpatialKernel::BartlettProduct);
    let mut stack = [0usize; 128];
    let mut ws_acc = vec![0.0_f64; m_cutoffs * k];
    let mut weights = vec![0.0_f64; m_cutoffs];
    let px = &tree.px;
    let py = &tree.py;
    let pz = &tree.pz;
    let ca_perm = &tree.ca_perm;
    let cb_perm = &tree.cb_perm;
    let nodes = &tree.nodes;

    loop {
        let start_i = next_idx.fetch_add(WORK_CHUNK, Ordering::Relaxed);
        if start_i >= n {
            break;
        }
        let end_i = (start_i + WORK_CHUNK).min(n);
        for i in start_i..end_i {
            let si = &s_scores[i * k..(i + 1) * k];
            // Self-term
            for m in 0..m_cutoffs {
                let dst = &mut local_meats[m * kk..(m + 1) * kk];
                for a in 0..k {
                    let sia = si[a];
                    for b in a..k {
                        dst[a * k + b] += sia * si[b];
                    }
                }
            }
            ws_acc.fill(0.0);

            let qx = px[i];
            let qy = py[i];
            let qz = pz[i];
            let qa = ca_perm[i];
            let qb = cb_perm[i];
            let ti = s_time.map(|t| t[i]);

            let mut sp = 1usize;
            stack[0] = 0;
            while sp > 0 {
                sp -= 1;
                let node = nodes[stack[sp]];
                if node.end <= i + 1 {
                    continue;
                }
                let dx = qx - node.cx;
                let dy = qy - node.cy;
                let dz = qz - node.cz;
                let max_r = bound + node.radius;
                if dx * dx + dy * dy + dz * dz > max_r * max_r {
                    continue;
                }
                if node.is_leaf {
                    let j_start = node.start.max(i + 1);
                    for j in j_start..node.end {
                        let jx = qx - px[j];
                        let jy = qy - py[j];
                        let jz = qz - pz[j];
                        let c2 = jx * jx + jy * jy + jz * jz;
                        if c2 > bound_sq {
                            continue;
                        }

                        let wt = match (ti, s_time, time_kernel) {
                            (Some(t1), Some(t_arr), Some(tk)) => {
                                let w = tk.weight(t1.abs_diff(t_arr[j]));
                                if w == 0.0 {
                                    continue;
                                }
                                w
                            }
                            _ => 1.0,
                        };

                        let mut any_pos = false;
                        if is_rect_prod {
                            for (m, &c) in cutoffs.iter().enumerate() {
                                let w_sp = kernel.pair_weight(
                                    tree.metric,
                                    qa,
                                    qb,
                                    ca_perm[j],
                                    cb_perm[j],
                                    c,
                                );
                                let w = w_sp * wt;
                                weights[m] = w;
                                if w > 0.0 {
                                    any_pos = true;
                                    local_pairs[m] += 1;
                                }
                            }
                        } else {
                            let d = match tree.metric {
                                DistanceMetric::Haversine { radius_km } => {
                                    2.0 * radius_km * (0.5 * c2.sqrt()).min(1.0).asin()
                                }
                                DistanceMetric::Euclidean => c2.sqrt(),
                                _ => tree.metric.distance(qa, qb, ca_perm[j], cb_perm[j]),
                            };
                            for (m, &c) in cutoffs.iter().enumerate() {
                                let w = kernel.weight(d, c) * wt;
                                weights[m] = w;
                                if w > 0.0 {
                                    any_pos = true;
                                    local_pairs[m] += 1;
                                }
                            }
                        }
                        if !any_pos {
                            continue;
                        }

                        let sj = &s_scores[j * k..(j + 1) * k];
                        for (m, &w) in weights.iter().enumerate() {
                            if w <= 0.0 {
                                continue;
                            }
                            let acc = &mut ws_acc[m * k..(m + 1) * k];
                            for a in 0..k {
                                acc[a] += w * sj[a];
                            }
                        }
                    }
                } else if sp + 2 <= stack.len() {
                    stack[sp] = node.left;
                    stack[sp + 1] = node.right;
                    sp += 2;
                }
            }

            // Single factored outer-product update per (i, m)
            for m in 0..m_cutoffs {
                let acc = &ws_acc[m * k..(m + 1) * k];
                let dst = &mut local_meats[m * kk..(m + 1) * kk];
                for a in 0..k {
                    let sia = si[a];
                    let va = acc[a];
                    for b in a..k {
                        dst[a * k + b] += sia * acc[b] + va * si[b];
                    }
                }
            }
        }
    }

    (local_meats, local_pairs)
}

#[inline(always)]
fn add_scaled(ws_acc: &mut [f64], sj: &[f64], w: f64) {
    for (acc, &sv) in ws_acc.iter_mut().zip(sj.iter()) {
        *acc += w * sv;
    }
}

#[inline(always)]
fn add_unit(ws_acc: &mut [f64], sj: &[f64]) {
    for (acc, &sv) in ws_acc.iter_mut().zip(sj.iter()) {
        *acc += sv;
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_haversine_single(
    tree: &BallTree,
    s_scores: &[f64],
    k: usize,
    cutoff: f64,
    radius_km: f64,
    kernel: SpatialKernel,
    s_time: Option<&[i64]>,
    time_kernel: Option<TemporalKernel>,
    bound: f64,
    bound_sq: f64,
    next_idx: &AtomicUsize,
    local_meat: &mut [f64],
    local_pairs: &mut u64,
) {
    let n = tree.perm.len();
    let px = &tree.px;
    let py = &tree.py;
    let pz = &tree.pz;
    let nodes = &tree.nodes;

    let inv_cutoff = 1.0 / cutoff;
    let two_r = 2.0 * radius_km;
    let half_theta = (cutoff / two_r).min(std::f64::consts::FRAC_PI_2);
    let exact_c2_max = 4.0 * half_theta.sin() * half_theta.sin();

    let mut stack = [0usize; 128];
    let mut ws_acc = vec![0.0_f64; k];
    let mut pairs = 0u64;

    // Hoist kernel & temporal dispatch outside the hot observation/leaf loops
    let has_time = s_time.is_some() && time_kernel.is_some();

    loop {
        let start_i = next_idx.fetch_add(WORK_CHUNK, Ordering::Relaxed);
        if start_i >= n {
            break;
        }
        let end_i = (start_i + WORK_CHUNK).min(n);
        for i in start_i..end_i {
            let si = &s_scores[i * k..(i + 1) * k];
            for a in 0..k {
                let sia = si[a];
                for b in a..k {
                    local_meat[a * k + b] += sia * si[b];
                }
            }
            ws_acc.fill(0.0);

            let qx = px[i];
            let qy = py[i];
            let qz = pz[i];

            let mut sp = 1usize;
            stack[0] = 0;
            if !has_time {
                match kernel {
                    SpatialKernel::Uniform => {
                        while sp > 0 {
                            sp -= 1;
                            let node = nodes[stack[sp]];
                            if node.end <= i + 1 {
                                continue;
                            }
                            let dx = qx - node.cx;
                            let dy = qy - node.cy;
                            let dz = qz - node.cz;
                            let max_r = bound + node.radius;
                            if dx * dx + dy * dy + dz * dz > max_r * max_r {
                                continue;
                            }
                            if node.is_leaf {
                                let j_start = node.start.max(i + 1);
                                let lpx = &px[j_start..node.end];
                                let lpy = &py[j_start..node.end];
                                let lpz = &pz[j_start..node.end];
                                let lsc = &s_scores[j_start * k..node.end * k];
                                for (((&xj, &yj), &zj), sj) in lpx
                                    .iter()
                                    .zip(lpy.iter())
                                    .zip(lpz.iter())
                                    .zip(lsc.chunks_exact(k))
                                {
                                    let jx = qx - xj;
                                    let jy = qy - yj;
                                    let jz = qz - zj;
                                    if jx * jx + jy * jy + jz * jz <= exact_c2_max {
                                        pairs += 1;
                                        add_unit(&mut ws_acc, sj);
                                    }
                                }
                            } else if sp + 2 <= stack.len() {
                                stack[sp] = node.left;
                                stack[sp + 1] = node.right;
                                sp += 2;
                            }
                        }
                    }
                    SpatialKernel::Bartlett => {
                        while sp > 0 {
                            sp -= 1;
                            let node = nodes[stack[sp]];
                            if node.end <= i + 1 {
                                continue;
                            }
                            let dx = qx - node.cx;
                            let dy = qy - node.cy;
                            let dz = qz - node.cz;
                            let max_r = bound + node.radius;
                            if dx * dx + dy * dy + dz * dz > max_r * max_r {
                                continue;
                            }
                            if node.is_leaf {
                                let j_start = node.start.max(i + 1);
                                let lpx = &px[j_start..node.end];
                                let lpy = &py[j_start..node.end];
                                let lpz = &pz[j_start..node.end];
                                let lsc = &s_scores[j_start * k..node.end * k];
                                for (((&xj, &yj), &zj), sj) in lpx
                                    .iter()
                                    .zip(lpy.iter())
                                    .zip(lpz.iter())
                                    .zip(lsc.chunks_exact(k))
                                {
                                    let jx = qx - xj;
                                    let jy = qy - yj;
                                    let jz = qz - zj;
                                    let c2 = jx * jx + jy * jy + jz * jz;
                                    if c2 > bound_sq {
                                        continue;
                                    }
                                    let u = (0.5 * c2.sqrt()).min(1.0);
                                    let d = two_r * u.asin();
                                    let ws = 1.0 - d * inv_cutoff;
                                    if ws > 0.0 {
                                        pairs += 1;
                                        add_scaled(&mut ws_acc, sj, ws);
                                    }
                                }
                            } else if sp + 2 <= stack.len() {
                                stack[sp] = node.left;
                                stack[sp + 1] = node.right;
                                sp += 2;
                            }
                        }
                    }
                    SpatialKernel::Epanechnikov => {
                        while sp > 0 {
                            sp -= 1;
                            let node = nodes[stack[sp]];
                            if node.end <= i + 1 {
                                continue;
                            }
                            let dx = qx - node.cx;
                            let dy = qy - node.cy;
                            let dz = qz - node.cz;
                            let max_r = bound + node.radius;
                            if dx * dx + dy * dy + dz * dz > max_r * max_r {
                                continue;
                            }
                            if node.is_leaf {
                                let j_start = node.start.max(i + 1);
                                let lpx = &px[j_start..node.end];
                                let lpy = &py[j_start..node.end];
                                let lpz = &pz[j_start..node.end];
                                let lsc = &s_scores[j_start * k..node.end * k];
                                for (((&xj, &yj), &zj), sj) in lpx
                                    .iter()
                                    .zip(lpy.iter())
                                    .zip(lpz.iter())
                                    .zip(lsc.chunks_exact(k))
                                {
                                    let jx = qx - xj;
                                    let jy = qy - yj;
                                    let jz = qz - zj;
                                    let c2 = jx * jx + jy * jy + jz * jz;
                                    if c2 > bound_sq {
                                        continue;
                                    }
                                    let u = (0.5 * c2.sqrt()).min(1.0);
                                    let d = two_r * u.asin();
                                    let ratio = d * inv_cutoff;
                                    let ws = 1.0 - ratio * ratio;
                                    if ws > 0.0 {
                                        pairs += 1;
                                        add_scaled(&mut ws_acc, sj, ws);
                                    }
                                }
                            } else if sp + 2 <= stack.len() {
                                stack[sp] = node.left;
                                stack[sp + 1] = node.right;
                                sp += 2;
                            }
                        }
                    }
                    SpatialKernel::BartlettProduct => {}
                }
            } else if let (Some(t_arr), Some(tk)) = (s_time, time_kernel) {
                let t1 = t_arr[i];
                while sp > 0 {
                    sp -= 1;
                    let node = nodes[stack[sp]];
                    if node.end <= i + 1 {
                        continue;
                    }
                    let dx = qx - node.cx;
                    let dy = qy - node.cy;
                    let dz = qz - node.cz;
                    let max_r = bound + node.radius;
                    if dx * dx + dy * dy + dz * dz > max_r * max_r {
                        continue;
                    }
                    if node.is_leaf {
                        let j_start = node.start.max(i + 1);
                        let lpx = &px[j_start..node.end];
                        let lpy = &py[j_start..node.end];
                        let lpz = &pz[j_start..node.end];
                        let ltm = &t_arr[j_start..node.end];
                        let lsc = &s_scores[j_start * k..node.end * k];
                        for ((((&xj, &yj), &zj), &tj), sj) in lpx
                            .iter()
                            .zip(lpy.iter())
                            .zip(lpz.iter())
                            .zip(ltm.iter())
                            .zip(lsc.chunks_exact(k))
                        {
                            let jx = qx - xj;
                            let jy = qy - yj;
                            let jz = qz - zj;
                            let c2 = jx * jx + jy * jy + jz * jz;
                            if c2 > bound_sq {
                                continue;
                            }
                            let wt = tk.weight(t1.abs_diff(tj));
                            if wt == 0.0 {
                                continue;
                            }
                            let w = match kernel {
                                SpatialKernel::Uniform => {
                                    if c2 > exact_c2_max {
                                        continue;
                                    }
                                    wt
                                }
                                SpatialKernel::Bartlett => {
                                    let u = (0.5 * c2.sqrt()).min(1.0);
                                    let d = two_r * u.asin();
                                    let ws = 1.0 - d * inv_cutoff;
                                    if ws <= 0.0 {
                                        continue;
                                    }
                                    ws * wt
                                }
                                SpatialKernel::Epanechnikov => {
                                    let u = (0.5 * c2.sqrt()).min(1.0);
                                    let d = two_r * u.asin();
                                    let ratio = d * inv_cutoff;
                                    let ws = 1.0 - ratio * ratio;
                                    if ws <= 0.0 {
                                        continue;
                                    }
                                    ws * wt
                                }
                                SpatialKernel::BartlettProduct => continue,
                            };
                            pairs += 1;
                            add_scaled(&mut ws_acc, sj, w);
                        }
                    } else if sp + 2 <= stack.len() {
                        stack[sp] = node.left;
                        stack[sp + 1] = node.right;
                        sp += 2;
                    }
                }
            }

            // Single K x K factored outer product for observation i
            for a in 0..k {
                let sia = si[a];
                let va = ws_acc[a];
                for b in a..k {
                    local_meat[a * k + b] += sia * ws_acc[b] + va * si[b];
                }
            }
        }
    }
    *local_pairs += pairs;
}

fn build_recursive(
    embed: &[[f64; 3]],
    perm: &mut [usize],
    start: usize,
    end: usize,
    nodes: &mut Vec<Node>,
) -> usize {
    let count = end - start;
    let mut c = [0.0_f64; 3];
    for &idx in &perm[start..end] {
        let p = embed[idx];
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    let inv = 1.0 / (count as f64);
    c[0] *= inv;
    c[1] *= inv;
    c[2] *= inv;

    let mut max_r2 = 0.0_f64;
    for &idx in &perm[start..end] {
        let d2 = dist3_sq(c, embed[idx]);
        if d2 > max_r2 {
            max_r2 = d2;
        }
    }
    let radius = max_r2.sqrt();

    let node_id = nodes.len();
    nodes.push(Node {
        cx: c[0],
        cy: c[1],
        cz: c[2],
        radius,
        start,
        end,
        left: 0,
        right: 0,
        is_leaf: true,
    });

    if count <= LEAF_SIZE {
        return node_id;
    }

    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for &idx in &perm[start..end] {
        let p = embed[idx];
        for axis in 0..3 {
            if p[axis] < min_p[axis] {
                min_p[axis] = p[axis];
            }
            if p[axis] > max_p[axis] {
                max_p[axis] = p[axis];
            }
        }
    }
    let spans = [
        max_p[0] - min_p[0],
        max_p[1] - min_p[1],
        max_p[2] - min_p[2],
    ];
    let split_axis = if spans[0] >= spans[1] && spans[0] >= spans[2] {
        0
    } else if spans[1] >= spans[2] {
        1
    } else {
        2
    };

    if spans[split_axis] <= 0.0 {
        return node_id;
    }

    let mid = start + count / 2;
    perm[start..end].select_nth_unstable_by(count / 2, |&ia, &ib| {
        embed[ia][split_axis].total_cmp(&embed[ib][split_axis])
    });

    let left = build_recursive(embed, perm, start, mid, nodes);
    let right = build_recursive(embed, perm, mid, end, nodes);
    nodes[node_id].left = left;
    nodes[node_id].right = right;
    nodes[node_id].is_leaf = false;
    node_id
}
