//! Ball-tree spatial index and multi-threaded multi-cutoff HAC meat accumulator.
//!
//! Eliminates O(N^2) pairwise distance matrices via 3D bounding-ball spatial pruning and
//! evaluates multiple spatial cutoffs in a single tree traversal.

use std::thread;

use crate::distance::{DistanceMetric, SpatialKernel, TemporalKernel};
use crate::error::{ConleyError, Result};

const LEAF_SIZE: usize = 32;

#[derive(Debug, Clone, Copy)]
struct Node {
    center: [f64; 3],
    radius: f64,
    start: usize,
    end: usize,
    left: usize,
    right: usize,
    is_leaf: bool,
}

/// 3D bounding-ball spatial index over `N` observations.
#[derive(Debug, Clone)]
pub struct BallTree {
    metric: DistanceMetric,
    coords_a: Vec<f64>,
    coords_b: Vec<f64>,
    embed: Vec<[f64; 3]>,
    perm: Vec<usize>,
    nodes: Vec<Node>,
}

#[inline]
fn embed_point(metric: DistanceMetric, a: f64, b: f64) -> [f64; 3] {
    match metric {
        DistanceMetric::Haversine { radius_km } => {
            let lat = a.to_radians();
            let lon = b.to_radians();
            let (slat, clat) = lat.sin_cos();
            let (slon, clon) = lon.sin_cos();
            [
                radius_km * clat * clon,
                radius_km * clat * slon,
                radius_km * slat,
            ]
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
            let theta = if is_prod {
                // rectangular_components_km uses 111.0 km/deg (~6359.83 km effective radius)
                // and allows |dy| <= cutoff, |dx| <= cutoff (diagonal sqrt(2) * cutoff).
                (std::f64::consts::SQRT_2 * max_cutoff / 6_359.0) * 1.05
            } else {
                max_cutoff / radius_km
            };
            let half_theta = (0.5 * theta).min(std::f64::consts::FRAC_PI_2);
            2.0 * radius_km * half_theta.sin() + 1e-6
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
    /// Build a Ball-tree over coordinate vectors `coords_a` (lat or y) and `coords_b` (lon or x).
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

        Ok(Self {
            metric,
            coords_a: coords_a.to_vec(),
            coords_b: coords_b.to_vec(),
            embed,
            perm,
            nodes,
        })
    }

    /// Return all `(j, dist_ij)` neighbors within `max_cutoff` of observation `query_idx`
    /// (including `query_idx` itself with distance `0.0`).
    pub fn query_radius(&self, query_idx: usize, max_cutoff: f64) -> Result<Vec<(usize, f64)>> {
        if query_idx >= self.coords_a.len() {
            return Err(ConleyError::DimensionMismatch(format!(
                "query_idx {query_idx} >= n {}",
                self.coords_a.len()
            )));
        }
        let q_pt = self.embed[query_idx];
        let qa = self.coords_a[query_idx];
        let qb = self.coords_b[query_idx];
        let bound = chord_bound(self.metric, SpatialKernel::Bartlett, max_cutoff);
        let mut out = Vec::new();
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(nid) = stack.pop() {
            let node = self.nodes[nid];
            let min_dist = dist3_sq(q_pt, node.center).sqrt() - node.radius;
            if min_dist > bound {
                continue;
            }
            if node.is_leaf {
                let bound_sq = bound * bound;
                for &j in &self.perm[node.start..node.end] {
                    if dist3_sq(q_pt, self.embed[j]) <= bound_sq {
                        let d = self
                            .metric
                            .distance(qa, qb, self.coords_a[j], self.coords_b[j]);
                        if d <= max_cutoff {
                            out.push((j, d));
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
        Ok(out)
    }

    /// Accumulate Conley spatial (and optionally spatio-temporal) HAC meat matrices for all
    /// `cutoffs` in a single Ball-tree traversal.
    ///
    /// Returns one `k x k` symmetric meat matrix per cutoff in `cutoffs`.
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
        let n = self.coords_a.len();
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

        let per_thread: Vec<Vec<f64>> = if n_threads == 1 {
            vec![accumulate_worker(
                self,
                scores,
                k,
                cutoffs,
                kernel,
                time,
                time_kernel,
                bound,
                bound_sq,
                0,
                1,
            )]
        } else {
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for tid in 0..n_threads {
                    handles.push(s.spawn(move || {
                        accumulate_worker(
                            self,
                            scores,
                            k,
                            cutoffs,
                            kernel,
                            time,
                            time_kernel,
                            bound,
                            bound_sq,
                            tid,
                            n_threads,
                        )
                    }));
                }
                let mut out = Vec::with_capacity(n_threads);
                for h in handles {
                    if let Ok(buf) = h.join() {
                        out.push(buf);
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
        for buf in &per_thread {
            for m in 0..m_cutoffs {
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
        Ok(meats)
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_worker(
    tree: &BallTree,
    scores: &[f64],
    k: usize,
    cutoffs: &[f64],
    kernel: SpatialKernel,
    time: Option<&[i64]>,
    time_kernel: Option<TemporalKernel>,
    bound: f64,
    bound_sq: f64,
    tid: usize,
    stride: usize,
) -> Vec<f64> {
    let n = tree.coords_a.len();
    let m_cutoffs = cutoffs.len();
    let kk = k * k;
    let mut local_meats = vec![0.0_f64; m_cutoffs * kk];
    let mut stack = Vec::with_capacity(64);
    let mut weights = vec![0.0_f64; m_cutoffs];

    let is_rect_prod = matches!(kernel, SpatialKernel::BartlettProduct);

    for i in (tid..n).step_by(stride) {
        let si = &scores[i * k..(i + 1) * k];
        // Self-term (i == j, spatial weight = 1.0, temporal weight = 1.0)
        for m in 0..m_cutoffs {
            let dst = &mut local_meats[m * kk..(m + 1) * kk];
            for a in 0..k {
                let sia = si[a];
                for b in a..k {
                    dst[a * k + b] += sia * si[b];
                }
            }
        }

        let q_pt = tree.embed[i];
        let qa = tree.coords_a[i];
        let qb = tree.coords_b[i];
        let ti = time.map(|t| t[i]);

        stack.clear();
        stack.push(0usize);
        while let Some(nid) = stack.pop() {
            let node = tree.nodes[nid];
            let min_dist = dist3_sq(q_pt, node.center).sqrt() - node.radius;
            if min_dist > bound {
                continue;
            }
            if node.is_leaf {
                for &j in &tree.perm[node.start..node.end] {
                    if j <= i {
                        continue;
                    }
                    if dist3_sq(q_pt, tree.embed[j]) > bound_sq {
                        continue;
                    }

                    let wt = match (ti, time, time_kernel) {
                        (Some(t1), Some(t_arr), Some(tk)) => {
                            let abs_dt = t1.abs_diff(t_arr[j]);
                            let w = tk.weight(abs_dt);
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
                                tree.coords_a[j],
                                tree.coords_b[j],
                                c,
                            );
                            let w = w_sp * wt;
                            weights[m] = w;
                            if w > 0.0 {
                                any_pos = true;
                            }
                        }
                    } else {
                        let d = tree
                            .metric
                            .distance(qa, qb, tree.coords_a[j], tree.coords_b[j]);
                        for (m, &c) in cutoffs.iter().enumerate() {
                            let w = kernel.weight(d, c) * wt;
                            weights[m] = w;
                            if w > 0.0 {
                                any_pos = true;
                            }
                        }
                    }
                    if !any_pos {
                        continue;
                    }

                    let sj = &scores[j * k..(j + 1) * k];
                    for (m, &w) in weights.iter().enumerate() {
                        if w <= 0.0 {
                            continue;
                        }
                        let dst = &mut local_meats[m * kk..(m + 1) * kk];
                        for a in 0..k {
                            let w_sia = w * si[a];
                            let w_sja = w * sj[a];
                            for b in a..k {
                                dst[a * k + b] += w_sia * sj[b] + w_sja * si[b];
                            }
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }

    local_meats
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
        center: c,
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
