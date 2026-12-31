//! Spatial distance metrics (Haversine sphere, WGS84 Vincenty, Euclidean, Conley rectangular),
//! spatial & temporal kernels, and weighted shortest-path network distances.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{ConleyError, Result};

/// Default mean Earth radius in kilometers (matching `fixest` and standard spherical geodesy).
pub const DEFAULT_EARTH_RADIUS_KM: f64 = 6371.0;

/// WGS84 semi-major axis in kilometers.
const WGS84_A_KM: f64 = 6378.137;
/// WGS84 flattening.
const WGS84_F: f64 = 1.0 / 298.257_223_563;
/// WGS84 semi-minor axis in kilometers.
const WGS84_B_KM: f64 = WGS84_A_KM * (1.0 - WGS84_F);

/// Spatial distance metric for coordinate pairs `(lat_or_y, lon_or_x)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DistanceMetric {
    /// Great-circle Haversine distance on a sphere of radius `radius_km` (coordinates in degrees).
    Haversine {
        /// Sphere radius in kilometers (typically `6371.0`).
        radius_km: f64,
    },
    /// Geodesic distance on the WGS84 reference ellipsoid via Vincenty's inverse formula (degrees -> km).
    Wgs84,
    /// Planar 2D Euclidean distance over raw `(coord1, coord2)` coordinates.
    Euclidean,
    /// Conley (1999) rectangular distance in km: `(111*|dlat|, 111*cos(mean_lat)*|dlon|)`.
    RectangularConley,
}

impl Default for DistanceMetric {
    fn default() -> Self {
        Self::Haversine {
            radius_km: DEFAULT_EARTH_RADIUS_KM,
        }
    }
}

impl DistanceMetric {
    /// Validate metric parameters.
    pub fn validate(&self) -> Result<()> {
        if let Self::Haversine { radius_km } = self {
            if !radius_km.is_finite() || *radius_km <= 0.0 {
                return Err(ConleyError::InvalidParameter(
                    "earth radius_km must be finite and > 0".into(),
                ));
            }
        }
        Ok(())
    }

    /// Compute distance between `(lat1, lon1)` and `(lat2, lon2)`.
    pub fn distance(&self, a1: f64, a2: f64, b1: f64, b2: f64) -> f64 {
        match *self {
            Self::Haversine { radius_km } => haversine_km(a1, a2, b1, b2, radius_km),
            Self::Wgs84 => wgs84_vincenty_km(a1, a2, b1, b2),
            Self::Euclidean => {
                let d1 = a1 - b1;
                let d2 = a2 - b2;
                (d1 * d1 + d2 * d2).sqrt()
            }
            Self::RectangularConley => {
                let (dy, dx) = rectangular_components_km(a1, a2, b1, b2);
                (dy * dy + dx * dx).sqrt()
            }
        }
    }
}

/// Spherical Haversine distance in kilometers for coordinates in degrees.
#[inline]
pub fn haversine_km(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
    radius_km: f64,
) -> f64 {
    let lat1 = lat1_deg.to_radians();
    let lon1 = lon1_deg.to_radians();
    let lat2 = lat2_deg.to_radians();
    let lon2 = lon2_deg.to_radians();
    let dlat = lat2 - lat1;
    let dlon = lon2 - lon1;
    let s1 = (0.5 * dlat).sin();
    let s2 = (0.5 * dlon).sin();
    let a = s1 * s1 + lat1.cos() * lat2.cos() * s2 * s2;
    let c = 2.0 * a.clamp(0.0, 1.0).sqrt().asin();
    radius_km * c
}

/// Geodesic distance on the WGS84 ellipsoid in kilometers via Vincenty's inverse formula.
pub fn wgs84_vincenty_km(lat1_deg: f64, lon1_deg: f64, lat2_deg: f64, lon2_deg: f64) -> f64 {
    if (lat1_deg - lat2_deg).abs() < 1e-15 && (lon1_deg - lon2_deg).abs() < 1e-15 {
        return 0.0;
    }
    let phi1 = lat1_deg.to_radians();
    let phi2 = lat2_deg.to_radians();
    let l = (lon2_deg - lon1_deg).to_radians();

    let u1 = ((1.0 - WGS84_F) * phi1.tan()).atan();
    let u2 = ((1.0 - WGS84_F) * phi2.tan()).atan();
    let (sin_u1, cos_u1) = u1.sin_cos();
    let (sin_u2, cos_u2) = u2.sin_cos();

    let mut lam = l;
    let mut sin_sigma = 0.0_f64;
    let mut cos_sigma = 0.0_f64;
    let mut sigma = 0.0_f64;
    let mut cos_sq_alpha = 0.0_f64;
    let mut cos_2sigma_m = 0.0_f64;
    let mut converged = false;

    for _ in 0..200 {
        let (sin_lam, cos_lam) = lam.sin_cos();
        let t1 = cos_u2 * sin_lam;
        let t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam;
        sin_sigma = (t1 * t1 + t2 * t2).sqrt();
        if sin_sigma == 0.0 {
            return 0.0;
        }
        cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lam;
        sigma = sin_sigma.atan2(cos_sigma);
        let sin_alpha = cos_u1 * cos_u2 * sin_lam / sin_sigma;
        cos_sq_alpha = 1.0 - sin_alpha * sin_alpha;
        cos_2sigma_m = if cos_sq_alpha > 1e-18 {
            cos_sigma - 2.0 * sin_u1 * sin_u2 / cos_sq_alpha
        } else {
            0.0
        };
        let c = (WGS84_F / 16.0) * cos_sq_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos_sq_alpha));
        let lam_prev = lam;
        lam = l
            + (1.0 - c)
                * WGS84_F
                * sin_alpha
                * (sigma
                    + c * sin_sigma
                        * (cos_2sigma_m
                            + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));
        if (lam - lam_prev).abs() <= 1e-12 {
            converged = true;
            break;
        }
    }

    if !converged {
        return haversine_km(
            lat1_deg,
            lon1_deg,
            lat2_deg,
            lon2_deg,
            DEFAULT_EARTH_RADIUS_KM,
        );
    }

    let u_sq = cos_sq_alpha * (WGS84_A_KM * WGS84_A_KM - WGS84_B_KM * WGS84_B_KM)
        / (WGS84_B_KM * WGS84_B_KM);
    let big_a = 1.0 + (u_sq / 16384.0) * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
    let big_b = (u_sq / 1024.0) * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));
    let delta_sigma = big_b
        * sin_sigma
        * (cos_2sigma_m
            + (big_b / 4.0)
                * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                    - (big_b / 6.0)
                        * cos_2sigma_m
                        * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                        * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));

    WGS84_B_KM * big_a * (sigma - delta_sigma)
}

/// Rectangular `(dy_km, dx_km)` coordinate distances per Conley (1999) / `fixest`.
#[inline]
pub fn rectangular_components_km(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> (f64, f64) {
    let dy = 111.0 * (lat1_deg - lat2_deg).abs();
    let mean_lat_rad = (0.5 * (lat1_deg + lat2_deg)).to_radians();
    let dx = 111.0 * mean_lat_rad.cos().abs() * (lon1_deg - lon2_deg).abs();
    (dy, dx)
}

/// Spatial HAC kernel applied to pairwise distance `d` and `cutoff`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialKernel {
    /// Bartlett / triangular kernel `max(0, 1 - d / cutoff)`.
    Bartlett,
    /// Uniform / indicator kernel `1.0` if `d <= cutoff` else `0.0` (matches `fixest::vcov_conley`).
    Uniform,
    /// Normalized Epanechnikov kernel `max(0, 1 - (d / cutoff)^2)`.
    Epanechnikov,
    /// Conley (1999) 2D product Bartlett `(1 - dy/cutoff) * (1 - dx/cutoff)` when both `<= cutoff`.
    BartlettProduct,
}

impl SpatialKernel {
    /// Evaluate kernel weight for radial distance `d` and `cutoff > 0`.
    #[inline]
    pub fn weight(&self, dist: f64, cutoff: f64) -> f64 {
        if dist > cutoff || cutoff <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Bartlett => (1.0 - dist / cutoff).max(0.0),
            Self::Uniform => 1.0,
            Self::Epanechnikov => {
                let u = dist / cutoff;
                (1.0 - u * u).max(0.0)
            }
            Self::BartlettProduct => (1.0 - dist / cutoff).max(0.0),
        }
    }

    /// Evaluate kernel weight for a pair of points `(a1, a2)` and `(b1, b2)` under `metric`.
    #[inline]
    pub fn pair_weight(
        &self,
        metric: DistanceMetric,
        a1: f64,
        a2: f64,
        b1: f64,
        b2: f64,
        cutoff: f64,
    ) -> f64 {
        if matches!(self, Self::BartlettProduct) {
            let (dy, dx) = match metric {
                DistanceMetric::Euclidean => ((a1 - b1).abs(), (a2 - b2).abs()),
                _ => rectangular_components_km(a1, a2, b1, b2),
            };
            if dy > cutoff || dx > cutoff {
                0.0
            } else {
                (1.0 - dy / cutoff) * (1.0 - dx / cutoff)
            }
        } else {
            let d = metric.distance(a1, a2, b1, b2);
            self.weight(d, cutoff)
        }
    }
}

/// Temporal HAC kernel combined multiplicatively with spatial weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemporalKernel {
    /// Standard Newey-West Bartlett lag kernel: `1 - |dt| / (lags + 1)` for `|dt| <= lags`.
    NeweyWest {
        /// Maximum serial correlation lag `L` (`0` = contemporaneous only).
        lags: usize,
    },
    /// Continuous Bartlett time cutoff: `1 - |dt| / cutoff` for `|dt| < cutoff`.
    BartlettCutoff {
        /// Strict time distance cutoff (`|dt| < cutoff`).
        cutoff: f64,
    },
    /// Uniform lag window `1.0` for `|dt| <= lags`.
    Uniform {
        /// Maximum lag `L`.
        lags: usize,
    },
}

impl TemporalKernel {
    /// Validate temporal kernel parameters.
    pub fn validate(&self) -> Result<()> {
        if let Self::BartlettCutoff { cutoff } = self {
            if !cutoff.is_finite() || *cutoff <= 0.0 {
                return Err(ConleyError::InvalidParameter(
                    "temporal cutoff must be finite and > 0".into(),
                ));
            }
        }
        Ok(())
    }

    /// Evaluate temporal kernel weight for integer time difference `abs_dt = |t_i - t_j|`.
    #[inline]
    pub fn weight(&self, abs_dt: u64) -> f64 {
        match *self {
            Self::NeweyWest { lags } => {
                if abs_dt > lags as u64 {
                    0.0
                } else {
                    1.0 - (abs_dt as f64) / ((lags + 1) as f64)
                }
            }
            Self::BartlettCutoff { cutoff } => {
                let dt = abs_dt as f64;
                if dt >= cutoff {
                    0.0
                } else {
                    1.0 - dt / cutoff
                }
            }
            Self::Uniform { lags } => {
                if abs_dt <= lags as u64 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

/// Sparse weighted graph for network shortest-path / adjacency HAC distances (`acreg`).
#[derive(Debug, Clone)]
pub struct NetworkGraph {
    n_nodes: usize,
    adj: Vec<Vec<(usize, f64)>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct HeapState {
    dist: f64,
    node: usize,
}

impl Eq for HeapState {}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl NetworkGraph {
    /// Construct a weighted network graph from `(u, v, weight)` edge tuples.
    ///
    /// Edge weights must be finite and non-negative (`>= 0`).
    pub fn from_edges(
        n_nodes: usize,
        edges: &[(usize, usize, f64)],
        directed: bool,
    ) -> Result<Self> {
        if n_nodes == 0 {
            return Err(ConleyError::InvalidParameter(
                "network graph must have at least 1 node".into(),
            ));
        }
        let mut adj = vec![Vec::new(); n_nodes];
        for &(u, v, w) in edges {
            if u >= n_nodes || v >= n_nodes {
                return Err(ConleyError::DimensionMismatch(format!(
                    "edge ({u}, {v}) out of bounds for n_nodes={n_nodes}"
                )));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(ConleyError::InvalidParameter(format!(
                    "network edge weight must be finite and >= 0, got {w}"
                )));
            }
            adj[u].push((v, w));
            if !directed && u != v {
                adj[v].push((u, w));
            }
        }
        Ok(Self { n_nodes, adj })
    }

    /// Number of nodes in the graph.
    pub fn num_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Compute exact shortest-path distances from `source` to all reachable nodes within `max_cutoff`.
    pub fn shortest_paths_within_cutoff(
        &self,
        source: usize,
        max_cutoff: f64,
    ) -> Result<Vec<(usize, f64)>> {
        if source >= self.n_nodes {
            return Err(ConleyError::DimensionMismatch(format!(
                "source node {source} >= n_nodes {}",
                self.n_nodes
            )));
        }
        if !max_cutoff.is_finite() || max_cutoff < 0.0 {
            return Err(ConleyError::InvalidParameter(
                "network cutoff must be finite and >= 0".into(),
            ));
        }
        let mut dists: HashMap<usize, f64> = HashMap::new();
        let mut heap = BinaryHeap::new();
        dists.insert(source, 0.0);
        heap.push(HeapState {
            dist: 0.0,
            node: source,
        });

        let mut reached = Vec::new();
        while let Some(HeapState { dist, node }) = heap.pop() {
            if dist > max_cutoff {
                break;
            }
            if let Some(&best) = dists.get(&node) {
                if dist > best + 1e-15 {
                    continue;
                }
            }
            reached.push((node, dist));
            for &(nbr, w) in &self.adj[node] {
                let next_d = dist + w;
                if next_d <= max_cutoff {
                    let improve = match dists.get(&nbr) {
                        Some(&cur) => next_d < cur - 1e-15,
                        None => true,
                    };
                    if improve {
                        dists.insert(nbr, next_d);
                        heap.push(HeapState {
                            dist: next_d,
                            node: nbr,
                        });
                    }
                }
            }
        }
        Ok(reached)
    }
}
