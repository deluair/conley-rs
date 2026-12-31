//! Pure Rust spatial, spatio-temporal, and network HAC econometric inference (`std`-only).
//!
//! Implements:
//! - Conley (1999) spatial & spatio-temporal HAC standard errors with Bartlett, Uniform,
//!   Epanechnikov, and product-Bartlett kernels over spherical Haversine, WGS84 Vincenty,
//!   Conley rectangular, Euclidean, and weighted shortest-path network distances.
//! - Multi-way HDFE absorption (iterative singleton dropping, alternating projections, absorbed DoF)
//!   and 2SLS/IV estimation (`acreg` / `reg2hdfespatial`).
//! - Ball-tree spatial indexing and single-pass multi-cutoff sweep evaluation.
//! - Müller & Watson (2022, 2024) Spatial Correlation Robust (`SCPC`) inference.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod binary_io;
pub mod distance;
pub mod error;
pub mod estimator;
pub mod hdfe;
pub mod linalg;
pub mod scpc;
pub mod spatial_index;

pub use binary_io::{ConleyBinaryDataset, CONLEY_HDR_BYTES, CONLEY_MAGIC};
pub use distance::{
    haversine_km, rectangular_components_km, wgs84_vincenty_km, DistanceMetric, NetworkGraph,
    SpatialKernel, TemporalKernel, DEFAULT_EARTH_RADIUS_KM,
};
pub use error::{ConleyError, Result};
pub use estimator::{fit_conley, ConleyConfig, ConleyInput, ConleyResult, CutoffResult};
pub use hdfe::{absorb_hdfe, HdfeResult, HdfeSpec};
pub use linalg::{clip_psd, invert_matrix, jacobi_eigh, sandwich, solve_linear};
pub use scpc::{compute_scpc, ScpcConfig, ScpcResult};
pub use spatial_index::BallTree;
