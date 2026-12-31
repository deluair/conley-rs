//! Pure Rust spatial, spatio-temporal, and network HAC econometric inference (`std`-only).
//!
//! Implements:
//! - Conley (1999) spatial & spatio-temporal HAC standard errors with Bartlett, Uniform,
//!   Epanechnikov, and product-Bartlett kernels over spherical Haversine, WGS84 Vincenty,
//!   Conley rectangular, Euclidean, and weighted shortest-path network distances.
//! - Multi-way HDFE absorption (iterative singleton dropping, alternating projections, absorbed DoF),
//!   pivoted Householder QR rank-deficiency handling, and 2SLS/IV estimation (`acreg` / `reg2hdfespatial`).
//! - Tree-permuted SoA Ball-tree spatial indexing, factored `O(M K + N K^2)` multi-cutoff sweeps,
//!   and Moran's I residual spatial autocorrelation diagnostics.
//! - Publication-grade variance suite: HC0–HC3, CRV1–CRV3, Cameron-Gelbach-Miller two-way clustering,
//!   Driscoll-Kraay (1998) SCC, wild cluster/spatial-block bootstrap, and Müller & Watson (2022, 2024) SCPC.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod binary_io;
pub mod distance;
pub mod error;
pub mod estimator;
pub mod hdfe;
pub mod inference;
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
pub use inference::{
    compute_cluster_vcov, compute_driscoll_kraay_vcov, compute_hc_vcov, compute_sargan_overid,
    compute_twoway_cluster_vcov, spatial_block_ids, wild_cluster_bootstrap, ClusterVcovResult,
    CrvType, HcType, SarganResult, WildBootstrapConfig, WildBootstrapResult, WildWeight,
};
pub use linalg::{
    chi2_upper_p, clip_psd, clip_psd_with_min, invert_matrix, jacobi_eigh, qr_solve_pivoted,
    sandwich, solve_linear, sym_inv_sqrt, QrSolution,
};
pub use scpc::{compute_scpc, ScpcConfig, ScpcResult};
pub use spatial_index::{BallTree, MoranResult};
