//! Error types for `conley-core`.

use std::fmt;

/// Result alias for `conley-core` operations.
pub type Result<T> = std::result::Result<T, ConleyError>;

/// Errors returned by `conley-core` estimators, spatial indices, and I/O routines.
#[derive(Debug, Clone, PartialEq)]
pub enum ConleyError {
    /// Input vectors or matrices are empty or have inconsistent dimensions.
    DimensionMismatch(String),
    /// Non-finite (`NaN` or `Inf`) value encountered in numeric input.
    NonFiniteInput(String),
    /// Matrix or normal-equation system is singular or numerically rank-deficient.
    SingularMatrix(String),
    /// Invalid configuration parameter (e.g., negative cutoff, invalid `rho_bar`).
    InvalidParameter(String),
    /// All observations were dropped (e.g., during singleton removal).
    EmptyAfterPruning(String),
    /// Binary or tabular I/O parsing failure.
    IoFormat(String),
}

impl fmt::Display for ConleyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::NonFiniteInput(msg) => write!(f, "non-finite input: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::EmptyAfterPruning(msg) => write!(f, "empty sample after pruning: {msg}"),
            Self::IoFormat(msg) => write!(f, "format error: {msg}"),
        }
    }
}

impl std::error::Error for ConleyError {}
