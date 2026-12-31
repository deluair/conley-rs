//! Compact binary fixture reader/writer (`CONLEY01`) shared across Pure Rust, Silicon ARM64+NEON, and C `-O3`.

use crate::distance::{DistanceMetric, SpatialKernel, TemporalKernel, DEFAULT_EARTH_RADIUS_KM};
use crate::error::{ConleyError, Result};

/// 8-byte magic header for `CONLEY01` binary datasets.
pub const CONLEY_MAGIC: &[u8; 8] = b"CONLEY01";
/// Fixed header size in bytes.
pub const CONLEY_HDR_BYTES: usize = 64;

/// Parsed `CONLEY01` dataset payload.
#[derive(Debug, Clone)]
pub struct ConleyBinaryDataset {
    /// Number of observations `N`.
    pub n: usize,
    /// Number of regressors `K`.
    pub k: usize,
    /// Spatial kernel ID (`0 = Bartlett`, `1 = Uniform`, `2 = Epanechnikov`).
    pub kernel_id: u64,
    /// Temporal Newey-West lag truncation `L` (`0` = pure spatial).
    pub time_lags: u64,
    /// Spatial cutoff in km.
    pub cutoff_km: f64,
    /// Earth radius in km (default `6371.0`).
    pub radius_km: f64,
    /// Bitflags (`bit 0 = DoF N/(N-K) adjustment`, `bit 1 = has time vector`).
    pub flags: u64,
    /// Row-major regressor matrix `X` (`N x K`).
    pub x: Vec<f64>,
    /// Dependent variable `y` (`N`).
    pub y: Vec<f64>,
    /// Latitude in degrees (`N`).
    pub lat: Vec<f64>,
    /// Longitude in degrees (`N`).
    pub lon: Vec<f64>,
    /// Optional panel time periods (`N`, present when `flags & 2 != 0`).
    pub time: Option<Vec<i64>>,
}

impl ConleyBinaryDataset {
    /// Decode `CONLEY01` bytes with strict bounds and finite-value checks.
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < CONLEY_HDR_BYTES {
            return Err(ConleyError::IoFormat(format!(
                "CONLEY01 buffer too short: {} bytes < {CONLEY_HDR_BYTES}",
                raw.len()
            )));
        }
        if &raw[0..8] != CONLEY_MAGIC {
            return Err(ConleyError::IoFormat(
                "invalid CONLEY01 magic header".into(),
            ));
        }
        let n = read_u64_le(&raw[8..16]) as usize;
        let k = read_u64_le(&raw[16..24]) as usize;
        let kernel_id = read_u64_le(&raw[24..32]);
        let time_lags = read_u64_le(&raw[32..40]);
        let cutoff_km = read_f64_le(&raw[40..48]);
        let radius_km = read_f64_le(&raw[48..56]);
        let flags = read_u64_le(&raw[56..64]);

        if n == 0 || k == 0 {
            return Err(ConleyError::IoFormat(
                "CONLEY01 header has n==0 or k==0".into(),
            ));
        }
        if kernel_id > 2 {
            return Err(ConleyError::IoFormat(format!(
                "unsupported CONLEY01 kernel_id={kernel_id}"
            )));
        }
        if !cutoff_km.is_finite() || cutoff_km <= 0.0 || !radius_km.is_finite() || radius_km <= 0.0
        {
            return Err(ConleyError::IoFormat(
                "CONLEY01 cutoff_km and radius_km must be finite and > 0".into(),
            ));
        }

        let has_time = (flags & 2) != 0;
        let x_elems = n
            .checked_mul(k)
            .ok_or_else(|| ConleyError::IoFormat("n * k overflow".into()))?;
        let f64_count = x_elems
            .checked_add(3 * n)
            .ok_or_else(|| ConleyError::IoFormat("payload element count overflow".into()))?;
        let time_bytes = if has_time {
            n.checked_mul(8)
                .ok_or_else(|| ConleyError::IoFormat("time byte count overflow".into()))?
        } else {
            0
        };
        let expected_bytes = CONLEY_HDR_BYTES
            .checked_add(f64_count * 8)
            .and_then(|b| b.checked_add(time_bytes))
            .ok_or_else(|| ConleyError::IoFormat("byte size overflow".into()))?;
        if raw.len() != expected_bytes {
            return Err(ConleyError::IoFormat(format!(
                "CONLEY01 size mismatch: got {} bytes, expected {expected_bytes}",
                raw.len()
            )));
        }

        let mut off = CONLEY_HDR_BYTES;
        let x = read_f64_vec(raw, &mut off, x_elems)?;
        let y = read_f64_vec(raw, &mut off, n)?;
        let lat = read_f64_vec(raw, &mut off, n)?;
        let lon = read_f64_vec(raw, &mut off, n)?;
        let time = if has_time {
            Some(read_i64_vec(raw, &mut off, n)?)
        } else {
            None
        };

        Ok(Self {
            n,
            k,
            kernel_id,
            time_lags,
            cutoff_km,
            radius_km,
            flags,
            x,
            y,
            lat,
            lon,
            time,
        })
    }

    /// Encode this dataset into `CONLEY01` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.n == 0 || self.k == 0 || self.x.len() != self.n * self.k {
            return Err(ConleyError::DimensionMismatch(
                "invalid dataset shape".into(),
            ));
        }
        let has_time = self.time.is_some();
        let flags = if has_time {
            self.flags | 2
        } else {
            self.flags & !2
        };
        let total = CONLEY_HDR_BYTES
            + (self.n * self.k + 3 * self.n) * 8
            + if has_time { self.n * 8 } else { 0 };
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(CONLEY_MAGIC);
        out.extend_from_slice(&(self.n as u64).to_le_bytes());
        out.extend_from_slice(&(self.k as u64).to_le_bytes());
        out.extend_from_slice(&self.kernel_id.to_le_bytes());
        out.extend_from_slice(&self.time_lags.to_le_bytes());
        out.extend_from_slice(&self.cutoff_km.to_le_bytes());
        out.extend_from_slice(&self.radius_km.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        for &v in &self.x {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.y {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.lat {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.lon {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(ref t) = self.time {
            if t.len() != self.n {
                return Err(ConleyError::DimensionMismatch(
                    "time length mismatch".into(),
                ));
            }
            for &v in t {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Spatial kernel corresponding to `kernel_id`.
    pub fn spatial_kernel(&self) -> SpatialKernel {
        match self.kernel_id {
            1 => SpatialKernel::Uniform,
            2 => SpatialKernel::Epanechnikov,
            _ => SpatialKernel::Bartlett,
        }
    }

    /// Distance metric corresponding to `radius_km`.
    pub fn distance_metric(&self) -> DistanceMetric {
        let r = if self.radius_km > 0.0 {
            self.radius_km
        } else {
            DEFAULT_EARTH_RADIUS_KM
        };
        DistanceMetric::Haversine { radius_km: r }
    }

    /// Optional temporal kernel when `time` is present.
    pub fn temporal_kernel(&self) -> Option<TemporalKernel> {
        self.time.as_ref().map(|_| TemporalKernel::NeweyWest {
            lags: self.time_lags as usize,
        })
    }

    /// Whether finite-sample DoF scaling `N / (N - K)` is enabled.
    pub fn dof_adj(&self) -> bool {
        (self.flags & 1) != 0
    }
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    u64::from_le_bytes(arr)
}

fn read_f64_le(bytes: &[u8]) -> f64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    f64::from_le_bytes(arr)
}

fn read_f64_vec(raw: &[u8], off: &mut usize, count: usize) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let v = read_f64_le(&raw[*off..*off + 8]);
        if !v.is_finite() {
            return Err(ConleyError::NonFiniteInput(
                "non-finite f64 in CONLEY01 payload".into(),
            ));
        }
        out.push(v);
        *off += 8;
    }
    Ok(out)
}

fn read_i64_vec(raw: &[u8], off: &mut usize, count: usize) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&raw[*off..*off + 8]);
        out.push(i64::from_le_bytes(arr));
        *off += 8;
    }
    Ok(out)
}
