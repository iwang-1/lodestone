//! Distance kernels with runtime SIMD dispatch.

#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;

/// Distance/similarity metric over `f32` vectors of a fixed dimension.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Squared Euclidean (L2^2).
    L2,
    /// Negative inner product, so that "smaller is closer" holds uniformly.
    Ip,
}

/// A dispatched distance function bound to a metric and a backend.
#[derive(Copy, Clone, Debug)]
pub struct DistanceFn {
    metric: Metric,
    backend: Backend,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Backend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl DistanceFn {
    /// Selects the fastest available backend for this host, once.
    pub fn new(metric: Metric) -> Self {
        let backend = detect_backend();
        DistanceFn { metric, backend }
    }

    /// Forces the portable scalar backend (used as the differential oracle).
    pub fn scalar(metric: Metric) -> Self {
        DistanceFn {
            metric,
            backend: Backend::Scalar,
        }
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the backend name for disclosure in benchmarks/READMEs.
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => "avx512",
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => "neon",
        }
    }

    /// Distance between two equal-length vectors.
    ///
    /// # Panics
    /// If the lengths differ. The SIMD kernels read `a.len()` floats from both slices.
    #[inline]
    pub fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "vector length mismatch");
        match self.backend {
            Backend::Scalar => scalar_distance(self.metric, a, b),
            #[cfg(target_arch = "x86_64")]
            Backend::Avx512 => {
                // SAFETY: backend is only set to Avx512 after runtime detection.
                unsafe { avx512::distance(self.metric, a, b) }
            }
            #[cfg(target_arch = "aarch64")]
            Backend::Neon => {
                // SAFETY: backend is only set to Neon after runtime detection.
                unsafe { neon::distance(self.metric, a, b) }
            }
        }
    }
}

fn detect_backend() -> Backend {
    if std::env::var_os("LODESTONE_FORCE_SCALAR").is_some_and(|v| v == "1") {
        return Backend::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return Backend::Avx512;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Backend::Neon;
        }
    }
    Backend::Scalar
}

/// NaN and infinity would break the ordering every index depends on, so they are refused at the door.
pub(crate) fn assert_finite(v: &[f32]) {
    assert!(
        v.iter().all(|x| x.is_finite()),
        "vector components must be finite"
    );
}

#[inline]
fn scalar_distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::L2 => {
            let mut acc = 0.0f32;
            for i in 0..a.len() {
                let d = a[i] - b[i];
                acc += d * d;
            }
            acc
        }
        Metric::Ip => {
            let mut acc = 0.0f32;
            for i in 0..a.len() {
                acc += a[i] * b[i];
            }
            -acc
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_l2_basic() {
        let d = DistanceFn::scalar(Metric::L2);
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 6.0, 8.0];
        assert!((d.distance(&a, &b) - 50.0).abs() < 1e-4);
    }

    #[test]
    fn scalar_ip_basic() {
        let d = DistanceFn::scalar(Metric::Ip);
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        assert!((d.distance(&a, &b) + 32.0).abs() < 1e-4);
    }
}
