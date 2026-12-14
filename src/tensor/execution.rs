use std::ops::Deref;

use anyhow::Result;

use super::{AtenTensor, DType, Device, Init, Tensor};

/// Per-program native execution state. CPU operations finish synchronously.
pub struct ExecutionContext {
    temporary_bytes: i64,
}

impl Default for ExecutionContext {
    fn default() -> Self {
        Self {
            temporary_bytes: 4 * 1024 * 1024,
        }
    }
}

impl ExecutionContext {
    pub fn acquire(&self, tensor: &Tensor) -> Result<ResidentTensor> {
        Ok(ResidentTensor(tensor.storage.acquire(tensor)?))
    }

    pub fn prefetch(&self, _tensor: &Tensor) {
        // Demand reads remain independent of this advisory hint.
    }

    pub fn tile_rows(&self, row_bytes: i64) -> i64 {
        (self.temporary_bytes / row_bytes).max(1)
    }

    pub fn temporary(&self, shape: &[i64], dtype: DType) -> Result<AtenTensor> {
        AtenTensor::create(Init::Empty, shape, dtype, Device::Cpu)
    }

    #[cfg(test)]
    pub fn with_budget(bytes: i64) -> Self {
        Self {
            temporary_bytes: bytes,
        }
    }
}

/// Owns an ATen reference independently of the storage cache. ATen manages
/// reuse of CUDA storage on the default stream.
pub struct ResidentTensor(AtenTensor);

impl Deref for ResidentTensor {
    type Target = AtenTensor;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
