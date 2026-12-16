mod mapped;
mod residency;

use anyhow::{Result, bail};

use super::{AtenTensor, DType, Tensor};
use residency::Residency;

pub use mapped::Region;

pub enum Storage {
    Allocated(AtenTensor),
    Mapped {
        region: Region,
        stored: DType,
        original_shape: Vec<i64>,
        offset: i64,
        resident: Residency,
    },
}

impl Storage {
    pub fn mapped(region: Region, stored: DType, original_shape: Vec<i64>) -> Self {
        Self::Mapped {
            region,
            stored,
            original_shape,
            offset: 0,
            resident: Residency::default(),
        }
    }

    // ATen can copy during reshape or contiguous. Only actual aliases retain
    // a reconstructible region and its absolute offset into the original file tensor.
    pub fn view(&self, value: AtenTensor) -> Result<Self> {
        if let Self::Mapped {
            region,
            stored,
            original_shape,
            resident,
            ..
        } = self
            && resident.aliases(&value)?
        {
            return Ok(Self::Mapped {
                region: region.clone(),
                stored: *stored,
                original_shape: original_shape.clone(),
                offset: value.offset()?,
                resident: Residency::from(value),
            });
        }
        Ok(Self::Allocated(value))
    }

    pub fn rebind(&self) -> Result<Self> {
        match self {
            Self::Allocated(_) => bail!("use raw.cast to convert an ordinary allocation"),
            Self::Mapped {
                region,
                stored,
                original_shape,
                offset,
                ..
            } => Ok(Self::Mapped {
                region: region.clone(),
                stored: *stored,
                original_shape: original_shape.clone(),
                offset: *offset,
                resident: Residency::default(),
            }),
        }
    }

    pub fn acquire(&self, tensor: &Tensor) -> Result<AtenTensor> {
        match self {
            Self::Allocated(value) => value.retain(),
            Self::Mapped {
                region,
                stored,
                original_shape,
                offset,
                resident,
            } => resident.get_or_load(|| {
                let bytes = region.read()?;
                let value = AtenTensor::load_bytes(
                    &bytes,
                    original_shape,
                    *stored,
                    tensor.dtype(),
                    tensor.device(),
                )?;
                value.view(tensor.shape(), tensor.strides(), *offset)
            }),
        }
    }
}

#[cfg(test)]
impl Storage {
    pub fn is_resident(&self) -> bool {
        match self {
            Self::Allocated(_) => true,
            Self::Mapped { resident, .. } => resident.is_loaded(),
        }
    }
}
