mod aten;
mod execution;
#[cfg(feature = "media")]
mod media;
mod ops;
mod storage;

pub mod kernels;

use anyhow::{Result, ensure};

use aten::AtenTensor;
use storage::Storage;

pub use aten::{
    Binary, Conv2d, DType, Init, Interpolation, Join, Padding, Partition, Reduction, Unary,
};
pub use execution::ExecutionContext;
pub use storage::Region;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(u8),
}

impl DType {
    const NAMES: &[(Self, &'static str)] = &[
        (Self::F32, "f32"),
        (Self::F16, "f16"),
        (Self::BF16, "bf16"),
        (Self::F64, "f64"),
        (Self::I64, "i64"),
        (Self::I32, "i32"),
        (Self::I8, "i8"),
        (Self::U8, "u8"),
        (Self::F8E4M3, "f8_e4m3"),
    ];

    pub fn parse(name: &str) -> Result<Self> {
        Self::NAMES
            .iter()
            .find(|(_, n)| *n == name)
            .map(|(d, _)| *d)
            .ok_or_else(|| anyhow::anyhow!("unsupported dtype {name}"))
    }

    pub fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(d, _)| *d == self)
            .map(|(_, n)| *n)
            .expect("all constructed dtypes have names")
    }
}

pub struct Tensor {
    shape: Vec<i64>,
    strides: Vec<i64>,
    dtype: DType,
    device: Device,
    storage: Storage,
}

impl Tensor {
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }
    pub fn strides(&self) -> &[i64] {
        &self.strides
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> Device {
        self.device
    }

    fn allocated(value: AtenTensor) -> Result<Self> {
        Ok(Self {
            shape: value.sizes()?,
            strides: value.strides()?,
            dtype: value.dtype()?,
            device: value.device()?,
            storage: Storage::Allocated(value),
        })
    }

    fn view(&self, value: AtenTensor) -> Result<Self> {
        Ok(Self {
            shape: value.sizes()?,
            strides: value.strides()?,
            storage: self.storage.view(value)?,
            dtype: self.dtype,
            device: self.device,
        })
    }

    pub fn mapped(region: Region, shape: Vec<i64>, dtype: DType, device: Device) -> Result<Self> {
        let mut strides = vec![1i64; shape.len()];
        let mut stride = 1i64;
        for (&size, slot) in shape.iter().zip(&mut strides).rev() {
            ensure!(size >= 0, "invalid dimension");
            *slot = stride;
            stride = stride
                .checked_mul(size.max(1))
                .ok_or_else(|| anyhow::anyhow!("stride overflow"))?;
        }
        let storage = Storage::mapped(region, dtype, shape.clone());
        Ok(Self {
            shape,
            strides,
            dtype,
            device,
            storage,
        })
    }

    pub fn rebind(&self, dtype: DType) -> Result<Self> {
        Ok(Self {
            dtype,
            storage: self.storage.rebind()?,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            device: self.device,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::safetensors::Weights;
    use std::fs::File;

    fn values(t: &Tensor) -> Vec<f64> {
        ExecutionContext::default()
            .acquire(t)
            .unwrap()
            .values()
            .unwrap()
    }

    #[test]
    fn cuda_computes_dense_results_and_materializes_weights_on_demand() -> Result<()> {
        if Device::cuda_count()? == 0 {
            return Ok(());
        }
        let gpu = Device::cuda(None)?;
        let ctx = ExecutionContext::default();
        let x = Tensor::from_values(&[1., 2., 3., 4.], DType::F32, gpu)?.reshape(&ctx, &[2, 2])?;
        let y = x.binary(&ctx, Binary::Matmul, &x)?;
        assert_eq!(y.device(), gpu);
        assert_eq!(values(&y), [7., 10., 15., 22.]);
        let cpu = y.to(&ctx, Device::Cpu, DType::BF16)?;
        assert_eq!(cpu.device(), Device::Cpu);
        assert_eq!(values(&cpu), [7., 10., 15., 22.]);
        assert!(
            x.binary(&ctx, Binary::Add, &cpu.cast(&ctx, DType::F32)?)
                .is_err()
        );

        let file = Weights::map(File::open("tests/fixtures/tiny.safetensors")?, gpu)?;
        let weight = file.tensor("norm.weight")?.rebind(DType::BF16)?;
        assert_eq!(weight.device(), gpu);
        assert!(!weight.storage.is_resident());
        assert_eq!(ctx.acquire(&weight)?.device()?, gpu);
        assert_eq!(values(&weight), [1., 1.]);
        Ok(())
    }

    #[test]
    fn views_and_gather_use_one_based_indices() -> Result<()> {
        let ctx = ExecutionContext::default();
        let x = Tensor::from_values(&[1., 2., 3., 4., 5., 6.], DType::F32, Device::Cpu)?
            .reshape(&ctx, &[2, 3])?;
        assert_eq!(values(&x.slice(&ctx, 2, 1, 3, 2)?), [1., 3., 4., 6.]);
        let indices = Tensor::from_values(&[-1., 1.], DType::I64, Device::Cpu)?;
        assert_eq!(
            values(&x.index_select(&ctx, 1, &indices)?),
            [4., 5., 6., 1., 2., 3.]
        );
        assert_eq!(
            values(&x.binary(&ctx, Binary::Matmul, &x.transpose(&ctx, 1, 2)?)?),
            [14., 32., 32., 77.]
        );
        Ok(())
    }

    #[test]
    fn pointwise_ops_and_reductions_use_aten_values_and_dtypes() -> Result<()> {
        let ctx = ExecutionContext::default();
        let x = Tensor::arange(-2., 4., 1., DType::I32, Device::Cpu)?.reshape(&ctx, &[2, 3])?;
        let sum = x.reduce(&ctx, Reduction::Sum, Some(2), true)?;
        assert_eq!(sum.dtype().name(), "i64");
        assert_eq!(sum.shape(), [2, 1]);
        assert_eq!(values(&sum), [-3., 6.]);
        let x = x.cast(&ctx, DType::F32)?;
        assert_eq!(
            values(&x.unary(&ctx, Unary::Relu)?),
            [0., 0., 0., 1., 2., 3.]
        );
        assert_eq!(
            values(&x.clamp(&ctx, -1., 2.)?.pow(&ctx, 2.)?),
            [1., 1., 0., 1., 4., 4.]
        );
        assert_eq!(
            values(&x.reduce(&ctx, Reduction::Mean, None, false)?),
            [0.5]
        );
        let sums = x
            .softmax(&ctx, 2)?
            .reduce(&ctx, Reduction::Sum, Some(2), false)?;
        for sum in values(&sums) {
            assert!((sum - 1.).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn split_views_and_joins_preserve_element_order() -> Result<()> {
        let ctx = ExecutionContext::default();
        let x = Tensor::arange(1., 7., 1., DType::F32, Device::Cpu)?.reshape(&ctx, &[2, 3])?;
        let parts = x.partition(&ctx, Partition::Split, 2, 2)?;
        assert_eq!(values(&parts[1]), [3., 6.]);
        let original = ctx.acquire(&x)?;
        assert!(original.aliases(&*ctx.acquire(&parts[1])?)?);
        let joined = Tensor::join(&ctx, Join::Cat, &[&parts[1], &parts[0]], 2)?;
        assert_eq!(values(&joined), [3., 1., 2., 6., 4., 5.]);
        let rows = x.partition(&ctx, Partition::Chunk, 2, 1)?;
        let stacked = Tensor::join(&ctx, Join::Stack, &[&rows[0], &rows[1]], 3)?;
        assert_eq!(values(&stacked), [1., 4., 2., 5., 3., 6.]);
        Ok(())
    }

    #[test]
    fn native_views_retain_storage_and_copies_are_independent() -> Result<()> {
        let ctx = ExecutionContext::default();
        let x = Tensor::from_values(&[1., 2., 3., 4., 5., 6.], DType::F32, Device::Cpu)?
            .reshape(&ctx, &[2, 3])?;
        let original = ctx.acquire(&x)?;
        let indices = Tensor::from_values(&[1.], DType::I64, Device::Cpu)?;
        let transposed = x.transpose(&ctx, 1, 2)?;
        for view in [
            x.slice(&ctx, 2, 2, 3, 1)?,
            x.select(&ctx, 1, 2)?,
            x.reshape(&ctx, &[6])?,
            x.permute(&ctx, &[2, 1])?,
            x.unsqueeze(&ctx, 3)?.expand(&ctx, &[-1, -1, 2])?,
            x.unsqueeze(&ctx, 1)?.squeeze(&ctx, None)?,
            x.flatten(&ctx, None, None)?,
            x.contiguous(&ctx)?,
            x.transpose(&ctx, 1, 2)?,
        ] {
            assert!(original.aliases(&*ctx.acquire(&view)?)?);
        }
        for copy in [
            x.duplicate(&ctx)?,
            x.index_select(&ctx, 1, &indices)?,
            transposed.contiguous(&ctx)?,
            transposed.reshape(&ctx, &[6])?,
            transposed.flatten(&ctx, None, None)?,
        ] {
            assert!(!original.aliases(&*ctx.acquire(&copy)?)?);
        }
        Ok(())
    }

    #[test]
    fn bind_and_prefetch_defer_io_and_reuse_materialization() -> Result<()> {
        let ctx = ExecutionContext::default();
        let file = Weights::map(File::open("tests/fixtures/tiny.safetensors")?, Device::Cpu)?;
        let source = file.tensor("norm.weight")?;
        let bound = source.rebind(DType::BF16)?;
        drop(file);
        ctx.prefetch(&bound);
        assert!(!source.storage.is_resident());
        assert!(!bound.storage.is_resident());
        assert_eq!(source.dtype().name(), "f32");
        assert_eq!(bound.dtype().name(), "bf16");
        assert_eq!(values(&bound), [1., 1.]);
        assert!(bound.storage.is_resident());
        let acquired = ctx.acquire(&bound)?;
        assert!(acquired.aliases(&*ctx.acquire(&bound)?)?);
        drop(bound);
        assert_eq!(acquired.values()?, [1., 1.]);
        let x = Tensor::from_values(&[3., 4.], DType::F32, Device::Cpu)?;
        let result = values(&x.rms_norm(&ctx, &source, 0.)?);
        assert!((result[0] - 3. / 12.5_f64.sqrt()).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn mapped_views_rebind_from_original_bytes() -> Result<()> {
        let ctx = ExecutionContext::default();
        let file = Weights::map(File::open("tests/fixtures/tiny.safetensors")?, Device::Cpu)?;
        let column = file
            .tensor("blocks.1.q.weight")?
            .transpose(&ctx, 1, 2)?
            .select(&ctx, 1, 2)?;
        drop(file);
        let rebound = column.rebind(DType::BF16)?;
        assert_eq!(rebound.strides(), &[2]);
        assert_eq!(values(&rebound), [0., 1.]);
        assert!(column.duplicate(&ctx)?.rebind(DType::BF16).is_err());
        Ok(())
    }

    #[test]
    fn invalid_linear_calls_leave_weights_unloaded() -> Result<()> {
        let ctx = ExecutionContext::default();
        let file = Weights::map(File::open("tests/fixtures/tiny.safetensors")?, Device::Cpu)?;
        let parts = kernels::nvfp4::Parts {
            data: &file.tensor("packed.weight")?,
            block: &file.tensor("packed.weight_scale")?,
            global: &file.tensor("packed.weight_scale_2")?,
        };
        let x = Tensor::from_values(&[1.; 16], DType::F32, Device::Cpu)?;
        assert!(
            parts
                .linear(&ctx, &x, &[1, 16], Some(&x), DType::F32)
                .is_err()
        );
        assert!(!parts.data.storage.is_resident());
        assert!(!parts.block.storage.is_resident());
        assert!(!parts.global.storage.is_resident());
        let input = file.tensor("norm.weight")?;
        let dense = file.tensor("blocks.1.q.weight")?;
        assert!(input.linear(&ctx, &dense, Some(&x)).is_err());
        assert!(!input.storage.is_resident());
        assert!(!dense.storage.is_resident());
        Ok(())
    }

    #[test]
    fn nvfp4_decodes_high_nibble_first() -> Result<()> {
        let ctx = ExecutionContext::default();
        let file = Weights::map(File::open("tests/fixtures/tiny.safetensors")?, Device::Cpu)?;
        let parts = kernels::nvfp4::Parts {
            data: &file.tensor("packed.weight")?,
            block: &file.tensor("packed.weight_scale")?,
            global: &file.tensor("packed.weight_scale_2")?,
        };
        let decoded = parts.dequantize(&ctx, &[1, 16], DType::F32)?;
        assert_eq!(values(&decoded), [2., -4.].repeat(8));
        Ok(())
    }
}
