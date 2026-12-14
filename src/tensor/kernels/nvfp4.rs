//! The CPU implementation decodes only the output rows needed by each tile.
use anyhow::{Context, Result, bail, ensure};

use crate::tensor::{AtenTensor, DType, ExecutionContext, Init, Tensor, execution::ResidentTensor};

pub struct Parts<'a> {
    pub data: &'a Tensor,
    pub block: &'a Tensor,
    pub global: &'a Tensor,
}

struct Inputs {
    data: ResidentTensor,
    block: ResidentTensor,
    global: ResidentTensor,
}

impl Inputs {
    fn decode(&self, output: &mut AtenTensor, first: i64) -> Result<()> {
        output.unpack_nvfp4(&self.data, &self.block, &self.global, first)
    }
}

fn element_bytes(dtype: DType) -> Result<i64> {
    match dtype {
        DType::F16 | DType::BF16 => Ok(2),
        DType::F32 => Ok(4),
        DType::F64 => Ok(8),
        _ => bail!("expected a floating point dtype"),
    }
}

impl Parts<'_> {
    pub fn validate(&self, shape: &[i64]) -> Result<()> {
        let &[rows, cols] = shape else {
            bail!("expected a matrix")
        };
        ensure!(
            rows > 0 && cols > 0 && cols % 16 == 0,
            "expected blocks of 16 weights"
        );
        ensure!(
            self.data.dtype() == DType::U8 && self.data.shape() == [rows, cols / 2],
            "invalid packed weights"
        );
        let padded_rows = rows.checked_add(127).context("row overflow")? / 128 * 128;
        let padded_cols = (cols / 16 + 3) / 4 * 4;
        ensure!(
            self.block.dtype() == DType::F8E4M3 && self.block.shape() == [padded_rows, padded_cols],
            "invalid blocked scales"
        );
        ensure!(
            self.global.dtype() == DType::F32
                && (self.global.shape().is_empty() || self.global.shape() == [1]),
            "invalid global scale"
        );
        Ok(())
    }

    fn acquire(&self, ctx: &ExecutionContext) -> Result<Inputs> {
        Ok(Inputs {
            data: ctx.acquire(self.data)?,
            block: ctx.acquire(self.block)?,
            global: ctx.acquire(self.global)?,
        })
    }

    pub fn dequantize(
        &self,
        ctx: &ExecutionContext,
        shape: &[i64],
        dtype: DType,
    ) -> Result<Tensor> {
        self.validate(shape)?;
        element_bytes(dtype)?;
        let inputs = self.acquire(ctx)?;
        let mut result = AtenTensor::create(Init::Empty, shape, dtype)?;
        inputs.decode(&mut result, 0)?;
        Tensor::allocated(result, self.data.device())
    }

    pub fn linear(
        &self,
        ctx: &ExecutionContext,
        x: &Tensor,
        shape: &[i64],
        bias: Option<&Tensor>,
        dtype: DType,
    ) -> Result<Tensor> {
        self.validate(shape)?;
        let (rows, cols) = (shape[0], shape[1]);
        ensure!(
            x.dtype() == dtype && x.shape().last() == Some(&cols),
            "invalid linear input"
        );
        if let Some(b) = bias {
            ensure!(
                b.shape() == [rows] && b.dtype() == dtype,
                "invalid linear bias"
            );
        }
        let row_bytes = cols
            .checked_mul(element_bytes(dtype)?)
            .context("row size overflow")?;
        let tile_rows = ctx.tile_rows(row_bytes).min(rows);
        let input = ctx.acquire(x)?;
        let bias = bias.map(|b| ctx.acquire(b)).transpose()?;
        let parts = self.acquire(ctx)?;
        let compute = |first, count| {
            // Allocate a distinct tile so ATen can retain it for backward.
            let mut weight = ctx.temporary(&[count, cols], dtype)?;
            parts.decode(&mut weight, first)?;
            match &bias {
                Some(b) => input.linear_bias(&weight, &b.slice(0, first, first + count, 1)?),
                None => input.linear(&weight),
            }
        };
        if tile_rows == rows {
            return Tensor::allocated(compute(0, rows)?, x.device());
        }
        let mut output_shape = x.shape().to_vec();
        *output_shape.last_mut().context("expected a linear input")? = rows;
        let mut result = AtenTensor::create(Init::Empty, &output_shape, dtype)?;
        let mut start = 0;
        while start < rows {
            let count = tile_rows.min(rows - start);
            result.copy_columns(start, &compute(start, count)?)?;
            start += count;
        }
        Tensor::allocated(result, x.device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Device;

    #[test]
    fn tiled_linear_handles_partial_tiles_bias_and_swizzled_scales() -> Result<()> {
        // Seven rows per tile, crossing both the 32- and 128-row boundaries.
        let ctx = ExecutionContext::with_budget(7 * 80 * 4);
        let matrix = |values: &[f64], dtype, shape: &[i64]| {
            Tensor::from_values(values, dtype, Device::Cpu)?.reshape(&ctx, shape)
        };
        let data = matrix(&vec![0x22 as f64; 129 * 40], DType::U8, &[129, 40])?;
        // Five blocks per row. The last block starts a new 4-column scale tile.
        let mut scales = vec![1.; 256 * 8];
        scales[4] = 2.; // row 32, block 0
        scales[512] = 3.; // row 0, block 4
        scales[1024] = 4.; // row 128, block 0
        let block = matrix(&scales, DType::F8E4M3, &[256, 8])?;
        let global = Tensor::from_values(&[0.5], DType::F32, Device::Cpu)?;
        let parts = Parts {
            data: &data,
            block: &block,
            global: &global,
        };
        let x = matrix(&[1.; 160], DType::F32, &[1, 2, 80])?;
        let bias_values: Vec<_> = (0..129).map(f64::from).collect();
        let bias = Tensor::from_values(&bias_values, DType::F32, Device::Cpu)?;
        let output = parts.linear(&ctx, &x, &[129, 80], Some(&bias), DType::F32)?;
        assert_eq!(output.shape(), &[1, 2, 129]);
        let mut expected: Vec<_> = bias_values.iter().map(|b| b + 40.).collect();
        expected[32] += 8.;
        expected[0] += 16.;
        expected[128] += 24.;
        assert_eq!(ctx.acquire(&output)?.values()?, expected.repeat(2));
        Ok(())
    }

    #[test]
    fn sub_row_budget_matches_explicit_dense_linear() -> Result<()> {
        let ctx = ExecutionContext::with_budget(1);
        let data =
            Tensor::from_values(&[44.; 24], DType::U8, Device::Cpu)?.reshape(&ctx, &[3, 8])?;
        let block = Tensor::from_values(&[1.; 512], DType::F8E4M3, Device::Cpu)?
            .reshape(&ctx, &[128, 4])?;
        let global = Tensor::from_values(&[2.], DType::F32, Device::Cpu)?;
        let parts = Parts {
            data: &data,
            block: &block,
            global: &global,
        };
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
            let x = Tensor::from_values(&[1.; 16], dtype, Device::Cpu)?;
            let dense = parts.dequantize(&ctx, &[3, 16], dtype)?;
            let expected = x.linear(&ctx, &dense, None)?;
            let actual = parts.linear(&ctx, &x, &[3, 16], None, dtype)?;
            assert_eq!(
                ctx.acquire(&actual)?.values()?,
                ctx.acquire(&expected)?.values()?
            );
        }
        Ok(())
    }
}
