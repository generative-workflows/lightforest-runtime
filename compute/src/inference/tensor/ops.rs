use anyhow::{Context, Result, ensure};

use super::{
    AtenTensor, Binary, Conv2d, DType, Device, ExecutionContext, Init, Interpolation, Join,
    Padding, Partition, Reduction, Tensor, Unary,
};

impl Tensor {
    // Construction
    pub fn arange(start: f64, end: f64, step: f64, dtype: DType, device: Device) -> Result<Self> {
        Self::allocated(AtenTensor::arange(start, end, step, dtype, device)?)
    }

    pub fn create(init: Init, shape: &[i64], dtype: DType, device: Device) -> Result<Self> {
        Self::allocated(AtenTensor::create(init, shape, dtype, device)?)
    }

    pub fn from_values(values: &[f64], dtype: DType, device: Device) -> Result<Self> {
        Self::allocated(AtenTensor::from_values(values, dtype, device)?)
    }

    // Storage
    /// Borrow the logical bytes while the storage (or a packed copy) is resident.
    pub fn with_bytes<R>(
        &self,
        ctx: &ExecutionContext,
        read: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        ensure!(
            self.device == Device::Cpu,
            "move the tensor to CPU before reading its bytes"
        );
        let data = ctx.acquire(self)?.contiguous()?;
        Ok(read(data.bytes()?))
    }

    pub fn cast(&self, ctx: &ExecutionContext, dtype: DType) -> Result<Self> {
        self.to(ctx, self.device, dtype)
    }

    pub fn to(&self, ctx: &ExecutionContext, device: Device, dtype: DType) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.to(device, dtype)?)
    }

    pub fn contiguous(&self, ctx: &ExecutionContext) -> Result<Self> {
        self.view(ctx.acquire(self)?.contiguous()?)
    }

    pub fn duplicate(&self, ctx: &ExecutionContext) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.duplicate()?)
    }

    // Indexing
    pub fn index_select(&self, ctx: &ExecutionContext, dim: i64, indices: &Self) -> Result<Self> {
        let d = self.dimension(dim)?;
        ensure!(
            matches!(indices.dtype, DType::I64 | DType::I32),
            "expected integer indices"
        );
        Self::allocated(ctx.acquire(self)?.gather(d, &*ctx.acquire(indices)?)?)
    }

    pub fn select(&self, ctx: &ExecutionContext, dim: i64, index: i64) -> Result<Self> {
        let d = self.dimension(dim)?;
        ensure!(
            index >= 1 && index <= self.shape[d as usize],
            "index out of range"
        );
        self.view(ctx.acquire(self)?.select(d, index - 1)?)
    }

    pub fn slice(
        &self,
        ctx: &ExecutionContext,
        dim: i64,
        first: i64,
        last: i64,
        step: i64,
    ) -> Result<Self> {
        let d = self.dimension(dim)?;
        ensure!(
            step > 0 && first >= 1 && first <= last && last <= self.shape[d as usize],
            "invalid slice"
        );
        self.view(ctx.acquire(self)?.slice(d, first - 1, last, step)?)
    }

    // Shape
    pub fn expand(&self, ctx: &ExecutionContext, shape: &[i64]) -> Result<Self> {
        self.view(ctx.acquire(self)?.expand(shape)?)
    }

    pub fn flatten(
        &self,
        ctx: &ExecutionContext,
        first: Option<i64>,
        last: Option<i64>,
    ) -> Result<Self> {
        let first = first.map(|d| self.dimension(d)).transpose()?.unwrap_or(0);
        let last = last.map(|d| self.dimension(d)).transpose()?.unwrap_or(-1);
        self.view(ctx.acquire(self)?.flatten(first, last)?)
    }

    pub fn permute(&self, ctx: &ExecutionContext, dims: &[i64]) -> Result<Self> {
        let dims = dims
            .iter()
            .map(|&d| self.dimension(d))
            .collect::<Result<Vec<_>>>()?;
        self.view(ctx.acquire(self)?.permute(&dims)?)
    }

    pub fn reshape(&self, ctx: &ExecutionContext, shape: &[i64]) -> Result<Self> {
        self.view(ctx.acquire(self)?.reshape(shape)?)
    }

    pub fn squeeze(&self, ctx: &ExecutionContext, dim: Option<i64>) -> Result<Self> {
        let dim = dim.map(|d| self.dimension(d)).transpose()?;
        self.view(ctx.acquire(self)?.squeeze(dim.as_slice())?)
    }

    pub fn transpose(&self, ctx: &ExecutionContext, a: i64, b: i64) -> Result<Self> {
        let (a, b) = (self.dimension(a)?, self.dimension(b)?);
        self.view(ctx.acquire(self)?.transpose(a, b)?)
    }

    pub fn unsqueeze(&self, ctx: &ExecutionContext, dim: i64) -> Result<Self> {
        let dim = self.insertion_dimension(dim)?;
        self.view(ctx.acquire(self)?.unsqueeze(dim)?)
    }

    // Pointwise
    pub fn binary(&self, ctx: &ExecutionContext, op: Binary, other: &Self) -> Result<Self> {
        self.check_dtype(other)?;
        let value = ctx.acquire(self)?.binary(op, &*ctx.acquire(other)?)?;
        Self::allocated(value)
    }

    pub fn clamp(&self, ctx: &ExecutionContext, low: f64, high: f64) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.clamp(low, high)?)
    }

    pub fn pow(&self, ctx: &ExecutionContext, exponent: f64) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.pow(exponent)?)
    }

    pub fn unary(&self, ctx: &ExecutionContext, op: Unary) -> Result<Self> {
        Self::allocated(ctx.acquire(self)?.unary(op)?)
    }

    // Reductions
    pub fn reduce(
        &self,
        ctx: &ExecutionContext,
        op: Reduction,
        dim: Option<i64>,
        keep: bool,
    ) -> Result<Self> {
        let dim = dim.map(|d| self.dimension(d)).transpose()?;
        Self::allocated(ctx.acquire(self)?.reduce(op, dim.as_slice(), keep)?)
    }

    // Composition
    pub fn join(ctx: &ExecutionContext, op: Join, inputs: &[&Self], dim: i64) -> Result<Self> {
        let first = inputs.first().context("expected at least one tensor")?;
        let dim = if op == Join::Stack {
            first.insertion_dimension(dim)?
        } else {
            first.dimension(dim)?
        };
        for t in inputs {
            first.check_dtype(t)?;
        }
        let values = inputs
            .iter()
            .map(|t| ctx.acquire(t))
            .collect::<Result<Vec<_>>>()?;
        let result = AtenTensor::join(op, values.iter().map(|t| &**t), dim)?;
        Self::allocated(result)
    }

    pub fn partition(
        &self,
        ctx: &ExecutionContext,
        op: Partition,
        n: i64,
        dim: i64,
    ) -> Result<Vec<Self>> {
        let dim = self.dimension(dim)?;
        ensure!(n > 0, "expected a positive size or chunk count");
        ctx.acquire(self)?
            .partition(op, n, dim)?
            .into_iter()
            .map(|value| self.view(value))
            .collect()
    }

    // Activations
    pub fn softmax(&self, ctx: &ExecutionContext, dim: i64) -> Result<Self> {
        let dim = self.dimension(dim)?;
        Self::allocated(ctx.acquire(self)?.softmax(dim)?)
    }

    // Layers
    pub fn attention(&self, ctx: &ExecutionContext, k: &Self, v: &Self) -> Result<Self> {
        self.check_dtype(k)?;
        self.check_dtype(v)?;
        Self::allocated(
            ctx.acquire(self)?
                .attention(&*ctx.acquire(k)?, &*ctx.acquire(v)?)?,
        )
    }

    pub fn interpolate(
        &self,
        ctx: &ExecutionContext,
        size: &[i64; 2],
        mode: Interpolation,
        align: bool,
    ) -> Result<Self> {
        ensure!(self.shape.len() == 4, "interpolate expects an NCHW tensor");
        ensure!(
            size.iter().all(|&n| n > 0),
            "expected positive output dimensions"
        );
        ensure!(
            mode != Interpolation::Nearest || !align,
            "nearest does not support alignCorners"
        );
        Self::allocated(ctx.acquire(self)?.interpolate(size, mode, align)?)
    }

    pub fn grid_sample(
        &self,
        ctx: &ExecutionContext,
        grid: &Self,
        mode: Interpolation,
        padding: Padding,
        align: bool,
    ) -> Result<Self> {
        self.check_dtype(grid)?;
        Self::allocated(ctx.acquire(self)?.grid_sample(
            &*ctx.acquire(grid)?,
            mode,
            padding,
            align,
        )?)
    }

    pub fn conv2d(
        &self,
        ctx: &ExecutionContext,
        weight: &Self,
        bias: Option<&Self>,
        options: &Conv2d,
    ) -> Result<Self> {
        self.check_dtype(weight)?;
        ensure!(weight.shape.len() == 4, "expected 2D convolution weights");
        ensure!(options.groups > 0, "groups must be positive");
        if let Some(bias) = bias {
            self.check_dtype(bias)?;
        }
        let bias = bias.map(|b| ctx.acquire(b)).transpose()?;
        Self::allocated(ctx.acquire(self)?.conv2d(
            &*ctx.acquire(weight)?,
            bias.as_deref(),
            options,
        )?)
    }

    pub fn batch_norm(
        &self,
        ctx: &ExecutionContext,
        mean: &Self,
        variance: &Self,
        weight: &Self,
        bias: &Self,
        eps: f64,
    ) -> Result<Self> {
        let channels = *self
            .shape
            .get(1)
            .context("batchNorm expects a channel dimension")?;
        ensure!(eps.is_finite() && eps >= 0., "invalid batchNorm epsilon");
        for parameter in [mean, variance, weight, bias] {
            self.check_dtype(parameter)?;
            ensure!(
                parameter.shape == [channels],
                "expected one value per channel"
            );
        }
        Self::allocated(ctx.acquire(self)?.batch_norm(
            &*ctx.acquire(mean)?,
            &*ctx.acquire(variance)?,
            &*ctx.acquire(weight)?,
            &*ctx.acquire(bias)?,
            eps,
        )?)
    }

    pub fn linear(
        &self,
        ctx: &ExecutionContext,
        weight: &Self,
        bias: Option<&Self>,
    ) -> Result<Self> {
        self.check_dtype(weight)?;
        ensure!(
            weight.shape.len() == 2 && self.shape.last() == weight.shape.get(1),
            "invalid linear dimensions"
        );
        if let Some(b) = bias {
            self.check_dtype(b)?;
            ensure!(b.shape == [weight.shape[0]], "invalid bias dimensions");
        }
        let x = ctx.acquire(self)?;
        let w = ctx.acquire(weight)?;
        let value = if let Some(b) = bias {
            x.linear_bias(&w, &*ctx.acquire(b)?)?
        } else {
            x.linear(&w)?
        };
        Self::allocated(value)
    }

    pub fn rms_norm(&self, ctx: &ExecutionContext, weight: &Self, eps: f64) -> Result<Self> {
        self.check_dtype(weight)?;
        ensure!(
            eps.is_finite()
                && eps >= 0.0
                && weight.shape.len() == 1
                && self.shape.last() == weight.shape.first(),
            "invalid rmsNorm arguments"
        );
        Self::allocated(ctx.acquire(self)?.rms_norm(&*ctx.acquire(weight)?, eps)?)
    }

    // Validation
    fn check_dtype(&self, other: &Self) -> Result<()> {
        ensure!(self.dtype == other.dtype, "incompatible dtypes");
        Ok(())
    }

    fn dimension(&self, dim: i64) -> Result<i64> {
        ensure!(
            dim >= 1 && dim <= self.shape.len() as i64,
            "dimension out of range"
        );
        Ok(dim - 1)
    }

    fn insertion_dimension(&self, dim: i64) -> Result<i64> {
        ensure!(
            (1..=self.shape.len() as i64 + 1).contains(&dim),
            "dimension out of range"
        );
        Ok(dim - 1)
    }
}
