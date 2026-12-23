use anyhow::{Result, bail, ensure};
use cxx::{CxxVector, UniquePtr};

use super::Device;

pub use ffi::{
    Binary, Conv2d, DType, Init, Interpolation, Join, Padding, Partition, Reduction, Unary,
};

// SAFETY: Native functions accept borrowed slices only for the duration of
// each call. The slice returned by bytes borrows contiguous CPU storage
// held by the input handle. C++ exceptions cross as Results.
#[cxx::bridge(namespace = "lightforest")]
mod ffi {
    enum DeviceKind {
        Cpu,
        Cuda,
    }

    struct Placement {
        kind: DeviceKind,
        index: u8,
    }

    struct CudaProperties {
        name: String,
        total_memory: u64,
        major: i32,
        minor: i32,
        multi_processor_count: i32,
    }

    struct Conv2d {
        stride: [i64; 2],
        padding: [i64; 2],
        dilation: [i64; 2],
        groups: i64,
    }

    // Discriminants match ATen's grid_sampler modes.
    enum Interpolation {
        Bilinear = 0,
        Nearest = 1,
        Bicubic = 2,
    }

    enum Padding {
        Zeros = 0,
        Border = 1,
        Reflection = 2,
    }

    enum DType {
        F32,
        F16,
        BF16,
        F64,
        I64,
        I32,
        I8,
        U8,
        F8E4M3,
    }

    enum Init {
        Empty,
        Ones,
        Rand,
        Randn,
        Zeros,
    }

    enum Binary {
        // Pointwise
        Add,
        Div,
        Mul,
        Sub,

        // Layers
        Matmul,
    }

    enum Unary {
        // Construction
        OnesLike,
        ZerosLike,

        // Pointwise
        Abs,
        Cos,
        Exp,
        Log,
        Neg,
        Rsqrt,
        Sin,
        Sqrt,
        Square,

        // Activations
        Gelu,
        Relu,
        Sigmoid,
        Silu,
        Tanh,
    }

    enum Reduction {
        Amax,
        Amin,
        Mean,
        Sum,
    }

    enum Join {
        Cat,
        Stack,
    }

    enum Partition {
        Chunk,
        Split,
    }

    unsafe extern "C++" {
        include!("lightforest-compute/native/aten.h");
        type Handle;
        fn cuda_count() -> Result<u8>;
        fn cuda_current() -> Result<u8>;
        fn cuda_properties(index: u8) -> Result<CudaProperties>;
        fn cuda_synchronize(index: u8) -> Result<()>;
        fn device(t: &Handle) -> Result<Placement>;
        fn create(
            init: Init,
            shape: &[i64],
            dtype: DType,
            device: Placement,
        ) -> Result<UniquePtr<Handle>>;
        fn arange(
            start: f64,
            end: f64,
            step: f64,
            dtype: DType,
            device: Placement,
        ) -> Result<UniquePtr<Handle>>;
        fn dtype(t: &Handle) -> Result<DType>;
        fn from_values(
            values: &[f64],
            dtype: DType,
            device: Placement,
        ) -> Result<UniquePtr<Handle>>;
        fn load_bytes(
            bytes: &[u8],
            shape: &[i64],
            stored: DType,
            target: DType,
            device: Placement,
        ) -> Result<UniquePtr<Handle>>;
        #[cfg(feature = "media")]
        fn copy_pixels(output: Pin<&mut Handle>, index: usize, bytes: &[u8]) -> Result<()>;
        fn bytes(t: &Handle) -> Result<&[u8]>;
        fn sizes(t: &Handle) -> Result<Vec<i64>>;
        fn strides(t: &Handle) -> Result<Vec<i64>>;
        fn offset(t: &Handle) -> Result<i64>;
        fn aliases(x: &Handle, y: &Handle) -> Result<bool>;
        fn view(
            x: &Handle,
            shape: &[i64],
            strides: &[i64],
            offset: i64,
        ) -> Result<UniquePtr<Handle>>;
        fn to(t: &Handle, device: Placement, dtype: DType) -> Result<UniquePtr<Handle>>;
        fn binary(op: Binary, x: &Handle, y: &Handle) -> Result<UniquePtr<Handle>>;
        fn interpolate(
            x: &Handle,
            size: &[i64],
            mode: Interpolation,
            align: bool,
        ) -> Result<UniquePtr<Handle>>;
        fn grid_sample(
            x: &Handle,
            grid: &Handle,
            mode: Interpolation,
            padding: Padding,
            align: bool,
        ) -> Result<UniquePtr<Handle>>;
        fn conv2d(x: &Handle, w: &Handle, options: &Conv2d) -> Result<UniquePtr<Handle>>;
        fn conv2d_bias(
            x: &Handle,
            w: &Handle,
            b: &Handle,
            options: &Conv2d,
        ) -> Result<UniquePtr<Handle>>;
        fn batch_norm(
            x: &Handle,
            mean: &Handle,
            variance: &Handle,
            w: &Handle,
            b: &Handle,
            eps: f64,
        ) -> Result<UniquePtr<Handle>>;
        fn linear(x: &Handle, w: &Handle) -> Result<UniquePtr<Handle>>;
        fn linear_bias(x: &Handle, w: &Handle, bias: &Handle) -> Result<UniquePtr<Handle>>;
        fn rms_norm(x: &Handle, w: &Handle, eps: f64) -> Result<UniquePtr<Handle>>;
        fn unary(op: Unary, x: &Handle) -> Result<UniquePtr<Handle>>;
        fn clamp(x: &Handle, low: f64, high: f64) -> Result<UniquePtr<Handle>>;
        fn pow(x: &Handle, exponent: f64) -> Result<UniquePtr<Handle>>;
        fn softmax(x: &Handle, dim: i64) -> Result<UniquePtr<Handle>>;
        fn reduce(op: Reduction, x: &Handle, dims: &[i64], keep: bool)
        -> Result<UniquePtr<Handle>>;
        fn permute(x: &Handle, dims: &[i64]) -> Result<UniquePtr<Handle>>;
        fn expand(x: &Handle, shape: &[i64]) -> Result<UniquePtr<Handle>>;
        fn squeeze(x: &Handle, dims: &[i64]) -> Result<UniquePtr<Handle>>;
        fn unsqueeze(x: &Handle, dim: i64) -> Result<UniquePtr<Handle>>;
        fn flatten(x: &Handle, first: i64, last: i64) -> Result<UniquePtr<Handle>>;
        fn append(inputs: Pin<&mut CxxVector<Handle>>, x: &Handle) -> Result<()>;
        fn join(op: Join, inputs: &CxxVector<Handle>, dim: i64) -> Result<UniquePtr<Handle>>;
        fn partition(
            op: Partition,
            x: &Handle,
            n: i64,
            dim: i64,
        ) -> Result<UniquePtr<CxxVector<Handle>>>;
        fn attention(q: &Handle, k: &Handle, v: &Handle) -> Result<UniquePtr<Handle>>;
        fn reshape(x: &Handle, shape: &[i64]) -> Result<UniquePtr<Handle>>;
        fn transpose(x: &Handle, a: i64, b: i64) -> Result<UniquePtr<Handle>>;
        fn slice(
            x: &Handle,
            dim: i64,
            first: i64,
            last: i64,
            step: i64,
        ) -> Result<UniquePtr<Handle>>;
        fn select(x: &Handle, dim: i64, index: i64) -> Result<UniquePtr<Handle>>;
        fn gather(x: &Handle, dim: i64, indices: &Handle) -> Result<UniquePtr<Handle>>;
        fn contiguous(x: &Handle) -> Result<UniquePtr<Handle>>;
        fn duplicate(x: &Handle) -> Result<UniquePtr<Handle>>;
        fn retain(t: &Handle) -> Result<UniquePtr<Handle>>;
        fn unpack_nvfp4(
            data: &Handle,
            block: &Handle,
            global: &Handle,
            first: i64,
            output: Pin<&mut Handle>,
        ) -> Result<()>;
        fn copy_columns(output: Pin<&mut Handle>, first: i64, tile: &Handle) -> Result<()>;
        #[allow(dead_code)]
        fn values(x: &Handle) -> Result<Vec<f64>>;
    }
}

impl From<Device> for ffi::Placement {
    fn from(device: Device) -> Self {
        match device {
            Device::Cpu => Self {
                kind: ffi::DeviceKind::Cpu,
                index: 0,
            },
            Device::Cuda(index) => Self {
                kind: ffi::DeviceKind::Cuda,
                index,
            },
        }
    }
}

impl Device {
    pub fn cuda_count() -> Result<u8> {
        Ok(ffi::cuda_count()?)
    }

    pub fn cuda(index: Option<u8>) -> Result<Self> {
        let count = Self::cuda_count()?;
        let index = match index {
            Some(index) => index,
            None => {
                ensure!(count > 0, "CUDA is unavailable");
                ffi::cuda_current()?
            }
        };
        ensure!(index < count, "device cuda:{index} is unavailable");
        Ok(Self::Cuda(index))
    }

    fn cuda_index(self) -> Result<u8> {
        match self {
            Self::Cuda(index) => Ok(index),
            Self::Cpu => bail!("expected a CUDA device, got cpu"),
        }
    }

    pub fn cuda_properties(self) -> Result<ffi::CudaProperties> {
        Ok(ffi::cuda_properties(self.cuda_index()?)?)
    }

    pub fn synchronize(self) -> Result<()> {
        Ok(ffi::cuda_synchronize(self.cuda_index()?)?)
    }
}

/// Owns one ATen tensor handle. ATen tracks shared data and autograd history.
pub struct AtenTensor(UniquePtr<ffi::Handle>);

impl AtenTensor {
    fn new(value: UniquePtr<ffi::Handle>) -> Result<Self> {
        ensure!(!value.is_null(), "ATen returned a null tensor");
        Ok(Self(value))
    }
    pub fn create(init: Init, shape: &[i64], dtype: DType, device: Device) -> Result<Self> {
        Self::new(ffi::create(init, shape, dtype, device.into())?)
    }
    pub fn arange(start: f64, end: f64, step: f64, dtype: DType, device: Device) -> Result<Self> {
        Self::new(ffi::arange(start, end, step, dtype, device.into())?)
    }
    pub fn device(&self) -> Result<Device> {
        let placement = ffi::device(&self.0)?;
        match placement.kind {
            ffi::DeviceKind::Cpu => Ok(Device::Cpu),
            ffi::DeviceKind::Cuda => Ok(Device::Cuda(placement.index)),
            _ => bail!("unsupported ATen device"),
        }
    }
    pub fn dtype(&self) -> Result<DType> {
        Ok(ffi::dtype(&self.0)?)
    }
    pub fn from_values(values: &[f64], dtype: DType, device: Device) -> Result<Self> {
        Self::new(ffi::from_values(values, dtype, device.into())?)
    }
    pub fn load_bytes(
        bytes: &[u8],
        shape: &[i64],
        stored: DType,
        target: DType,
        device: Device,
    ) -> Result<Self> {
        Self::new(ffi::load_bytes(
            bytes,
            shape,
            stored,
            target,
            device.into(),
        )?)
    }
    #[cfg(feature = "media")]
    pub fn copy_pixels(&mut self, index: usize, bytes: &[u8]) -> Result<()> {
        Ok(ffi::copy_pixels(self.0.pin_mut(), index, bytes)?)
    }
    pub fn bytes(&self) -> Result<&[u8]> {
        Ok(ffi::bytes(&self.0)?)
    }
    pub fn sizes(&self) -> Result<Vec<i64>> {
        Ok(ffi::sizes(&self.0)?)
    }
    pub fn strides(&self) -> Result<Vec<i64>> {
        Ok(ffi::strides(&self.0)?)
    }
    pub fn offset(&self) -> Result<i64> {
        Ok(ffi::offset(&self.0)?)
    }
    pub fn aliases(&self, y: &Self) -> Result<bool> {
        Ok(ffi::aliases(&self.0, &y.0)?)
    }
    pub fn view(&self, shape: &[i64], strides: &[i64], offset: i64) -> Result<Self> {
        Self::new(ffi::view(&self.0, shape, strides, offset)?)
    }
    pub fn to(&self, device: Device, dtype: DType) -> Result<Self> {
        Self::new(ffi::to(&self.0, device.into(), dtype)?)
    }
    pub fn binary(&self, op: Binary, y: &Self) -> Result<Self> {
        Self::new(ffi::binary(op, &self.0, &y.0)?)
    }
    pub fn interpolate(&self, size: &[i64], mode: Interpolation, align: bool) -> Result<Self> {
        Self::new(ffi::interpolate(&self.0, size, mode, align)?)
    }
    pub fn grid_sample(
        &self,
        grid: &Self,
        mode: Interpolation,
        padding: Padding,
        align: bool,
    ) -> Result<Self> {
        Self::new(ffi::grid_sample(&self.0, &grid.0, mode, padding, align)?)
    }
    pub fn conv2d(&self, w: &Self, b: Option<&Self>, options: &Conv2d) -> Result<Self> {
        Self::new(match b {
            Some(b) => ffi::conv2d_bias(&self.0, &w.0, &b.0, options)?,
            None => ffi::conv2d(&self.0, &w.0, options)?,
        })
    }
    pub fn batch_norm(
        &self,
        mean: &Self,
        variance: &Self,
        w: &Self,
        b: &Self,
        eps: f64,
    ) -> Result<Self> {
        Self::new(ffi::batch_norm(
            &self.0,
            &mean.0,
            &variance.0,
            &w.0,
            &b.0,
            eps,
        )?)
    }
    pub fn linear(&self, w: &Self) -> Result<Self> {
        Self::new(ffi::linear(&self.0, &w.0)?)
    }
    pub fn linear_bias(&self, w: &Self, bias: &Self) -> Result<Self> {
        Self::new(ffi::linear_bias(&self.0, &w.0, &bias.0)?)
    }
    pub fn rms_norm(&self, w: &Self, eps: f64) -> Result<Self> {
        Self::new(ffi::rms_norm(&self.0, &w.0, eps)?)
    }
    pub fn unary(&self, op: Unary) -> Result<Self> {
        Self::new(ffi::unary(op, &self.0)?)
    }
    pub fn clamp(&self, low: f64, high: f64) -> Result<Self> {
        Self::new(ffi::clamp(&self.0, low, high)?)
    }
    pub fn pow(&self, exponent: f64) -> Result<Self> {
        Self::new(ffi::pow(&self.0, exponent)?)
    }
    pub fn softmax(&self, dim: i64) -> Result<Self> {
        Self::new(ffi::softmax(&self.0, dim)?)
    }
    pub fn reduce(&self, op: Reduction, dims: &[i64], keep: bool) -> Result<Self> {
        Self::new(ffi::reduce(op, &self.0, dims, keep)?)
    }
    pub fn permute(&self, dims: &[i64]) -> Result<Self> {
        Self::new(ffi::permute(&self.0, dims)?)
    }
    pub fn expand(&self, shape: &[i64]) -> Result<Self> {
        Self::new(ffi::expand(&self.0, shape)?)
    }
    pub fn squeeze(&self, dims: &[i64]) -> Result<Self> {
        Self::new(ffi::squeeze(&self.0, dims)?)
    }
    pub fn unsqueeze(&self, dim: i64) -> Result<Self> {
        Self::new(ffi::unsqueeze(&self.0, dim)?)
    }
    pub fn flatten(&self, first: i64, last: i64) -> Result<Self> {
        Self::new(ffi::flatten(&self.0, first, last)?)
    }
    pub fn join<'a>(op: Join, inputs: impl Iterator<Item = &'a Self>, dim: i64) -> Result<Self> {
        let mut handles = CxxVector::new();
        for input in inputs {
            ffi::append(handles.pin_mut(), &input.0)?;
        }
        Self::new(ffi::join(op, &handles, dim)?)
    }
    pub fn partition(&self, op: Partition, n: i64, dim: i64) -> Result<Vec<Self>> {
        ffi::partition(op, &self.0, n, dim)?
            .iter()
            .map(|part| Self::new(ffi::retain(part)?))
            .collect()
    }
    pub fn attention(&self, k: &Self, v: &Self) -> Result<Self> {
        Self::new(ffi::attention(&self.0, &k.0, &v.0)?)
    }
    pub fn reshape(&self, shape: &[i64]) -> Result<Self> {
        Self::new(ffi::reshape(&self.0, shape)?)
    }
    pub fn transpose(&self, a: i64, b: i64) -> Result<Self> {
        Self::new(ffi::transpose(&self.0, a, b)?)
    }
    pub fn slice(&self, dim: i64, first: i64, last: i64, step: i64) -> Result<Self> {
        Self::new(ffi::slice(&self.0, dim, first, last, step)?)
    }
    pub fn select(&self, dim: i64, index: i64) -> Result<Self> {
        Self::new(ffi::select(&self.0, dim, index)?)
    }
    pub fn gather(&self, dim: i64, indices: &Self) -> Result<Self> {
        Self::new(ffi::gather(&self.0, dim, &indices.0)?)
    }
    pub fn contiguous(&self) -> Result<Self> {
        Self::new(ffi::contiguous(&self.0)?)
    }
    pub fn duplicate(&self) -> Result<Self> {
        Self::new(ffi::duplicate(&self.0)?)
    }
    pub fn retain(&self) -> Result<Self> {
        Self::new(ffi::retain(&self.0)?)
    }
    pub fn unpack_nvfp4(
        &mut self,
        data: &Self,
        block: &Self,
        global: &Self,
        first: i64,
    ) -> Result<()> {
        Ok(ffi::unpack_nvfp4(
            &data.0,
            &block.0,
            &global.0,
            first,
            self.0.pin_mut(),
        )?)
    }
    pub fn copy_columns(&mut self, first: i64, tile: &Self) -> Result<()> {
        Ok(ffi::copy_columns(self.0.pin_mut(), first, &tile.0)?)
    }
    #[cfg(test)]
    pub fn values(&self) -> Result<Vec<f64>> {
        Ok(ffi::values(&self.0)?)
    }
}
