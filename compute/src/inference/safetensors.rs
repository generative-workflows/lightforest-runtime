use std::fs::File;
use std::io::Read;
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};
use safetensors::tensor::{Dtype, Metadata, TensorInfo};

use crate::inference::tensor::{DType, Device, Region, Tensor};

pub struct Weights {
    file: Rc<File>,
    header: Metadata,
    start: u64,
    device: Device,
}

impl Weights {
    pub fn map(mut file: File, device: Device) -> Result<Self> {
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        let length = file.metadata()?.len();
        ensure!(
            size <= 100_000_000 && size + 8 <= length,
            "invalid safetensors header length"
        );
        let mut bytes = vec![0; size as usize];
        file.read_exact(&mut bytes)?;
        // Metadata deserialization validates offsets, dtype widths and shapes.
        let header: Metadata = serde_json::from_slice(&bytes)?;
        let start = size + 8;
        ensure!(
            header.data_len() as u64 == length - start,
            "invalid safetensors payload length"
        );
        Ok(Self {
            file: Rc::new(file),
            header,
            start,
            device,
        })
    }

    pub fn header(&self) -> &Metadata {
        &self.header
    }

    fn lookup(&self, name: &str) -> Result<(&TensorInfo, Region)> {
        let info = self
            .header
            .info(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let (first, end) = info.data_offsets;
        Ok((
            info,
            Region::new(self.file.clone(), self.start + first as u64, end - first),
        ))
    }

    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        self.lookup(name)?.1.read()
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let (info, region) = self.lookup(name)?;
        let dtype = match info.dtype {
            Dtype::F32 => DType::F32,
            Dtype::F16 => DType::F16,
            Dtype::BF16 => DType::BF16,
            Dtype::F64 => DType::F64,
            Dtype::I64 => DType::I64,
            Dtype::I32 => DType::I32,
            Dtype::I8 => DType::I8,
            Dtype::U8 => DType::U8,
            Dtype::F8_E4M3 => DType::F8E4M3,
            other => bail!("unsupported safetensors dtype {other:?}"),
        };
        let shape = info
            .shape
            .iter()
            .copied()
            .map(i64::try_from)
            .collect::<Result<_, _>>()?;
        Tensor::mapped(region, shape, dtype, self.device)
    }
}
