use std::io::{Read, Seek};

use bytemuck::{Pod, cast_slice_mut};
use lightforest_runtime::InstanceContext;
use lightforest_runtime::mlua::{Buffer, Error, FromLua, Lua, Result, Value};

pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

pub type Input = Box<dyn ReadSeek>;

/// Resolve paths once, in the calling instance. FFmpeg only sees a byte stream.
pub struct Source(pub Input);

impl FromLua for Source {
    fn from_lua(value: Value, lua: &Lua) -> Result<Self> {
        match value {
            Value::String(path) => {
                let file = InstanceContext::filesystem(lua)?.open(&path.to_str()?)?;
                Ok(Self(Box::new(file)))
            }
            Value::Buffer(bytes) => Ok(Self(Box::new(bytes.cursor()))),
            _ => Err(Error::runtime("expected a path or an encoded buffer")),
        }
    }
}

/// Reject fractional dimensions and indices instead of truncating them.
pub struct Count<T>(pub T);

impl<T: TryFrom<usize>> FromLua for Count<T> {
    fn from_lua(value: Value, _: &Lua) -> Result<Self> {
        let invalid = || Error::runtime("expected a nonnegative integer in range");
        let n = value.as_usize().ok_or_else(invalid)?;
        Ok(Self(T::try_from(n).map_err(|_| invalid())?))
    }
}

/// Copy directly into aligned native storage.
pub fn read_buffer<T: Pod>(bytes: Buffer) -> Result<Vec<T>> {
    if !bytes.len().is_multiple_of(size_of::<T>()) {
        return Err(Error::runtime("incomplete pixel or sample"));
    }
    let mut values = vec![T::zeroed(); bytes.len() / size_of::<T>()];
    bytes.cursor().read_exact(cast_slice_mut(&mut values))?;
    Ok(values)
}
