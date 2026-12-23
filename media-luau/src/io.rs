use std::io::{Cursor, Read, Seek};

use bytemuck::{Pod, cast_slice_mut};
use either::Either;
use lightforest_runtime::mlua::{Buffer, Error, FromLua, Lua, Result, Value};
use lightforest_runtime::{File, InstanceContext};
use positioned_io::SizeCursor;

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
            Value::UserData(_) => Ok(Self(Box::new(SizeCursor::new(File::from_lua(value, lua)?)))),
            _ => Err(Error::runtime("expected a path, file or encoded buffer")),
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

/// Keep the buffer-returning API for small encodes. Files bypass the buffer.
pub type Output = Either<Cursor<Vec<u8>>, SizeCursor<File>>;

pub fn output(lua: &Lua, value: Value) -> Result<Output> {
    let Some(file) = Option::<File>::from_lua(value, lua)? else {
        return Ok(Either::Left(Cursor::default()));
    };
    file.set_len(0)?;
    Ok(Either::Right(SizeCursor::new(file)))
}

pub fn finish(lua: &Lua, output: Output) -> Result<Option<Buffer>> {
    output
        .left()
        .map(|bytes| lua.create_buffer(bytes.into_inner()))
        .transpose()
}
