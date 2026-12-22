use std::ffi::{c_char, c_void};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, NonNull};
use std::slice;

use ffmpeg_sys_next as sys;

use super::error::check;
use crate::{Error, error};

struct State<T> {
    inner: T,
    scratch: Vec<u8>,
    error: Option<io::Error>,
}

struct Context(NonNull<sys::AVIOContext>);

pub struct Io<T> {
    context: Context,
    state: Box<State<T>>,
}

type ReadFn = unsafe extern "C" fn(*mut c_void, *mut u8, i32) -> i32;
type WriteFn = unsafe extern "C" fn(*mut c_void, *const u8, i32) -> i32;
type SeekFn = unsafe extern "C" fn(*mut c_void, i64, i32) -> i64;

impl<T> Io<T> {
    pub fn stream(source: T) -> Result<Self, Error>
    where
        T: Read,
    {
        Self::new(source, Some(read::<T>), None, None)
    }

    pub fn reader(mut source: T) -> Result<Self, Error>
    where
        T: Read + Seek,
    {
        // FFmpeg seeks relative to byte zero. This also accepts the cursor
        // returned directly by a writer after the container trailer.
        source.rewind()?;
        Self::new(source, Some(read::<T>), None, Some(seek::<T>))
    }

    pub fn writer(target: T) -> Result<Self, Error>
    where
        T: Write + Seek,
    {
        Self::new(target, None, Some(write::<T>), Some(seek::<T>))
    }

    fn new(
        inner: T,
        read: Option<ReadFn>,
        write: Option<WriteFn>,
        seek: Option<SeekFn>,
    ) -> Result<Self, Error> {
        const SIZE: i32 = 32 * 1024;
        let mut state = Box::new(State {
            inner,
            scratch: Vec::new(),
            error: None,
        });
        let opaque = ptr::from_mut(&mut *state).cast();
        // SAFETY: AVIO takes an av_malloc buffer. The boxed state has a stable
        // address until after the context closes. Callbacks run synchronously.
        let ptr = unsafe {
            let buffer = sys::av_malloc(SIZE as usize);
            if buffer.is_null() {
                return Err(error::OUT_OF_MEMORY);
            }
            let io = sys::avio_alloc_context(
                buffer.cast(),
                SIZE,
                i32::from(write.is_some()),
                opaque,
                read,
                write,
                seek,
            );
            let Some(io) = NonNull::new(io) else {
                sys::av_free(buffer);
                return Err(error::OUT_OF_MEMORY);
            };
            io
        };
        Ok(Self {
            context: Context(ptr),
            state,
        })
    }

    pub fn attach(&mut self, context: &mut sys::AVFormatContext) {
        context.pb = self.context.0.as_ptr();
        context.flags |= sys::AVFMT_FLAG_CUSTOM_IO;
        context.io_open = Some(deny_open);
    }

    pub fn check(&mut self, operation: &'static str, code: i32) -> Result<i32, Error> {
        if let Some(error) = self.state.error.take() {
            return Err(error.into());
        }
        check(operation, code)
    }

    pub fn flush(&mut self) -> Result<(), Error>
    where
        T: Write,
    {
        // SAFETY: The writer is live and is not inside a callback.
        let status = unsafe {
            sys::avio_flush(self.context.0.as_ptr());
            self.context.0.as_ref().error
        };
        self.check("flush output", status)?;
        self.state.inner.flush()?;
        Ok(())
    }

    pub fn into_inner(self) -> T {
        drop(self.context);
        self.state.inner
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: The format context closes first. AVIO can replace the original
        // buffer, so release the current allocation before freeing the context.
        unsafe {
            sys::av_free(self.0.as_ref().buffer.cast());
            sys::avio_context_free(&mut self.0.as_ptr());
        }
    }
}

unsafe extern "C" fn deny_open(
    _: *mut sys::AVFormatContext,
    _: *mut *mut sys::AVIOContext,
    _: *const c_char,
    _: i32,
    _: *mut *mut sys::AVDictionary,
) -> i32 {
    sys::AVERROR(libc::EACCES)
}

impl<T> State<T> {
    fn invoke(&mut self, f: impl FnOnce(&mut Self) -> io::Result<i64>) -> i64 {
        if self.error.is_some() {
            return i64::from(sys::AVERROR(libc::EIO));
        }
        let result = catch_unwind(AssertUnwindSafe(|| f(self)))
            .unwrap_or_else(|_| Err(io::Error::other("media I/O callback panicked")));
        match result {
            Ok(value) => value,
            Err(error) => {
                self.error = Some(error);
                i64::from(sys::AVERROR(libc::EIO))
            }
        }
    }
}

unsafe extern "C" fn read<T: Read>(opaque: *mut c_void, data: *mut u8, size: i32) -> i32 {
    // SAFETY: AVIO passes the exclusive state of this input.
    let state = unsafe { &mut *opaque.cast::<State<T>>() };
    state.invoke(|state| {
        let buffer = &mut state.scratch;
        // Read needs initialized bytes. AVIO can still seek within the previous
        // buffer after EOF, so touching bytes past the returned count corrupts it.
        buffer.resize(size as usize, 0);
        loop {
            match state.inner.read(buffer) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
                Ok(0) => return Ok(i64::from(sys::AVERROR_EOF)),
                Ok(n) if n <= buffer.len() => {
                    // SAFETY: AVIO provides space for size bytes, separate from our scratch.
                    unsafe { ptr::copy_nonoverlapping(buffer.as_ptr(), data, n) };
                    return Ok(n as i64);
                }
                Ok(_) => return Err(io::ErrorKind::InvalidData.into()),
            }
        }
    }) as i32
}

unsafe extern "C" fn write<T: Write>(opaque: *mut c_void, data: *const u8, size: i32) -> i32 {
    // SAFETY: AVIO supplies an exclusive state and size readable bytes.
    let (state, buffer) = unsafe {
        (
            &mut *opaque.cast::<State<T>>(),
            slice::from_raw_parts(data, size as usize),
        )
    };
    state.invoke(|state| {
        state.inner.write_all(buffer)?;
        Ok(size.into())
    }) as i32
}

unsafe extern "C" fn seek<T: Seek>(opaque: *mut c_void, offset: i64, flags: i32) -> i64 {
    // SAFETY: The state belongs to this context and the call is exclusive.
    let state = unsafe { &mut *opaque.cast::<State<T>>() };
    state.invoke(|state| {
        let cursor = &mut state.inner;
        let invalid = || io::Error::from(io::ErrorKind::InvalidInput);
        let position = match flags & !sys::AVSEEK_FORCE {
            sys::AVSEEK_SIZE => {
                let saved = cursor.stream_position()?;
                let size = cursor.seek(SeekFrom::End(0))?;
                cursor.seek(SeekFrom::Start(saved))?;
                size
            }
            libc::SEEK_SET => {
                cursor.seek(SeekFrom::Start(offset.try_into().map_err(|_| invalid())?))?
            }
            libc::SEEK_CUR => cursor.seek(SeekFrom::Current(offset))?,
            libc::SEEK_END => cursor.seek(SeekFrom::End(offset))?,
            _ => return Err(invalid()),
        };
        position.try_into().map_err(|_| invalid())
    })
}
