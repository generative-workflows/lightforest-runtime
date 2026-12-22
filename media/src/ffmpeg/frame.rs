use std::ptr::NonNull;

use ffmpeg_sys_next as sys;

use super::error::check;
use crate::{Error, error};

/// One owned header. Its buffers may also belong to other, read-only frames.
pub struct Frame(NonNull<sys::AVFrame>);

impl Frame {
    pub fn new() -> Result<Self, Error> {
        // SAFETY: Allocates an empty independent header.
        NonNull::new(unsafe { sys::av_frame_alloc() })
            .map(Self)
            .ok_or(error::OUT_OF_MEMORY)
    }

    pub fn raw(&self) -> &sys::AVFrame {
        // SAFETY: The owned header outlives this borrow.
        unsafe { self.0.as_ref() }
    }

    pub fn raw_mut(&mut self) -> &mut sys::AVFrame {
        // SAFETY: The header is unique even when its data buffers are shared.
        unsafe { self.0.as_mut() }
    }

    pub fn allocate(&mut self) -> Result<(), Error> {
        // SAFETY: Only called on a fresh header with its media parameters set.
        check("allocate frame storage", unsafe {
            sys::av_frame_get_buffer(self.raw_mut(), 0)
        })?;
        Ok(())
    }

    pub fn is_keyframe(&self) -> bool {
        self.raw().flags & sys::AV_FRAME_FLAG_KEY != 0
    }

    pub fn timestamp(&self) -> Option<i64> {
        let f = self.raw();
        [f.best_effort_timestamp, f.pts]
            .into_iter()
            .find(|&v| v != sys::AV_NOPTS_VALUE)
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        // SAFETY: This owner is responsible for exactly one header.
        unsafe { sys::av_frame_free(&mut self.0.as_ptr()) }
    }
}
