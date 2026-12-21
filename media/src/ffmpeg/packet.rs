use std::ptr::NonNull;

use ffmpeg_sys_next as sys;

use crate::{Error, error};

pub struct Packet(NonNull<sys::AVPacket>);

impl Packet {
    pub fn new() -> Result<Self, Error> {
        // SAFETY: Allocates an empty, independently owned packet.
        NonNull::new(unsafe { sys::av_packet_alloc() })
            .map(Self)
            .ok_or(error::OUT_OF_MEMORY)
    }

    pub fn raw_mut(&mut self) -> &mut sys::AVPacket {
        // SAFETY: The packet is live and exclusively borrowed.
        unsafe { self.0.as_mut() }
    }

    pub fn clear(&mut self) {
        // SAFETY: The packet owns its references, including after EOF.
        unsafe { sys::av_packet_unref(self.0.as_ptr()) }
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        // SAFETY: Exactly one owner releases the packet.
        unsafe { sys::av_packet_free(&mut self.0.as_ptr()) }
    }
}
