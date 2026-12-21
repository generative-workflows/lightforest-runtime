use std::fs::File;
use std::ptr::{self, NonNull};

use ffmpeg_sys_next as sys;

use super::Frame;
use super::error::check;
use super::input::{Input, Track};
use super::packet::Packet;
use crate::{Error, RationalTime, error};

pub struct Codec(NonNull<sys::AVCodecContext>);

impl Codec {
    pub fn encoder(id: sys::AVCodecID) -> Result<Self, Error> {
        // SAFETY: Codec lookup returns a static descriptor or null.
        Self::new(unsafe { sys::avcodec_find_encoder(id) })
    }

    fn decoder(id: sys::AVCodecID) -> Result<Self, Error> {
        // SAFETY: Codec lookup returns a static descriptor or null.
        Self::new(unsafe { sys::avcodec_find_decoder(id) })
    }

    fn new(descriptor: *const sys::AVCodec) -> Result<Self, Error> {
        if descriptor.is_null() {
            return Err(error::unsupported("codec"));
        }
        // SAFETY: The descriptor remains valid for the lifetime of the codec.
        NonNull::new(unsafe { sys::avcodec_alloc_context3(descriptor) })
            .map(Self)
            .ok_or(error::OUT_OF_MEMORY)
    }

    pub fn raw_mut(&mut self) -> &mut sys::AVCodecContext {
        // SAFETY: The context is owned and exclusively borrowed.
        unsafe { self.0.as_mut() }
    }

    pub fn open(&mut self) -> Result<(), Error> {
        // SAFETY: The descriptor was set during allocation, parameters are configured.
        check("open codec", unsafe {
            sys::avcodec_open2(self.raw_mut(), ptr::null(), ptr::null_mut())
        })?;
        Ok(())
    }
}

impl Drop for Codec {
    fn drop(&mut self) {
        // SAFETY: The sole owner releases the codec and any queued references.
        unsafe { sys::avcodec_free_context(&mut self.0.as_ptr()) }
    }
}

pub struct Decoder<'a> {
    codec: Codec,
    input: Input<'a>,
    packet: Packet,
    draining: bool,
}

pub struct Decoded {
    pub frame: Frame,
    pub timestamp: Option<RationalTime>,
    pub duration: Option<RationalTime>,
}

impl<'a> Decoder<'a> {
    pub fn open(file: &'a File, track: Track) -> Result<Self, Error> {
        let input = Input::open(file, track)?;
        let mut codec = Codec::decoder(input.parameters().codec_id)?;
        // SAFETY: Copies parameters into the fresh context without sharing ownership.
        check("configure decoder", unsafe {
            sys::avcodec_parameters_to_context(codec.raw_mut(), input.parameters())
        })?;
        codec.raw_mut().pkt_timebase = input.stream().time_base;
        codec.open()?;
        Ok(Self {
            codec,
            input,
            packet: Packet::new()?,
            draining: false,
        })
    }

    pub fn seek(&mut self, time: RationalTime) -> Result<(), Error> {
        self.input.seek(time)?;
        // SAFETY: Drop all frames from before the seek, including delayed frames.
        unsafe { sys::avcodec_flush_buffers(self.codec.raw_mut()) };
        self.packet.clear();
        self.draining = false;
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<Decoded>, Error> {
        let mut frame = Frame::new()?;
        loop {
            // SAFETY: The decoder is open and the destination header is unique.
            let status =
                unsafe { sys::avcodec_receive_frame(self.codec.raw_mut(), frame.raw_mut()) };
            match status {
                sys::AVERROR_EOF => return Ok(None),
                code if code == sys::AVERROR(libc::EAGAIN) && !self.draining => {
                    self.draining = !self.input.read(&mut self.packet)?;
                    let packet = if self.draining {
                        ptr::null()
                    } else {
                        self.packet.raw_mut() as *const _
                    };
                    // SAFETY: Receive requested input. Send retains any packet data
                    // it needs, or accepts a single null packet to begin draining.
                    let sent = unsafe { sys::avcodec_send_packet(self.codec.raw_mut(), packet) };
                    self.packet.clear();
                    check("submit encoded packet", sent)?;
                }
                code => {
                    check("decode frame", code)?;
                    let timestamp = frame
                        .timestamp()
                        .map(|ticks| {
                            self.input.time(
                                ticks
                                    .checked_sub(self.input.start())
                                    .ok_or(error::OUT_OF_RANGE)?,
                            )
                        })
                        .transpose()?;
                    let duration = frame.raw().duration;
                    let duration = (duration > 0)
                        .then(|| self.input.time(duration))
                        .transpose()?;
                    return Ok(Some(Decoded {
                        frame,
                        timestamp,
                        duration,
                    }));
                }
            }
        }
    }
}
