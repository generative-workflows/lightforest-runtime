use std::ffi::CStr;
use std::io::{Seek, Write};
use std::ptr::{self, NonNull};

use ffmpeg_sys_next as sys;

use super::codec::Codec;
use super::error::check;
use super::io::Io;
use super::packet::Packet;
use crate::{Error, error};

struct Context(NonNull<sys::AVFormatContext>);

pub struct Output<W> {
    context: Context,
    io: Io<W>,
}

impl<W: Write + Seek> Output<W> {
    pub fn new(target: W, name: &CStr) -> Result<Self, Error> {
        let mut io = Io::writer(target)?;
        let mut context = ptr::null_mut();
        // SAFETY: The output format name is static. No filename is needed for custom I/O.
        check("allocate output", unsafe {
            sys::avformat_alloc_output_context2(
                &mut context,
                ptr::null(),
                name.as_ptr(),
                ptr::null(),
            )
        })?;
        let mut context = NonNull::new(context).ok_or(error::OUT_OF_MEMORY)?;
        // SAFETY: Attach AVIO to the fresh context before any calls to the muxer.
        io.attach(unsafe { context.as_mut() });
        Ok(Self {
            context: Context(context),
            io,
        })
    }

    pub fn start(&mut self, codec: &mut Codec) -> Result<sys::AVRational, Error> {
        let ptr = self.context.0.as_ptr();
        // SAFETY: A newly allocated output has a descriptor. Its stream is owned
        // by the output until avformat_free_context.
        let stream = unsafe {
            if (*(*ptr).oformat).flags & sys::AVFMT_GLOBALHEADER != 0 {
                codec.raw_mut().flags |= sys::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            }
            sys::avformat_new_stream(ptr, ptr::null())
        };
        if stream.is_null() {
            return Err(error::OUT_OF_MEMORY);
        }
        codec.open()?;
        // SAFETY: The codec and stream belong to this writer. The muxer chooses
        // its final time base when it writes the header.
        unsafe {
            check(
                "copy encoder parameters",
                sys::avcodec_parameters_from_context((*stream).codecpar, codec.raw_mut()),
            )?;
            (*stream).time_base = codec.raw_mut().time_base;
            self.io.check(
                "write header",
                sys::avformat_write_header(ptr, ptr::null_mut()),
            )?;
            Ok((*stream).time_base)
        }
    }

    pub fn write(
        &mut self,
        packet: &mut Packet,
        from: sys::AVRational,
        to: sys::AVRational,
    ) -> Result<(), Error> {
        let packet = packet.raw_mut();
        packet.stream_index = 0;
        // SAFETY: This single-stream muxer takes the packet reference on return.
        let status = unsafe {
            sys::av_packet_rescale_ts(packet, from, to);
            sys::av_interleaved_write_frame(self.context.0.as_ptr(), packet)
        };
        self.io.check("write packet", status)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<W, Error> {
        // SAFETY: Called once after the encoder has drained.
        self.io.check("write trailer", unsafe {
            sys::av_write_trailer(self.context.0.as_ptr())
        })?;
        self.io.flush()?;
        drop(self.context);
        Ok(self.io.into_inner())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: Free the only format owner before its custom I/O.
        unsafe { sys::avformat_free_context(self.0.as_ptr()) }
    }
}
