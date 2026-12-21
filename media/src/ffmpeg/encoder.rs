use std::io::{Seek, Write};
use std::ptr;

use ffmpeg_sys_next as sys;
use sys::AVCodecID::*;

use super::codec::Codec;
use super::error::check;
use super::output::Output;
use super::packet::Packet;
use super::{Frame, pixel};
use crate::{Error, RationalTime, VideoCodec, error};

pub struct Encoder<'a> {
    output: Output<'a>,
    codec: Codec,
    packet: Packet,
    clock: Option<sys::AVRational>,
    last_pts: Option<i64>,
}

impl<'a> Encoder<'a> {
    pub fn video(target: impl Write + Seek + 'a, codec: VideoCodec) -> Result<Self, Error> {
        let (container, id) = match codec {
            VideoCodec::Ffv1 => (c"matroska", AV_CODEC_ID_FFV1),
            VideoCodec::H264 => (c"mp4", AV_CODEC_ID_H264),
        };
        Self::new(Output::new(target, container)?, id)
    }

    pub fn audio(target: impl Write + Seek + 'a) -> Result<Self, Error> {
        Self::new(Output::new(target, c"wav")?, AV_CODEC_ID_PCM_F32LE)
    }

    fn new(output: Output<'a>, id: sys::AVCodecID) -> Result<Self, Error> {
        Ok(Self {
            output,
            codec: Codec::encoder(id)?,
            packet: Packet::new()?,
            clock: None,
            last_pts: None,
        })
    }

    fn start(&mut self, frame: &Frame) -> Result<sys::AVRational, Error> {
        let codec = self.codec.raw_mut();
        let raw = frame.raw();
        if codec.codec_type == sys::AVMediaType::AVMEDIA_TYPE_VIDEO {
            codec.width = raw.width;
            codec.height = raw.height;
            codec.pix_fmt = pixel::native(frame.image_format()?.pixels);
            codec.color_primaries = raw.color_primaries;
            codec.color_trc = raw.color_trc;
            codec.colorspace = raw.colorspace;
            codec.color_range = raw.color_range;
            codec.time_base = sys::AVRational {
                num: 1,
                den: 90_000,
            };
            codec.flags |= sys::AV_CODEC_FLAG_FRAME_DURATION as i32;
        } else {
            codec.sample_rate = raw.sample_rate;
            codec.sample_fmt = sys::AVSampleFormat::AV_SAMPLE_FMT_FLT;
            codec.time_base = sys::AVRational {
                num: 1,
                den: raw.sample_rate,
            };
            // SAFETY: The fresh codec receives its own copy of the frame layout.
            check("copy channel layout", unsafe {
                sys::av_channel_layout_copy(&mut codec.ch_layout, &raw.ch_layout)
            })?;
        }
        self.output.start(&mut self.codec)
    }

    pub fn write(
        &mut self,
        mut frame: Frame,
        time: RationalTime,
        duration: Option<RationalTime>,
    ) -> Result<(), Error> {
        let clock = match self.clock {
            Some(clock) => clock,
            None => {
                let clock = self.start(&frame)?;
                self.clock = Some(clock);
                clock
            }
        };
        let base = self.codec.raw_mut().time_base;
        let pts = rescale(time, base)?;
        if pts < 0 || self.last_pts.is_some_and(|prev| pts <= prev) {
            return Err(error::invalid_input(
                "timestamps must increase at encoder precision",
            ));
        }
        let raw = frame.raw_mut();
        raw.pts = pts;
        raw.time_base = base;
        raw.duration = duration.map(|d| rescale(d, base)).transpose()?.unwrap_or(0);
        // SAFETY: The encoder was initialized for this frame's format. It takes
        // references as needed. Every previous send was drained to EAGAIN.
        check("submit frame", unsafe {
            sys::avcodec_send_frame(self.codec.raw_mut(), frame.raw())
        })?;
        self.last_pts = Some(pts);
        self.drain(clock, false)
    }

    fn drain(&mut self, clock: sys::AVRational, finishing: bool) -> Result<(), Error> {
        loop {
            // SAFETY: The codec is open and the packet is empty between writes.
            let status =
                unsafe { sys::avcodec_receive_packet(self.codec.raw_mut(), self.packet.raw_mut()) };
            if status == sys::AVERROR_EOF || (!finishing && status == sys::AVERROR(libc::EAGAIN)) {
                return Ok(());
            }
            check("encode packet", status)?;
            self.output
                .write(&mut self.packet, self.codec.raw_mut().time_base, clock)?;
        }
    }

    pub fn finish(mut self) -> Result<(), Error> {
        let clock = self.clock.ok_or(error::invalid_input("empty recording"))?;
        // SAFETY: A single null frame signals EOF. This consumes the encoder.
        check("flush encoder", unsafe {
            sys::avcodec_send_frame(self.codec.raw_mut(), ptr::null())
        })?;
        self.drain(clock, true)?;
        self.output.finish()
    }
}

fn rescale(time: RationalTime, base: sys::AVRational) -> Result<i64, Error> {
    if time < RationalTime::ZERO {
        return Err(error::invalid_input("negative recording time"));
    }
    let n = i128::from(time.ticks()) * i128::from(base.den);
    let d = i128::from(time.ticks_per_second()) * i128::from(base.num);
    i64::try_from((n + d / 2) / d).map_err(|_| error::OUT_OF_RANGE)
}
