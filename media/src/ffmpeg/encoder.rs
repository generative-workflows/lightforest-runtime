use std::ffi::CStr;
use std::io::{Seek, Write};
use std::ptr;

use ffmpeg_sys_next::{
    self as sys, AVCodecID,
    AVCodecID::{
        AV_CODEC_ID_AAC, AV_CODEC_ID_AV1, AV_CODEC_ID_FFV1, AV_CODEC_ID_FLAC, AV_CODEC_ID_H264,
        AV_CODEC_ID_HEVC, AV_CODEC_ID_MP3, AV_CODEC_ID_OPUS, AV_CODEC_ID_PCM_F32LE,
        AV_CODEC_ID_PRORES, AV_CODEC_ID_VP9,
    },
    AVPixelFormat,
    AVPixelFormat::{
        AV_PIX_FMT_BGR0, AV_PIX_FMT_BGRA, AV_PIX_FMT_GBRPF32LE, AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_GRAY16LE, AV_PIX_FMT_RGB48LE, AV_PIX_FMT_RGBA64LE, AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P10LE,
    },
    AVSampleFormat::{AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S32},
};

use super::codec::Codec;
use super::error::check;
use super::output::Output;
use super::packet::Packet;
use super::{Frame, pixel, samples};
use crate::{AudioFormat, Image, Result, VideoFormat, error};

pub struct Encoder<W> {
    output: Output<W>,
    codec: Codec,
    packet: Packet,
    clock: Option<sys::AVRational>,
    samples_written: i64,
}

const VIDEO_CLOCK: i32 = 90_000;

impl<W: Write + Seek> Encoder<W> {
    fn new(target: W, container: &CStr, id: AVCodecID) -> Result<Self> {
        Ok(Self {
            output: Output::new(target, container)?,
            codec: Codec::encoder(id)?,
            packet: Packet::new()?,
            clock: None,
            samples_written: 0,
        })
    }

    pub fn audio(target: W, format: AudioFormat) -> Result<Self> {
        let (container, id, sample_format) = match format {
            AudioFormat::Wav => (c"wav", AV_CODEC_ID_PCM_F32LE, AV_SAMPLE_FMT_FLT),
            AudioFormat::Flac => (c"flac", AV_CODEC_ID_FLAC, AV_SAMPLE_FMT_S32),
            AudioFormat::Mp3 => (c"mp3", AV_CODEC_ID_MP3, AV_SAMPLE_FMT_FLTP),
            AudioFormat::Aac => (c"ipod", AV_CODEC_ID_AAC, AV_SAMPLE_FMT_FLTP),
            AudioFormat::Opus => (c"ogg", AV_CODEC_ID_OPUS, AV_SAMPLE_FMT_FLT),
        };
        let mut encoder = Self::new(target, container, id)?;
        encoder.codec.raw_mut().sample_fmt = sample_format;
        Ok(encoder)
    }

    /// Return the number of interleaved samples in one encoder block.
    pub fn start_audio(&mut self, rate: u32, channels: u16) -> Result<usize> {
        let codec = self.codec.raw_mut();
        codec.sample_rate = rate
            .try_into()
            .map_err(|_| error::invalid_input("invalid sample rate"))?;
        codec.time_base = sys::AVRational {
            num: 1,
            den: codec.sample_rate,
        };
        // SAFETY: The fresh codec owns the new layout. Audio validates the count.
        unsafe { sys::av_channel_layout_default(&mut codec.ch_layout, i32::from(channels)) };
        self.clock = Some(self.output.start(&mut self.codec)?);
        let frames = self.codec.raw_mut().frame_size;
        // A variable-size encoder such as PCM places no limit on block size.
        let frames = if frames > 0 { frames as usize } else { 4096 };
        frames
            .checked_mul(usize::from(channels))
            .ok_or(error::OUT_OF_RANGE)
    }

    pub fn write_samples(&mut self, data: &[f32]) -> Result<()> {
        let frame = samples::from_interleaved(data, self.codec.raw_mut())?;
        let count = i64::from(frame.raw().nb_samples);
        let end = self
            .samples_written
            .checked_add(count)
            .ok_or(error::OUT_OF_RANGE)?;
        self.write(frame, self.samples_written, count)?;
        self.samples_written = end;
        Ok(())
    }

    pub fn video(target: W, format: VideoFormat, fps: f64) -> Result<Self> {
        let (container, id) = match format {
            VideoFormat::Ffv1 => (c"matroska", AV_CODEC_ID_FFV1),
            VideoFormat::H264 => (c"mp4", AV_CODEC_ID_H264),
            VideoFormat::H265 => (c"mp4", AV_CODEC_ID_HEVC),
            VideoFormat::Vp9 => (c"webm", AV_CODEC_ID_VP9),
            VideoFormat::Av1 => (c"webm", AV_CODEC_ID_AV1),
            VideoFormat::ProRes => (c"mov", AV_CODEC_ID_PRORES),
        };
        let mut encoder = Self::new(target, container, id)?;
        let codec = encoder.codec.raw_mut();
        codec.time_base = sys::AVRational {
            num: 1,
            den: VIDEO_CLOCK,
        };
        // SAFETY: The caller validated the finite, positive frame rate.
        codec.framerate = unsafe { sys::av_d2q(fps, 1_000_000) };
        codec.flags |= sys::AV_CODEC_FLAG_FRAME_DURATION as i32;
        Ok(encoder)
    }

    pub fn write_image(&mut self, image: &Image, start: f64, end: f64) -> Result<()> {
        // Round endpoints rather than adding rounded durations on every write.
        let pts = (start * f64::from(VIDEO_CLOCK)).round() as i64;
        let stop = (end * f64::from(VIDEO_CLOCK)).round() as i64;
        if stop <= pts || stop == i64::MAX {
            return Err(error::invalid_input("duration outside encoder precision"));
        }
        let codec = self.codec.raw_mut();
        let format = video_pixels(codec.codec_id, image)?;
        let frame = pixel::convert(
            pixel::pack(image)?,
            format,
            codec.codec_id != AV_CODEC_ID_FFV1,
        )?;
        let raw = frame.raw();
        if self.clock.is_none() {
            codec.width = raw.width;
            codec.height = raw.height;
            codec.pix_fmt = format;
            codec.color_primaries = raw.color_primaries;
            codec.color_trc = raw.color_trc;
            codec.colorspace = raw.colorspace;
            codec.color_range = raw.color_range;
            self.clock = Some(self.output.start(&mut self.codec)?);
        } else if codec.width != raw.width
            || codec.height != raw.height
            || codec.pix_fmt != format
            || codec.color_primaries != raw.color_primaries
            || codec.color_trc != raw.color_trc
        {
            return Err(error::invalid_input("video format changed while writing"));
        }
        self.write(frame, pts, stop - pts)
    }

    fn write(&mut self, mut frame: Frame, pts: i64, duration: i64) -> Result<()> {
        let raw = frame.raw_mut();
        raw.pts = pts;
        raw.time_base = self.codec.raw_mut().time_base;
        raw.duration = duration;
        // SAFETY: The opened codec accepts the supplied frame. It retains
        // any references it needs after this call.
        check("submit frame", unsafe {
            sys::avcodec_send_frame(self.codec.raw_mut(), frame.raw())
        })?;
        self.drain(false)
    }

    fn drain(&mut self, finishing: bool) -> Result<()> {
        let clock = self.clock.ok_or(error::invalid_input("empty recording"))?;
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

    pub fn finish(mut self) -> Result<W> {
        if self.clock.is_none() {
            return Err(error::invalid_input("empty recording"));
        }
        // SAFETY: Flush the open encoder exactly once before writing the trailer.
        check("flush encoder", unsafe {
            sys::avcodec_send_frame(self.codec.raw_mut(), ptr::null())
        })?;
        self.drain(true)?;
        self.output.finish()
    }
}

fn video_pixels(codec: AVCodecID, image: &Image) -> Result<AVPixelFormat> {
    if codec == AV_CODEC_ID_FFV1 {
        return Ok(match image {
            Image::Gray8(_) => AV_PIX_FMT_GRAY8,
            Image::Gray16(_) => AV_PIX_FMT_GRAY16LE,
            Image::Rgb8(_) => AV_PIX_FMT_BGR0,
            Image::Rgba8(_) => AV_PIX_FMT_BGRA,
            Image::Rgb16(_) => AV_PIX_FMT_RGB48LE,
            Image::Rgba16(_) => AV_PIX_FMT_RGBA64LE,
            Image::RgbF32(_) => AV_PIX_FMT_GBRPF32LE,
            Image::RgbaF32(_) => return Err(error::unsupported("FFV1 with float alpha")),
        });
    }
    if codec == AV_CODEC_ID_PRORES {
        return Ok(AV_PIX_FMT_YUV422P10LE);
    }
    match image {
        Image::Gray8(_) | Image::Rgb8(_) | Image::Rgba8(_) => Ok(AV_PIX_FMT_YUV420P),
        _ => Ok(AV_PIX_FMT_YUV420P10LE),
    }
}
