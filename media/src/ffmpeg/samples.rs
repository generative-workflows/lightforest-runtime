//! Convert at the codec boundary. Public samples are always interleaved f32.
use std::slice;

use ffmpeg_sys_next::{self as sys, AVSampleFormat, AVSampleFormat::AV_SAMPLE_FMT_FLT};

use super::Frame;
use super::error::check;
use crate::{Result, error};

fn convert(source: Frame, format: AVSampleFormat) -> Result<Frame> {
    let raw = source.raw();
    if raw.format == format as i32 {
        return Ok(source);
    }
    let mut output = Frame::new()?;
    let target = output.raw_mut();
    target.format = format as i32;
    target.sample_rate = raw.sample_rate;
    target.nb_samples = raw.nb_samples;
    // SAFETY: The source owns its channel layout and the target is fresh.
    check("copy audio layout", unsafe {
        sys::av_channel_layout_copy(&mut target.ch_layout, &raw.ch_layout)
    })?;
    output.allocate()?;
    // SAFETY: Both frames are allocated with the same rate, length and
    // layout. Only the sample representation changes, with no rate delay.
    let status = unsafe {
        let mut context = sys::swr_alloc();
        if context.is_null() {
            return Err(error::OUT_OF_MEMORY);
        }
        let status = sys::swr_convert_frame(context, output.raw_mut(), raw);
        sys::swr_free(&mut context);
        status
    };
    check("convert samples", status)?;
    if output.raw().nb_samples != raw.nb_samples {
        return Err(error::invalid_data("incomplete sample conversion"));
    }
    Ok(output)
}

pub fn interleaved(frame: Frame, rate: u32, channels: u16) -> Result<Vec<f32>> {
    if frame.raw().sample_rate as u32 != rate
        || frame.raw().ch_layout.nb_channels != i32::from(channels)
    {
        return Err(error::unsupported(
            "audio layout or rate changed while reading",
        ));
    }
    let frame = convert(frame, AV_SAMPLE_FMT_FLT)?;
    let raw = frame.raw();
    let data = raw.data[0].cast::<f32>();
    let count = usize::try_from(raw.nb_samples)
        .ok()
        .and_then(|n| n.checked_mul(usize::from(channels)))
        .ok_or(error::OUT_OF_RANGE)?;
    if data.is_null()
        || !data.is_aligned()
        || count == 0
        || count > raw.linesize[0].unsigned_abs() as usize / size_of::<f32>()
    {
        return Err(error::invalid_data("invalid audio block"));
    }
    // SAFETY: The packed float allocation is aligned and covers all active
    // samples. Copy before the frame frees the backing storage.
    Ok(unsafe { slice::from_raw_parts(data, count) }.to_vec())
}

pub fn from_interleaved(samples: &[f32], codec: &sys::AVCodecContext) -> Result<Frame> {
    let mut frame = Frame::new()?;
    let raw = frame.raw_mut();
    let channels = codec.ch_layout.nb_channels as usize;
    if channels == 0 || samples.is_empty() || !samples.len().is_multiple_of(channels) {
        return Err(error::invalid_input("invalid audio block"));
    }
    raw.nb_samples = (samples.len() / channels)
        .try_into()
        .map_err(|_| error::OUT_OF_RANGE)?;
    raw.sample_rate = codec.sample_rate;
    raw.format = AV_SAMPLE_FMT_FLT as i32;
    // SAFETY: The opened encoder has a valid layout, the fresh frame owns its copy.
    check("copy encoder channel layout", unsafe {
        sys::av_channel_layout_copy(&mut raw.ch_layout, &codec.ch_layout)
    })?;
    frame.allocate()?;
    // SAFETY: The fresh packed allocation has the same channel and sample count.
    unsafe {
        std::ptr::copy_nonoverlapping(
            samples.as_ptr(),
            frame.raw_mut().data[0].cast(),
            samples.len(),
        )
    };
    convert(frame, codec.sample_fmt)
}
