use std::ptr;
use std::slice;

use ffmpeg_sys_next::{self as sys, AVSampleFormat};

use super::Frame;
use super::error::check;
use crate::{Error, error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleFormat(AVSampleFormat);

impl SampleFormat {
    pub const U8: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_U8);
    pub const I16: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_S16);
    pub const I32: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_S32);
    pub const I64: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_S64);
    pub const F32: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_FLT);
    pub const F64: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_DBL);
    pub const U8_PLANAR: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_U8P);
    pub const I16_PLANAR: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_S16P);
    pub const I32_PLANAR: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_S32P);
    pub const I64_PLANAR: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_S64P);
    pub const F32_PLANAR: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_FLTP);
    pub const F64_PLANAR: Self = Self(AVSampleFormat::AV_SAMPLE_FMT_DBLP);

    fn from_code(code: i32) -> Result<Self, Error> {
        [
            Self::U8,
            Self::I16,
            Self::I32,
            Self::I64,
            Self::F32,
            Self::F64,
            Self::U8_PLANAR,
            Self::I16_PLANAR,
            Self::I32_PLANAR,
            Self::I64_PLANAR,
            Self::F32_PLANAR,
            Self::F64_PLANAR,
        ]
        .into_iter()
        .find(|f| f.0 as i32 == code)
        .ok_or(error::unsupported("sample format"))
    }

    pub fn is_planar(self) -> bool {
        // SAFETY: The wrapper contains a known sample format.
        unsafe { sys::av_sample_fmt_is_planar(self.0) != 0 }
    }

    pub fn bytes_per_sample(self) -> usize {
        // SAFETY: The wrapper contains a known sample format.
        unsafe { sys::av_get_bytes_per_sample(self.0) as usize }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
    /// Speaker positions in FFmpeg channel order, when declared by the input.
    pub channel_mask: Option<u64>,
    pub sample_format: SampleFormat,
}

impl AudioFormat {
    pub fn plane_count(self) -> usize {
        if self.sample_format.is_planar() {
            usize::from(self.channels)
        } else {
            1
        }
    }
}

pub fn audio_format(
    rate: i32,
    layout: &sys::AVChannelLayout,
    code: i32,
) -> Result<AudioFormat, Error> {
    if rate <= 0 || layout.nb_channels <= 0 {
        return Err(error::invalid_data("invalid audio parameters"));
    }
    let channel_mask = match layout.order {
        // SAFETY: The native channel order selects the mask member of the union.
        sys::AVChannelOrder::AV_CHANNEL_ORDER_NATIVE => Some(unsafe { layout.u.mask }),
        sys::AVChannelOrder::AV_CHANNEL_ORDER_UNSPEC => None,
        _ => return Err(error::unsupported("custom speaker order")),
    };
    Ok(AudioFormat {
        sample_rate: rate as u32,
        channels: layout
            .nb_channels
            .try_into()
            .map_err(|_| error::unsupported("channel count"))?,
        channel_mask,
        sample_format: SampleFormat::from_code(code)?,
    })
}

/// An owned, reference-counted CPU audio frame.
pub struct Samples {
    frame: Frame,
    format: AudioFormat,
}

impl Samples {
    pub fn from_frame(frame: Frame) -> Result<Self, Error> {
        let raw = frame.raw();
        let format = audio_format(raw.sample_rate, &raw.ch_layout, raw.format)?;
        if raw.nb_samples <= 0 || raw.extended_data.is_null() {
            return Err(error::invalid_data("empty audio frame"));
        }
        Ok(Self { frame, format })
    }

    pub fn from_interleaved(data: &[f32], rate: u32, channels: u16) -> Result<Self, Error> {
        let count = usize::from(channels);
        if count == 0 || data.is_empty() || !data.len().is_multiple_of(count) || rate == 0 {
            return Err(error::invalid_input("invalid interleaved audio"));
        }
        let mut frame = Frame::new()?;
        let raw = frame.raw_mut();
        raw.format = SampleFormat::F32.0 as i32;
        raw.sample_rate = rate
            .try_into()
            .map_err(|_| error::invalid_input("invalid sample rate"))?;
        raw.nb_samples = (data.len() / count)
            .try_into()
            .map_err(|_| error::invalid_input("audio block too long"))?;
        // SAFETY: The fresh frame owns its layout, initialized for a positive channel count.
        unsafe { sys::av_channel_layout_default(&mut raw.ch_layout, channels.into()) };
        frame.allocate()?;
        // SAFETY: This fresh packed float plane holds exactly data.len() active samples.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), frame.raw().data[0].cast(), data.len()) };
        Self::from_frame(frame)
    }

    pub fn format(&self) -> AudioFormat {
        self.format
    }
    pub fn len(&self) -> usize {
        self.frame.raw().nb_samples as usize
    }
    /// Shorten the owned header without changing any shared sample data.
    pub fn truncate(&mut self, count: usize) -> Result<(), Error> {
        if count == 0 || count > self.len() {
            return Err(error::OUT_OF_RANGE);
        }
        self.frame.raw_mut().nb_samples = count as i32;
        Ok(())
    }

    pub fn into_frame(self) -> Frame {
        self.frame
    }

    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            frame: self.frame.try_clone()?,
            format: self.format,
        })
    }

    pub fn plane(&self, index: usize) -> Option<&[u8]> {
        let f = self.format;
        let planes = f.plane_count();
        if index >= planes {
            return None;
        }
        let per_plane = usize::from(f.channels) / planes;
        let size = self.len() * per_plane * f.sample_format.bytes_per_sample();
        // SAFETY: A decoded or allocated audio frame owns one pointer per active
        // plane in extended_data. Only the active samples are exposed.
        unsafe {
            let data = *self.frame.raw().extended_data.add(index);
            Some(slice::from_raw_parts(data, size))
        }
    }

    pub fn as_interleaved(&self) -> Option<&[f32]> {
        if self.format.sample_format != SampleFormat::F32 {
            return None;
        }
        let bytes = self.plane(0)?;
        if !bytes.as_ptr().cast::<f32>().is_aligned() {
            return None;
        }
        // SAFETY: Every bit pattern is valid for f32. The validated packed
        // plane is aligned and holds a whole number of native-endian floats.
        unsafe {
            Some(slice::from_raw_parts(
                bytes.as_ptr().cast(),
                bytes.len() / size_of::<f32>(),
            ))
        }
    }

    fn allocate(&self, count: usize, format: SampleFormat) -> Result<Frame, Error> {
        if count == 0 {
            return Err(error::invalid_input("empty audio range"));
        }
        let mut frame = Frame::new()?;
        let raw = frame.raw_mut();
        raw.nb_samples = count
            .try_into()
            .map_err(|_| error::invalid_input("audio block too long"))?;
        raw.sample_rate = self.frame.raw().sample_rate;
        raw.format = format.0 as i32;
        // SAFETY: The destination is a new header and takes an independent layout.
        check("copy channel layout", unsafe {
            sys::av_channel_layout_copy(&mut raw.ch_layout, &self.frame.raw().ch_layout)
        })?;
        frame.allocate()?;
        Ok(frame)
    }

    pub fn convert(&self, format: SampleFormat) -> Result<Self, Error> {
        if format == self.format.sample_format {
            return self.try_clone();
        }
        let mut output = self.allocate(self.len(), format)?;
        // SAFETY: Both frames have the same rate and channel layout. Only the
        // sample representation changes. The context is freed on either result.
        let status = unsafe {
            let mut context = sys::swr_alloc();
            if context.is_null() {
                return Err(error::OUT_OF_MEMORY);
            }
            let status = sys::swr_convert_frame(context, output.raw_mut(), self.frame.raw());
            sys::swr_free(&mut context);
            status
        };
        check("convert audio samples", status)?;
        if output.raw().nb_samples != self.frame.raw().nb_samples {
            return Err(error::invalid_data("incomplete sample conversion"));
        }
        Self::from_frame(output)
    }

    pub fn silence(&self, len: usize) -> Result<Self, Error> {
        let mut frame = self.allocate(len, self.format.sample_format)?;
        let raw = frame.raw_mut();
        // SAFETY: The frame is fresh, with the exact layout and capacity requested.
        check("fill audio buffer", unsafe {
            sys::av_samples_set_silence(
                raw.extended_data,
                0,
                raw.nb_samples,
                raw.ch_layout.nb_channels,
                self.format.sample_format.0,
            )
        })?;
        Self::from_frame(frame)
    }

    pub fn copy_from(
        &mut self,
        at: usize,
        src: &Self,
        start: usize,
        count: usize,
    ) -> Result<(), Error> {
        if self.format != src.format {
            return Err(error::invalid_input("audio format changed"));
        }
        if at > self.len()
            || start > src.len()
            || count > self.len() - at
            || count > src.len() - start
        {
            return Err(error::OUT_OF_RANGE);
        }
        self.frame.make_writable()?;
        // SAFETY: Both extents are bounded by nb_samples, the layouts match,
        // and make_writable detached any shared storage.
        check("copy audio samples", unsafe {
            sys::av_samples_copy(
                self.frame.raw_mut().extended_data,
                src.frame.raw().extended_data,
                at as i32,
                start as i32,
                count as i32,
                self.format.channels.into(),
                self.format.sample_format.0,
            )
        })?;
        Ok(())
    }
}
