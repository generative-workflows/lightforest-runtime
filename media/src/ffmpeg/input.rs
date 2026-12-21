use std::fs::File;
use std::num::NonZeroU32;
use std::ptr::{self, NonNull};

use ffmpeg_sys_next as sys;

use super::error::check;
use super::io::Io;
use super::packet::Packet;
use super::pixel::{self, ImageFormat};
use super::samples::{self, AudioFormat};
use crate::{Error, RationalTime, error};

#[derive(Clone, Copy)]
pub enum Track {
    Video,
    Audio,
}

pub struct Input<'a> {
    context: NonNull<sys::AVFormatContext>,
    io: Io<'a>,
    index: i32,
}

impl<'a> Input<'a> {
    pub fn open(file: &'a File, track: Track) -> Result<Self, Error> {
        let mut io = Io::reader(file)?;
        // SAFETY: The new context has no owner yet. Install all I/O restrictions
        // before probing. avformat_open_input frees the context on failure.
        let context = unsafe {
            let mut context = sys::avformat_alloc_context();
            if context.is_null() {
                return Err(error::OUT_OF_MEMORY);
            }
            io.attach(&mut *context);
            (*context).protocol_whitelist = sys::av_strdup(c"".as_ptr());
            if (*context).protocol_whitelist.is_null() {
                sys::avformat_free_context(context);
                return Err(error::OUT_OF_MEMORY);
            }
            let status =
                sys::avformat_open_input(&mut context, c"".as_ptr(), ptr::null(), ptr::null_mut());
            if let Err(err) = io.check("open input", status) {
                sys::avformat_close_input(&mut context);
                return Err(err);
            }
            NonNull::new(context).ok_or(error::OUT_OF_MEMORY)?
        };
        let mut input = Self {
            context,
            io,
            index: 0,
        };
        // SAFETY: The format and its custom AVIO context are both live.
        input.io.check("read stream information", unsafe {
            sys::avformat_find_stream_info(context.as_ptr(), ptr::null_mut())
        })?;
        input.select(input.find_stream(track))?;
        Ok(input)
    }

    fn find_stream(&self, track: Track) -> i32 {
        let kind = match track {
            Track::Video => sys::AVMediaType::AVMEDIA_TYPE_VIDEO,
            Track::Audio => sys::AVMediaType::AVMEDIA_TYPE_AUDIO,
        };
        // SAFETY: Stream information was populated on this open input.
        unsafe { sys::av_find_best_stream(self.context.as_ptr(), kind, -1, -1, ptr::null_mut(), 0) }
    }

    fn select(&mut self, index: i32) -> Result<(), Error> {
        self.index = check("select stream", index)?;
        let clock = self.stream().time_base;
        if clock.num <= 0 || clock.den <= 0 {
            return Err(error::invalid_data("invalid stream time base"));
        }
        Ok(())
    }

    /// Reuse a movie probe to inspect its default audio stream.
    pub fn into_audio(mut self) -> Result<Option<Self>, Error> {
        let index = self.find_stream(Track::Audio);
        if index == sys::AVERROR_STREAM_NOT_FOUND {
            return Ok(None);
        }
        self.select(index)?;
        Ok(Some(self))
    }

    pub fn stream(&self) -> &sys::AVStream {
        // SAFETY: av_find_best_stream returned an index in this open input.
        unsafe { &**self.context.as_ref().streams.add(self.index as usize) }
    }

    pub fn parameters(&self) -> &sys::AVCodecParameters {
        // SAFETY: Every AVStream owns a parameter block for its lifetime.
        unsafe { &*self.stream().codecpar }
    }

    pub fn audio_format(&self) -> Result<AudioFormat, Error> {
        let p = self.parameters();
        samples::audio_format(p.sample_rate, &p.ch_layout, p.format)
    }

    pub fn image_format(&self) -> Option<ImageFormat> {
        let p = self.parameters();
        Some(ImageFormat {
            pixels: pixel::pixel_format(p.format).ok()?,
            color: pixel::color(p.color_primaries, p.color_trc, p.color_space, p.color_range),
        })
    }

    pub fn time(&self, ticks: i64) -> Result<RationalTime, Error> {
        let base = self.stream().time_base;
        let ticks = ticks
            .checked_mul(base.num.into())
            .ok_or(error::OUT_OF_RANGE)?;
        let frequency =
            NonZeroU32::new(base.den as u32).expect("select checks the stream time base");
        Ok(RationalTime::new(ticks, frequency))
    }

    pub fn start_time(&self) -> Result<Option<RationalTime>, Error> {
        let start = self.stream().start_time;
        (start != sys::AV_NOPTS_VALUE)
            .then(|| self.time(start))
            .transpose()
    }

    pub fn stream_duration(&self) -> Result<Option<RationalTime>, Error> {
        let ticks = self.stream().duration;
        (ticks > 0).then(|| self.time(ticks)).transpose()
    }

    pub fn duration(&self) -> Result<Option<RationalTime>, Error> {
        if let Some(duration) = self.stream_duration()? {
            return Ok(Some(duration));
        }
        // SAFETY: The input is live and exclusively accessed on this thread.
        let context = unsafe { self.context.as_ref() };
        if context.duration <= 0 {
            return Ok(None);
        }
        const MICROS: NonZeroU32 =
            NonZeroU32::new(sys::AV_TIME_BASE as u32).expect("AV_TIME_BASE is one million");
        let mut duration = RationalTime::new(context.duration, MICROS);
        // The container can begin before the selected stream. Report the time
        // remaining from this track's origin, excluding any leading material.
        if context.start_time != sys::AV_NOPTS_VALUE
            && let Some(start) = self.start_time()?
        {
            let origin = RationalTime::new(context.start_time, MICROS);
            if start > origin {
                let offset = start.checked_sub(origin).ok_or(error::OUT_OF_RANGE)?;
                duration = duration.checked_sub(offset).ok_or(error::OUT_OF_RANGE)?;
            }
        }
        Ok((duration > RationalTime::ZERO).then_some(duration))
    }

    pub fn start(&self) -> i64 {
        match self.stream().start_time {
            sys::AV_NOPTS_VALUE => 0,
            start => start,
        }
    }

    pub fn read(&mut self, packet: &mut Packet) -> Result<bool, Error> {
        loop {
            // SAFETY: The packet has been unreferenced after its last use.
            let status = unsafe { sys::av_read_frame(self.context.as_ptr(), packet.raw_mut()) };
            if status == sys::AVERROR_EOF {
                self.io.check("read packet", 0)?;
                return Ok(false);
            }
            self.io.check("read packet", status)?;
            if packet.raw_mut().stream_index == self.index {
                return Ok(true);
            }
            packet.clear();
        }
    }

    pub fn seek(&mut self, time: RationalTime) -> Result<(), Error> {
        if time < RationalTime::ZERO {
            return Err(error::OUT_OF_RANGE);
        }
        let base = self.stream().time_base;
        let ticks = i128::from(time.ticks()) * i128::from(base.den)
            / (i128::from(time.ticks_per_second()) * i128::from(base.num));
        let target =
            i64::try_from(ticks + i128::from(self.start())).map_err(|_| error::OUT_OF_RANGE)?;
        // SAFETY: This live input owns the chosen stream and its cursor.
        self.io.check("seek input", unsafe {
            sys::av_seek_frame(
                self.context.as_ptr(),
                self.index,
                target,
                sys::AVSEEK_FLAG_BACKWARD,
            )
        })?;
        Ok(())
    }
}

impl Drop for Input<'_> {
    fn drop(&mut self) {
        // SAFETY: Closes the format before dropping the separately owned AVIO.
        unsafe { sys::avformat_close_input(&mut self.context.as_ptr()) }
    }
}
