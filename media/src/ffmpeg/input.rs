use std::ptr::{self, NonNull};

use ffmpeg_sys_next as sys;

use super::error::check;
use super::io::Io;
use super::packet::Packet;
use crate::{Error, error};

#[derive(Clone, Copy)]
pub enum Track {
    Video,
    Audio,
}

pub struct Input<R> {
    context: NonNull<sys::AVFormatContext>,
    io: Io<R>,
    index: i32,
}

impl<R> Input<R> {
    pub fn open(mut io: Io<R>, track: Track) -> Result<Self, Error> {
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

    pub fn stream(&self) -> &sys::AVStream {
        // SAFETY: av_find_best_stream returned an index in this open input.
        unsafe { &**self.context.as_ref().streams.add(self.index as usize) }
    }

    pub fn parameters(&self) -> &sys::AVCodecParameters {
        // SAFETY: Every AVStream owns a parameter block for its lifetime.
        unsafe { &*self.stream().codecpar }
    }

    /// Both readers use the first picture as the origin, including soundtracks
    /// that start before it. A standalone track uses its own start.
    pub fn origin(&self) -> f64 {
        let video = self.find_stream(Track::Video);
        if video >= 0 {
            // SAFETY: The stream belongs to this context for its entire lifetime.
            let stream = unsafe { &**self.context.as_ref().streams.add(video as usize) };
            if stream.start_time != sys::AV_NOPTS_VALUE {
                return seconds(stream, stream.start_time);
            }
        }
        self.seconds(self.start())
    }

    pub fn seconds(&self, ticks: i64) -> f64 {
        seconds(self.stream(), ticks)
    }

    pub fn relative(&self, ticks: i64) -> f64 {
        self.seconds(ticks.saturating_sub(self.start()))
    }

    pub fn target(&self, seconds: f64) -> Result<i64, Error> {
        let base = self.stream().time_base;
        let ticks = seconds * f64::from(base.den) / f64::from(base.num);
        if !(0.0..i64::MAX as f64).contains(&ticks) {
            return Err(error::OUT_OF_RANGE);
        }
        self.start()
            .checked_add(ticks.floor() as i64)
            .ok_or(error::OUT_OF_RANGE)
    }

    pub fn start(&self) -> i64 {
        match self.stream().start_time {
            sys::AV_NOPTS_VALUE => 0,
            start => start,
        }
    }

    pub fn avg_fps(&self) -> Option<f64> {
        let rate = self.stream().avg_frame_rate;
        (rate.num > 0 && rate.den > 0).then(|| f64::from(rate.num) / f64::from(rate.den))
    }

    pub fn duration(&self) -> Option<f64> {
        let stream = self.stream();
        if stream.duration > 0 {
            return Some(self.seconds(stream.duration));
        }
        // SAFETY: The context is live and borrowed.
        let context = unsafe { self.context.as_ref() };
        if context.duration <= 0
            || context.nb_streams > 1
                && self.parameters().codec_type == sys::AVMediaType::AVMEDIA_TYPE_AUDIO
        {
            return None;
        }
        let mut duration = context.duration as f64 / f64::from(sys::AV_TIME_BASE);
        if context.start_time != sys::AV_NOPTS_VALUE {
            let start = context.start_time as f64 / f64::from(sys::AV_TIME_BASE);
            duration -= (self.seconds(self.start()) - start).max(0.);
        }
        (duration > 0.).then_some(duration)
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

    pub fn seek(&mut self, target: i64) -> Result<(), Error> {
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

impl<R> Drop for Input<R> {
    fn drop(&mut self) {
        // SAFETY: Closes the format before dropping the separately owned AVIO.
        unsafe { sys::avformat_close_input(&mut self.context.as_ptr()) }
    }
}

fn seconds(stream: &sys::AVStream, ticks: i64) -> f64 {
    let base = stream.time_base;
    ticks as f64 * f64::from(base.num) / f64::from(base.den)
}
