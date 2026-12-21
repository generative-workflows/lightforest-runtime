//! CPU media backed by FFmpeg. Inputs and outputs are open resources.
#![deny(unsafe_op_in_unsafe_fn)]

mod audio;
mod error;
mod ffmpeg;
mod file;
mod image;
mod time;
mod video;

pub use audio::{AudioBuffer, AudioFile, AudioFrame, AudioMetadata, AudioReader, AudioWriter};
pub use error::{Error, ErrorKind};
pub use ffmpeg::{
    AudioFormat, ColorInfo, ColorPrimaries, ColorRange, ColorSpace, ColorTransfer, Component,
    ImageFormat, PixelFormat, Plane, SampleFormat,
};
pub use image::{Image, ImageMut, Rect};
pub use time::RationalTime;
pub use video::{
    InvalidTimeline, VideoBuffer, VideoCodec, VideoFile, VideoFrame, VideoMetadata, VideoReader,
    VideoWriter, sample_frames,
};
