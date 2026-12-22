//! Owned pixels and samples, with optional FFmpeg readers and writers.
//!
//! * [Image] stores contiguous, typed pixels in row order.
//! * [Video] is a vector of images. Timing belongs to the reader.
//! * [Audio] stores interleaved floating-point samples.
//!
//! Disable default features to use the buffers without FFmpeg.
#![deny(unsafe_op_in_unsafe_fn)]

mod error;
#[cfg(feature = "ffmpeg")]
mod ffmpeg;

pub mod audio;
pub mod image;
pub mod video;

pub use audio::Audio;
#[cfg(feature = "ffmpeg")]
pub use audio::{AudioFormat, AudioReader, AudioWriter};
pub use error::{Error, ErrorKind};
pub use image::{ColorInfo, ColorPrimaries, ColorTransfer, Image, ImageBuffer};
pub use video::Video;
#[cfg(feature = "ffmpeg")]
pub use video::{IndexedVideo, VideoFormat, VideoReader, VideoWriter};

/// Result of a media operation.
pub type Result<T> = std::result::Result<T, Error>;
