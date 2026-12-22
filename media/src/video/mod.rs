//! Ordered images. Readers expose playback timing separately.
mod buffer;
#[cfg(feature = "ffmpeg")]
mod indexed;
#[cfg(feature = "ffmpeg")]
mod reader;
#[cfg(feature = "ffmpeg")]
mod writer;

pub use buffer::Video;
#[cfg(feature = "ffmpeg")]
pub use indexed::IndexedVideo;
#[cfg(feature = "ffmpeg")]
pub use reader::{VideoReader, decode};
#[cfg(feature = "ffmpeg")]
pub use writer::{VideoFormat, VideoWriter};
