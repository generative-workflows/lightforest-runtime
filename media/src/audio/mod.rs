//! Interleaved floating-point audio.
mod buffer;
#[cfg(feature = "ffmpeg")]
mod reader;
#[cfg(feature = "ffmpeg")]
mod writer;

pub use buffer::Audio;
#[cfg(feature = "ffmpeg")]
pub use reader::{AudioReader, decode};
#[cfg(feature = "ffmpeg")]
pub use writer::{AudioFormat, AudioWriter};
