//! Contiguous, row-major pixel buffers.
mod buffer;
mod color;
#[cfg(feature = "ffmpeg")]
mod decode;
mod dynamic;

pub use buffer::ImageBuffer;
pub use color::{ColorInfo, ColorPrimaries, ColorTransfer};
#[cfg(feature = "ffmpeg")]
pub use decode::decode;
pub use dynamic::Image;
