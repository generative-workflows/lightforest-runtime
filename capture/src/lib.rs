//! Live input from cameras and microphones, independent of any VM or async runtime.
mod camera;
mod device;
mod error;
mod microphone;

pub use camera::{
    BufferedVideoStream, Camera, VideoFormat, VideoFrame, VideoInput, VideoRequest, VideoStream,
    cameras,
};
pub use device::{CloseHandle, DeviceInfo};
pub use error::{Error, Result};
pub use microphone::{
    AudioFormat, AudioInput, AudioRange, AudioRequest, AudioStream, BufferedAudioStream,
    CapturedAudio, Microphone, microphones,
};
