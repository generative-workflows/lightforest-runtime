//! Native media values and readers for Luau. Register with the host's chosen namespace.
mod audio;
mod capture;
mod image;
mod io;
mod video;

use lightforest_runtime::{Library, include_library};

pub use audio::Audio;
pub use image::Image;

/// Build the media library. Files are resolved with each instance's capabilities.
pub fn library() -> Library {
    include_library!("$CARGO_MANIFEST_DIR/luau")
        .native("audio", audio::module)
        .native("capture", capture::module)
        .native("image", image::module)
        .native("video", video::module)
        .initialize(capture::initialize)
}
