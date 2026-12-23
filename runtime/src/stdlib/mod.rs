mod file;
mod fs;
mod http;
mod io;
mod json;
mod process;
mod task;

use crate::{Library, include_library};

pub use json::{JsonShape, JsonValue};

pub fn library() -> Library {
    include_library!("$CARGO_MANIFEST_DIR/std")
        .native("file", file::module)
        .native("fs", fs::module)
        .native("http", http::module)
        .native("json", json::module)
        .native("process", process::module)
        .native("task", task::module)
}
