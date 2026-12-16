//! Optional tensor and model libraries for Lightforest's Luau runtime.
//!
//! Register [`library`] under any namespace using `Runtime::builder()`.
//! The build uses `LIBTORCH` or the workspace's active `lfo-dist` installation.
//! Embedding applications must also make LibTorch's shared libraries available
//! to the loader at runtime. On Linux, package them with an appropriate runpath
//! or add the installation's `lib` directory to `LD_LIBRARY_PATH`.

mod bindings;
mod safetensors;
mod tensor;

pub use bindings::library;
