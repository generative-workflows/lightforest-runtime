//! Isolated Luau jobs and model inference for Lightforest.
//!
//! Use [`jobs::library`] in the caller and [`library`] for inference in workers.
//! The build uses `LIBTORCH` or the workspace's active `lfo-dist` installation.
//! Embedding applications must also make LibTorch's shared libraries available
//! to the loader at runtime. On Linux, package them with an appropriate runpath
//! or add the installation's `lib` directory to `LD_LIBRARY_PATH`.

mod inference;

pub mod jobs;

pub use inference::library;
