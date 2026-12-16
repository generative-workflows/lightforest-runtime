//! Embed Lightforest modules in fresh Luau VMs.
//!
//! ```no_run
//! use lightforest_runtime::{Context, Mode, Module, Runtime};
//!
//! let runtime = Runtime::new();
//! let module = Module::new("./my_module", Mode::Inference)?;
//! runtime.run(&module, Context::new(), "generate")?;
//! # Ok::<(), anyhow::Error>(())
//! ```

mod file;
mod io;
mod process;
mod runtime;
mod safetensors;
mod stdlib;
mod tensor;
mod vm;

pub use runtime::http::{HttpAccess, HttpHeaders, HttpPolicy, Origin};
pub use runtime::{Context, FilesystemAccess, FilesystemContext, Mode, Module, Runtime};
