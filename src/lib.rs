//! Embed Lightforest modules in fresh Luau VMs.
//!
//! ```no_run
//! use lightforest_runtime::{Capabilities, Runtime};
//!
//! let runtime = Runtime::new();
//! let module = runtime.load_module("./my_module")?;
//! module.run(Capabilities::new(), "generate")?;
//! # Ok::<(), anyhow::Error>(())
//! ```

mod native;
mod runtime;
mod stdlib;
mod vm;

pub use mlua;
pub use native::filesystem::{FilesystemAccess, FilesystemContext};
pub use native::http::{HttpAccess, HttpHeaders, HttpPolicy, Origin};
pub use native::process::{ProcessPolicy, ProcessRequest};
pub use runtime::{CallContext, Capabilities, Library, Module, Runtime, RuntimeBuilder};

#[doc(hidden)]
pub use runtime::embedded as __embedded;

/// Embed a directory of Luau modules as a [Library]. Both `a.luau` and
/// `a/init.luau` register the logical path `a`. Duplicate paths fail at build.
/// Use `cargo:rerun-if-changed` in build.rs to track directory additions.
///
/// ```
/// let library = lightforest_runtime::include_library!("$CARGO_MANIFEST_DIR/std");
/// ```
#[macro_export]
macro_rules! include_library {
    ($path:tt) => {{
        use $crate::__embedded::include_dir;
        static SOURCES: include_dir::Dir<'static> = include_dir::include_dir!($path);
        $crate::__embedded::library(&SOURCES)
    }};
}
