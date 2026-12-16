//! Native operations and their access policies. Keep these independent of
//! the embedding runtime, VM, and Luau bindings.

pub mod filesystem;
pub mod http;
pub mod io;
pub mod process;
