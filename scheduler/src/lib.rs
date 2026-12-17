//! Cooperative scheduling for one Luau VM, driven by the host on one thread.
//!
//! Install [`Scheduler`] before sandboxing the VM or running guest code. A VM
//! accepts one installation in its lifetime. The scheduler owns coroutine
//! execution. A [`Task`] gives its holder the right to collect a result once.
//!
//! ```
//! use lightforest_scheduler::{Scheduler, mlua::Lua};
//!
//! # async fn example() -> lightforest_scheduler::mlua::Result<()> {
//! let lua = Lua::new();
//! let mut scheduler = Scheduler::new(&lua)?;
//! lua.sandbox(true)?;
//! let add = lua.load("local a, b = ...; return a + b").into_function()?;
//! let task = scheduler.spawn(add, lua.pack_multi((20, 22))?)?;
//! let values = scheduler.drive(&task).await?;
//! assert_eq!(lua.unpack_multi::<i32>(values)?, 42);
//! # Ok(())
//! # }
//! # futures_lite::future::block_on(example()).unwrap();
//! ```
//!
//! # Execution and ownership
//!
//! - Spawning runs the first turn inline. After an async suspension, the host
//!   must poll [`Scheduler::drive`] or [`Scheduler::run_until_idle`] for Luau
//!   to make progress. Neither starts a worker. Native I/O may run separately.
//! - An explicit `coroutine.yield()` waits for a manual resume. The installed
//!   `coroutine.resume`, `wrap`, and `close` functions coordinate with the
//!   scheduler. Keep these hooks intact. Directly resuming or resetting a
//!   managed [`mlua::Thread`] bypasses result and cancellation tracking.
//! - Choose one consumer per result. [`Task::join`] claims it on first poll.
//!   A pending drive can be dropped and retried. A completed drive consumes
//!   the result. Dropping the handle leaves asynchronous work scheduled.
//! - Release Lua app-data guards before awaiting. Avoid retaining strong
//!   references to the VM in suspended native futures. Use [`cancellation_token`]
//!   for work running outside the VM that must stop on cancellation.
//! - Keep the driver outside Lua-owned data. Drop it on the host, outside
//!   callbacks and garbage collection. Shutdown signals cancellation and
//!   closes suspended threads. It cannot undo earlier side effects.

mod coroutine;
mod scheduler;
mod task;

pub use mlua;
pub use scheduler::{Scheduler, cancellation_token, spawn};
pub use task::Task;
