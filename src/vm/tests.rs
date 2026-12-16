use std::fs;
use std::io::Write;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use tempfile::{tempdir, tempfile};
use tokio::runtime::Builder;

use super::{Chunks, Program};
use crate::native::filesystem::{File, OpenMode};
use crate::runtime::{Executor, Libraries};

fn run(entrypoint: &str, file: File, executor: Arc<Executor>) {
    let root = tempdir().unwrap();
    fs::write(
        root.path().join("init.luau"),
        include_str!("../../tests/luau/file.luau"),
    )
    .unwrap();
    let mut program = Program::load(
        &Chunks::compile(root.path()).unwrap(),
        Libraries::compile(Vec::new()).unwrap(),
    )
    .unwrap();
    let entry = program.functions.get_mut(entrypoint).unwrap();
    *entry = entry.bind(file).unwrap();
    program
        .run(entrypoint, |lua| {
            lua.set_app_data(executor);
            Ok(())
        })
        .unwrap();
}

fn sample() -> File {
    let mut source = tempfile().unwrap();
    source.write_all(b"abcdefgh").unwrap();
    File::new(source, OpenMode::Read)
}

#[test]
fn files_support_exact_reads_from_multiple_coroutines() {
    run("read", sample(), Default::default());
}

#[test]
fn invalid_file_ranges_raise_recoverable_errors() {
    run("invalid", sample(), Default::default());
}

#[test]
fn small_ranges_can_be_read_from_files_larger_than_a_luau_buffer() {
    let source = tempfile().unwrap();
    source.set_len((1 << 32) + 1).unwrap();
    run(
        "large",
        File::new(source, OpenMode::Read),
        Default::default(),
    );
}

#[test]
fn file_io_failures_raise_luau_errors() {
    let root = tempdir().unwrap();
    let mut write_only = fs::File::create(root.path().join("sample")).unwrap();
    write_only.write_all(b"data").unwrap();
    run(
        "ioFailure",
        File::new(write_only, OpenMode::Read),
        Default::default(),
    );
}

#[test]
fn a_pending_read_yields_and_can_be_cancelled() {
    // Hold the only blocking worker until the VM exits, so the read must yield.
    let runtime = Builder::new_current_thread()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    let (release, wait) = mpsc::channel::<()>();
    runtime.spawn_blocking(move || {
        let _ = wait.recv_timeout(Duration::from_secs(10));
    });
    run(
        "cancel",
        sample(),
        Arc::new(Executor::with_runtime(runtime)),
    );
    drop(release);
}
