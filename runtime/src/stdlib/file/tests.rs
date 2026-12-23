use std::fs;
use std::io::Write;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use tempfile::{tempdir, tempfile};
use tokio::runtime::Builder;

use crate::native::filesystem::{File, OpenMode};
use crate::runtime::{Executor, InstanceConfig, Library, Runtime};

fn run(entrypoint: &str, file: File, executor: Arc<Executor>) {
    let fixtures = Library::new()
        .source("cases", include_str!("../../../tests/luau/file.luau"))
        .native("input", move |lua| {
            lua.set_app_data(executor.clone());
            let input = lua.create_table()?;
            input.set("file", file.clone())?;
            Ok(input)
        });
    let root = tempdir().unwrap();
    fs::write(
        root.path().join("init.luau"),
        format!(
            r#"
            local cases = require("@test/cases")
            return {{ run = function()
                cases.{entrypoint}(require("@test/input").file)
            end }}
        "#
        ),
    )
    .unwrap();
    let mut instance = Runtime::builder()
        .library("test", fixtures)
        .build()
        .unwrap()
        .load_module(root.path())
        .unwrap()
        .instantiate(InstanceConfig::new())
        .unwrap();
    let run = instance.exports().get("run").unwrap();
    futures_lite::future::block_on(instance.call::<()>(run, ())).unwrap();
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

#[test]
fn an_open_file_does_not_retain_the_writer_executor() {
    let executor = Arc::new(Executor::default());
    let owner = Arc::downgrade(&executor);
    let file = File::new(tempfile().unwrap(), OpenMode::WriteRead);
    run("write", file.clone(), executor);
    assert!(owner.upgrade().is_none());
    assert_eq!(file.read(0, None, 8).unwrap(), b"hello");
}
