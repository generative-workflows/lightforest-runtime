use std::fs;

#[cfg(unix)]
use lightforest_runtime::{Context, Runtime};
use lightforest_runtime::{Mode, Module};
use tempfile::tempdir;

fn compile(source: &str, mode: Mode) -> anyhow::Result<Module> {
    let dir = tempdir()?;
    fs::write(dir.path().join("init.luau"), source)?;
    Module::new(dir.path(), mode)
}

#[test]
fn streams_are_shared_but_processes_are_extension_only() {
    for mode in [Mode::Inference, Mode::Extension] {
        compile("assert(require('@std/io')) return {}", mode).unwrap();
    }
    let process = "assert(require('@std/process')) return {}";
    let err = compile(process, Mode::Inference).err().unwrap();
    assert!(
        err.to_string()
            .contains("unknown standard module: @std/process"),
        "{err}"
    );
    compile(process, Mode::Extension).unwrap();
}

#[cfg(unix)]
fn run(entrypoint: &str) {
    let module = compile(include_str!("luau/process.luau"), Mode::Extension).unwrap();
    Runtime::new()
        .run(&module, Context::new(), entrypoint)
        .unwrap();
}

#[cfg(unix)]
#[test]
fn run_preserves_bytes_arguments_environment_and_exit_status() {
    run("capture");
}

#[cfg(unix)]
#[test]
fn run_drains_both_output_pipes_while_writing() {
    run("duplex");
}

#[cfg(unix)]
#[test]
fn interactive_streams_support_lines_binary_data_and_eof() {
    run("interactive");
}

#[cfg(unix)]
#[test]
fn exit_leaves_the_output_pipes_readable() {
    run("afterExit");
}

#[cfg(unix)]
#[test]
fn kill_interrupts_wait_and_stream_operations_are_exclusive() {
    run("kill");
}

#[cfg(unix)]
#[test]
fn timeout_returns_an_unsuccessful_result() {
    run("timeout");
}

#[cfg(unix)]
#[test]
fn invalid_inputs_and_launch_failures_raise_errors() {
    run("errors");
}

#[cfg(unix)]
#[test]
fn cancelling_a_wait_leaves_the_child_running() {
    run("cancelWait");
}

#[cfg(target_os = "linux")]
#[test]
fn vm_teardown_terminates_an_unfinished_child() {
    use std::thread;
    use std::time::{Duration, Instant};

    let dir = tempdir().unwrap();
    let pid_path = dir.path().join("pid");
    let script = r#"
        local process = require("@std/process")
        return { run = function()
            local child = process.spawn({"sh", "-c", [[echo $$ > "$1"; echo ready; exec sleep 30]], "test", "$PID"})
            assert(child.stdout:readLine() == "ready")
        end }
    "#;
    let module = compile(
        &script.replace("$PID", &pid_path.to_string_lossy()),
        Mode::Extension,
    )
    .unwrap();
    let runtime = Runtime::new();
    runtime.run(&module, Context::new(), "run").unwrap();

    // Tokio reaps on a best-effort basis. Only require termination here.
    let pid: u32 = fs::read_to_string(pid_path)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) {
        if stat.contains(") Z ") {
            break;
        }
        assert!(Instant::now() < deadline, "worker outlived its VM");
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
#[test]
fn cancelling_run_requests_termination_before_teardown() {
    let dir = tempdir().unwrap();
    let script = r#"
        local process = require("@std/process")
        local task = require("@std/task")
        local path = "$PID"
        return { run = function()
            local pending = task.spawn(function()
                process.run({"sh", "-c", [[echo $$ > "$1"; exec sleep 30]], "test", path})
            end)
            local function check(condition)
                local script = "while " .. condition .. "; do sleep 0.01; done"
                return process.run({"sh", "-c", script, "test", path}, {timeout = 5}).ok
            end
            assert(check([[! test -s "$1"]]))
            task.cancel(pending)
            assert(check([[kill -0 "$(cat "$1")" 2>/dev/null]]))
        end }
    "#;
    let script = script.replace("$PID", &dir.path().join("pid").to_string_lossy());
    let module = compile(&script, Mode::Extension).unwrap();
    Runtime::new().run(&module, Context::new(), "run").unwrap();
}
