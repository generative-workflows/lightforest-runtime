use std::fs;
use std::io::{Seek, SeekFrom};

use anyhow::Result;
use futures_lite::future::block_on;
use lightforest_compute::jobs::{self, Registry, Request, Value};
use lightforest_runtime::{
    Capabilities, FilesystemAccess, FilesystemContext, InstanceConfig, Module, Runtime,
};
use tempfile::tempdir;

fn output_registry() -> Result<Registry> {
    let output = tempdir()?;
    Ok(Registry::new(move |_| {
        let fs =
            FilesystemContext::new().mount("output", output.path(), FilesystemAccess::ReadWrite)?;
        Ok(InstanceConfig::new().capabilities(Capabilities::new().filesystem(fs)))
    }))
}

fn module(runtime: &Runtime, source: &str) -> Result<Module> {
    let dir = tempdir()?;
    fs::write(dir.path().join("init.luau"), source)?;
    runtime.load_module(dir.path())
}

fn register(registry: &Registry, name: &str, module: Module) -> Result<()> {
    block_on(registry.register(name, module, InstanceConfig::new()))
}

#[test]
fn scoped_registration_reverts_an_abandoned_reload() -> Result<()> {
    let registry = Registry::default();
    let runtime = Runtime::new();
    let load = |name: &str, previous: Option<&jobs::Registration>| {
        let source = format!("return {{ name = '{name}', run = function() return {{}} end }}");
        block_on(registry.register_scoped(
            "scale",
            module(&runtime, &source)?,
            InstanceConfig::new(),
            previous,
        ))
    };
    let original = load("first", None)?;
    assert!(load("duplicate", None).is_err());
    let candidate = load("second", Some(&original))?;
    assert_eq!(registry.discover()["scale"].name.as_deref(), Some("second"));
    drop(candidate);
    assert_eq!(registry.discover()["scale"].name.as_deref(), Some("first"));
    let replacement = load("third", Some(&original))?;
    drop(original);
    assert_eq!(registry.discover()["scale"].name.as_deref(), Some("third"));
    drop(replacement);
    assert!(registry.discover().is_empty());
    Ok(())
}

#[test]
fn init_gets_only_config_and_each_submission_has_fresh_state() -> Result<()> {
    let registry = Registry::default();
    register(
        &registry,
        "scale",
        module(
            &Runtime::new(),
            r#"
        local file = require("@std/file")
        local count = 0
        return {
            name = "Scale",
            config = {type = "object", properties = {factor = {type = "number"}}},
            input = {type = "object"},
            output = {type = "object"},
            init = function(config)
                assert(config.x == nil)
                assert(not pcall(file.open, "/output/ungranted", "w"))
                count += 1
                return function(input)
                    assert(input.factor == nil and count == 1)
                    count += 1
                    return {answer = config.factor * input.x}
                end
            end,
        }
    "#,
        )?,
    )?;
    let catalog = registry.discover();
    assert_eq!(catalog["scale"].name.as_deref(), Some("Scale"));
    assert_eq!(
        catalog["scale"].config.as_ref().unwrap()["properties"]["factor"]["type"],
        "number"
    );
    for factor in [2., 3., 2.] {
        let job = registry.submit(
            "scale",
            Request {
                config: [("factor".into(), Value::Number(factor))].into(),
                input: [("x".into(), Value::Number(7.))].into(),
            },
        )?;
        let output = block_on(job.result())?;
        assert!(matches!(output["answer"], Value::Number(n) if n == 7. * factor));
    }
    Ok(())
}

fn app(registry: &Registry) -> Result<Runtime> {
    Runtime::builder()
        .library("compute", jobs::library(registry.clone()))
        .build()
}

fn run_app(runtime: &Runtime, source: &str) -> Result<()> {
    let mut vm = module(runtime, source)?.instantiate(InstanceConfig::new())?;
    let test = vm.exports().get("test")?;
    block_on(vm.call(test, ()))
}

#[test]
fn existing_apps_see_atomic_discovery_and_distinct_operation_ids() -> Result<()> {
    let registry = Registry::default();
    let app = app(&registry)?;
    let runtime = Runtime::new();
    let script = module(
        &runtime,
        r#"
        local discovered = false
        return {
            discover = function()
                discovered = true
                return { one = {name="First"}, two = {} }
            end,
            init = function(config, op)
                assert(not discovered)
                return function(input)
                    return {id = op, body = input.body}
                end
            end,
        }
    "#,
    )?;
    register(&registry, "tools", script)?;
    let invalid = module(
        &runtime,
        "return { init = function() end, run = function() end }",
    )?;
    assert!(register(&registry, "tools", invalid).is_err());
    run_app(
        &app,
        r#"
        local jobs = require("@compute/jobs")
        local json = require("@std/json")
        return { test = function()
            local catalog = jobs.discover()
            assert(catalog["tools/one"].name == "First")
            assert(catalog["tools/two"].input == nil)
            local msg = buffer.fromstring("hello")
            local request = { input = { body = { msg, {empty=json.array(), null=json.null} } } }
            local job = jobs.submit("tools/two", request)
            buffer.fill(msg, 0, 0)
            local result = job:await()
            assert(result.id == "two")
            assert(buffer.tostring(result.body[1]) == "hello")
            assert(json.isArray(result.body[2].empty) and result.body[2].null == json.null)
            assert(not pcall(function() job:await() end))
        end }
    "#,
    )?;
    register(
        &registry,
        "tools",
        module(&runtime, "return {run = function() end}")?,
    )?;
    assert!(!registry.discover().contains_key("tools/one"));
    run_app(
        &app,
        r#"
        local jobs = require("@compute/jobs")
        return {test = function()
            assert(jobs.discover().tools)
            assert(next(jobs.submit("tools"):await()) == nil)
        end}
    "#,
    )?;
    Ok(())
}

#[test]
fn a_job_can_finish_its_reply_after_the_caller_closes_its_writer() -> Result<()> {
    let registry = Registry::default();
    register(
        &registry,
        "echo",
        module(
            &Runtime::new(),
            r#"
        return {run = function(input, socket)
            local n = 0
            while true do
                local msg = socket.reader:readLine()
                if not msg then break end
                n += 1
                socket.writer:write(msg .. "\n")
            end
            socket.writer:write(buffer.fromstring("end"))
            return { count = n }
        end}
    "#,
        )?,
    )?;
    run_app(
        &app(&registry)?,
        r#"
        local jobs = require("@compute/jobs")
        return {test = function()
            local job, socket = jobs.connect("echo")
            socket.writer:write(buffer.fromstring("alpha\n"))
            socket.writer:write("\n")
            socket.writer:close()
            assert(socket.reader:readLine() == "alpha")
            assert(socket.reader:readLine() == "")
            assert(socket.reader:readLine() == "end")
            assert(socket.reader:readLine() == nil)
            assert(job:await().count == 2)
        end}
    "#,
    )
}

#[test]
fn invalid_messages_and_script_errors_surface_to_the_caller() -> Result<()> {
    let registry = Registry::default();
    register(
        &registry,
        "fail",
        module(
            &Runtime::new(),
            r#"
        return {run = function(input)
            if input.bad then return { value = function() end } end
            error("bad checkpoint")
        end}
    "#,
        )?,
    )?;
    run_app(
        &app(&registry)?,
        r#"
        local jobs = require("@compute/jobs")
        return {test = function()
            local cycle = {}
            cycle.child = cycle
            for _, item in {cycle, { [2] = "sparse" }, {true, z = false}, function() end, math.huge} do
                assert(not pcall(jobs.submit, "fail", {input = {x = item}}))
            end
            assert(not pcall(jobs.submit, "missing"))
            assert(not pcall(jobs.submit, "fail", {typo = {}}))
            local ok, err = pcall(function() jobs.submit("fail"):await() end)
            assert(not ok and string.find(tostring(err), "bad checkpoint", 1, true))
            assert(not pcall(function() jobs.submit("fail", {input = {bad = true}}):await() end))
        end}
    "#,
    )
}

#[test]
fn app_and_worker_can_communicate_while_awaiting_and_cancel() -> Result<()> {
    let registry = Registry::default();
    register(
        &registry,
        "busy",
        module(
            &Runtime::new(),
            r#"
        return {run = function(input, socket)
            socket.writer:write("ready\n")
            if input.busy then
                while true do end
            else
                socket.reader:readLine()
            end
        end}
    "#,
        )?,
    )?;
    run_app(
        &app(&registry)?,
        r#"
        local jobs = require("@compute/jobs")
        local task = require("@std/task")
        return {test = function()
            for _, busy in {true, false} do
                local job, socket = jobs.connect("busy", {input = {busy = busy}})
                local taskHandle = task.spawn(function()
                    return pcall(function() job:await() end)
                end)
                assert(socket.reader:readLine() == "ready")
                job:cancel()
                local ok, err = task.join(taskHandle)
                assert(not ok and string.find(tostring(err), "cancelled", 1, true))
                assert(socket.reader:readLine() == nil)
            end
        end}
    "#,
    )
}

#[test]
fn returned_files_and_selected_weights_outlive_their_original_handles() -> Result<()> {
    use lightforest_runtime::File;

    let registry = output_registry()?;
    let rt = Runtime::builder()
        .library("compute", lightforest_compute::library())
        .build()?;
    let worker = module(
        &rt,
        r#"
        local file = require("@std/file")
        local safetensors = require("@compute/safetensors")
        local checkpoint = require("@compute/checkpoint")
        local nn = require("@compute/nn")
        local tensor = require("@compute/tensor")
        return {init = function(config)
            assert(not pcall(file.open, "/models/secret"))
            assert(not pcall(function() config.weights:write("no") end))
            local mapped = safetensors.map(config.weights, "cpu")
            config.weights:close()
            local layers = {packed = nn.linear(16, 1)}
            local model = nn.bind(layers, checkpoint.open(mapped), {dtype = "f32"})
            return function(input)
                local result = model.packed(tensor.ones({2,16}, "f32", "cpu"))
                local out = file.open("/output/result", "w+")
                out:write(input.prefix)
                out:write(tostring(result.shape[1]))
                local same = file.open("/output/result")
                return {files = {out, same}}
            end
        end}
    "#,
    )?;
    register(&registry, "net", worker)?;
    let mut source = fs::File::open("tests/fixtures/tiny.safetensors")?;
    source.seek(SeekFrom::End(-1))?;
    let weights = File::from(source);
    let job = registry.submit(
        "net",
        Request {
            config: [("weights".into(), Value::File(weights.clone()))].into(),
            input: [("prefix".into(), Value::String("batch=".into()))].into(),
        },
    )?;
    let output = block_on(job.result())?;
    drop(registry);
    assert!(weights.len()? > 0);
    let Value::Array(files) = &output["files"] else {
        panic!("expected files")
    };
    assert_eq!(files.len(), 2);
    for value in files {
        let Value::File(file) = value else {
            panic!("expected file")
        };
        assert_eq!(file.read(0, None, 1024)?, b"batch=2");
    }
    Ok(())
}

#[cfg(feature = "media")]
#[test]
fn jobs_stream_media_between_open_files_and_return_the_result() -> Result<()> {
    use lightforest_runtime::File;
    let rt = Runtime::builder()
        .library("media", lightforest_media_luau::library())
        .build()?;
    let registry = output_registry()?;
    register(
        &registry,
        "encode",
        module(
            &rt,
            r#"
        local file = require("@std/file")
        local video = require("@media/video")
        local audio = require("@media/audio")
        return { run = function(input)
            local reader = video.reader(input.source)
            local track = audio.reader(input.source)
            input.source:close()
            local out = file.open("/output/sound.wav", "w+")
            local sound = audio.writer("wav", out)
            local movie = video.writer("ffv1", 10, input.destination)
            movie:write(assert(reader:read()))
            sound:write(track:read(480))
            movie:write(assert(reader:read()))
            movie:finish()
            sound:finish()
            return {sound = out}
        end }
    "#,
        )?,
    )?;
    let mut source = fs::File::open("../media/tests/delayed.mkv")?;
    source.seek(SeekFrom::End(-1))?;
    let mut destination = tempfile::tempfile()?;
    destination.seek(SeekFrom::Start(32))?;
    let job = registry.submit(
        "encode",
        Request {
            config: Default::default(),
            input: [
                ("source".into(), Value::File(File::from(source))),
                (
                    "destination".into(),
                    Value::File(File::writable(destination.try_clone()?)),
                ),
            ]
            .into(),
        },
    )?;
    let output = block_on(job.result())?;
    let Value::File(sound) = &output["sound"] else {
        panic!("expected file")
    };
    assert_eq!(
        lightforest_media::audio::decode(positioned_io::SizeCursor::new(sound))?.len(),
        480
    );
    destination.rewind()?;
    assert_eq!(lightforest_media::video::decode(destination)?.len(), 2);
    Ok(())
}

#[test]
fn removing_a_module_does_not_interrupt_a_connected_job() -> Result<()> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let registry = Registry::default();
    register(
        &registry,
        "codec",
        module(
            &Runtime::new(),
            r#"
        return {
            discover = function() return { ["audio/copy"] = {} } end,
            run = function(input, socket, id)
                local bytes = socket.reader:readExactly(input.size)
                assert(socket.reader:read(1) == nil)
                socket.writer:write(bytes)
                return { id = id }
            end,
        }
    "#,
        )?,
    )?;
    let bytes = vec![0x81; 200_000];
    let id = "codec/audio/copy";
    let request = Request {
        input: [("size".into(), Value::Number(bytes.len() as f64))].into(),
        ..Request::default()
    };
    let (job, mut socket) = registry.connect(id, request)?;
    registry.remove("codec");
    assert!(registry.submit(id, Request::default()).is_err());
    block_on(async {
        socket.write_all(&bytes).await?;
        socket.shutdown().await?;
        let mut output = Vec::new();
        socket.read_to_end(&mut output).await?;
        assert_eq!(output, bytes);
        let result = job.result().await?;
        assert!(matches!(&result["id"], Value::String(s) if s == "audio/copy"));
        Ok(())
    })
}

#[test]
fn a_received_file_has_a_fresh_writer_and_preserves_append_mode() -> Result<()> {
    let registry = output_registry()?;
    register(
        &registry,
        "start",
        module(
            &Runtime::new(),
            r#"
            local file = require("@std/file")
            return { run = function()
                local out = file.open("/output/data", "w+")
                out:write("original")
                local log = file.open("/output/log", "a+")
                log:write("one")
                return { out = out, log = log }
            end }
        "#,
        )?,
    )?;
    let input = block_on(registry.submit("start", Request::default())?.result())?;
    drop(registry);

    let registry = Registry::default();
    register(
        &registry,
        "finish",
        module(
            &Runtime::new(),
            r#"
            local file = require("@std/file")
            return { run = function(input)
                assert(not pcall(file.open, "/output/data"))
                assert(buffer.tostring(input.out:read()) == "original")
                input.out:write("AB")
                input.out:write("C")
                assert(buffer.tostring(input.out:read()) == "ABCginal")
                input.log:write("two")
                assert(buffer.tostring(input.log:read()) == "onetwo")
                assert(not pcall(function() input.log:writeAt("!", 0) end))
            end }
        "#,
        )?,
    )?;
    let request = Request {
        input,
        ..Request::default()
    };
    block_on(registry.submit("finish", request)?.result())?;
    Ok(())
}
