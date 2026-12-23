use std::sync::mpsc;
use std::time::{Duration, Instant};
use std::{fs, thread};

use futures_lite::future::block_on;
use lightforest_capture::{AudioFormat, AudioStream, VideoFormat, VideoStream};
use lightforest_media::{ColorInfo, Image, ImageBuffer};
use lightforest_runtime::{InstanceConfig, Runtime};

use super::streams::{AudioReader, VideoReader};

#[test]
fn producers_keep_running_during_a_blocking_native_call() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        include_str!("../../tests/luau/capture.luau"),
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("media", crate::library())
        .build()
        .unwrap();
    let mut instance = runtime
        .load_module(dir.path())
        .unwrap()
        .instantiate(InstanceConfig::new())
        .unwrap();
    let (mut camera, video) = VideoStream::channel(VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    })
    .unwrap();
    let (mut mic, audio) = AudioStream::channel(AudioFormat {
        channels: 2,
        sample_rate: 48000,
    })
    .unwrap();
    let (go, start) = mpsc::channel();
    let (done, wait) = mpsc::channel();
    let producer = thread::spawn(move || {
        start.recv_timeout(Duration::from_secs(3)).unwrap();
        for n in 1..=4 {
            let pixels = ImageBuffer::new(1, 1, vec![n], ColorInfo::UNKNOWN).unwrap();
            camera.push(Image::Gray8(pixels), Instant::now()).unwrap();
        }
        mic.push((0..10).map(|v| v as f32), Instant::now()).unwrap();
        done.send(()).unwrap();
    });
    let lua = instance.exports().weak_lua().try_upgrade().unwrap();
    let publish = lua
        .create_function(move |_, ()| {
            go.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
            Ok(())
        })
        .unwrap();
    let run = instance.exports().get("run").unwrap();
    block_on(instance.call::<()>(run, (VideoReader(video), AudioReader(audio), publish))).unwrap();
    producer.join().unwrap();
}

#[test]
fn dropping_the_vm_releases_a_suspended_reader() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local task = require("@std/task")
        return { start = function(video)
            task.spawn(function() video:read() end)
        end }
    "#,
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("media", crate::library())
        .build()
        .unwrap();
    let mut instance = runtime
        .load_module(dir.path())
        .unwrap()
        .instantiate(InstanceConfig::new())
        .unwrap();
    let (mut input, video) = VideoStream::channel(VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    })
    .unwrap();
    let start = instance.exports().get("start").unwrap();
    let vm = instance.exports().weak_lua().clone();
    block_on(instance.call::<()>(start, VideoReader(video))).unwrap();
    block_on(instance.run_until(futures_lite::future::yield_now()));
    drop(instance);
    assert!(vm.try_upgrade().is_none());
    let image = Image::Gray8(ImageBuffer::new(1, 1, vec![1], ColorInfo::UNKNOWN).unwrap());
    assert!(input.push(image, Instant::now()).is_err());
}

#[test]
fn close_interrupts_a_luau_read_and_only_raw_streams_can_be_buffered() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local task = require("@std/task")
        return { run = function(video, mic)
            assert(video.readLatest == nil)
            local frames = video:buffered(3)
            local samples = mic:buffered(3)
            assert(frames.buffered == nil and samples.buffered == nil)
            local reading = task.spawn(function()
                return pcall(function() frames:readLatest() end)
            end)
            assert(frames.width == 1 and frames.height == 1 and frames.fps == 30)
            assert(not pcall(function() frames:tryRead() end))
            frames:close()
            local ok, err = task.join(reading)
            assert(not ok and string.find(tostring(err), "closed"))
            local listening = task.spawn(function()
                return pcall(function() samples:read(2) end)
            end)
            assert(samples.sampleRate == 48000 and samples.channels == 2)
            samples:close()
            local received, message = task.join(listening)
            assert(not received and string.find(tostring(message), "closed"))
        end }
    "#,
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("media", crate::library())
        .build()
        .unwrap();
    let mut instance = runtime
        .load_module(dir.path())
        .unwrap()
        .instantiate(InstanceConfig::new())
        .unwrap();
    let (_camera, video) = VideoStream::channel(VideoFormat {
        width: 1,
        height: 1,
        fps: 30,
    })
    .unwrap();
    let (_input, mic) = AudioStream::channel(AudioFormat {
        sample_rate: 48000,
        channels: 2,
    })
    .unwrap();
    let run = instance.exports().get("run").unwrap();
    block_on(instance.call::<()>(run, (VideoReader(video), AudioReader(mic)))).unwrap();
}
