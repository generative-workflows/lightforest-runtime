use std::fs;

use futures_lite::future::block_on;
use lightforest_runtime::{
    Capabilities, FilesystemAccess, FilesystemContext, InstanceConfig, Runtime,
};
use tempfile::tempdir;

fn run(source: &str, grants: Capabilities) {
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        format!("return {{ test = function()\n{source}\nend }}"),
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("media", lightforest_media_luau::library())
        .build()
        .unwrap();
    let module = runtime.load_module(dir.path()).unwrap();
    let mut instance = module
        .instantiate(InstanceConfig::new().capabilities(grants))
        .unwrap();
    let test = instance.exports().get("test").unwrap();
    block_on(instance.call::<()>(test, ())).unwrap();
}

#[test]
fn image_pixels_and_color() {
    run(include_str!("luau/image.luau"), Capabilities::new());
}

fn fixtures() -> Capabilities {
    let filesystem = FilesystemContext::new()
        .mount("fixtures", "../media/tests", FilesystemAccess::ReadOnly)
        .unwrap();
    Capabilities::new().filesystem(filesystem)
}

#[test]
fn video() {
    run(include_str!("luau/video.luau"), fixtures());
}

#[test]
fn video_writer() {
    run(include_str!("luau/video_writer.luau"), fixtures());
}

#[test]
fn audio() {
    run(include_str!("luau/audio.luau"), fixtures());
}

#[test]
fn paths_require_the_calling_instances_mount() {
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local image = require("@media/image")
        local video = require("@media/video")
        local audio = require("@media/audio")
        local path = "/fixtures/delayed.mkv"
        assert(not pcall(image.decode, path))
        return {
            check = function(allowed)
                for _, decode in {image.decode, video.reader, audio.reader} do
                    assert(pcall(decode, path) == allowed)
                    assert(not pcall(decode, "../media/tests/delayed.mkv"))
                end
            end,
        }
        "#,
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("media", lightforest_media_luau::library())
        .build()
        .unwrap();
    let module = runtime.load_module(dir.path()).unwrap();
    for (grants, allowed) in [(fixtures(), true), (Capabilities::new(), false)] {
        let mut instance = module
            .instantiate(InstanceConfig::new().capabilities(grants))
            .unwrap();
        let check = instance.exports().get("check").unwrap();
        block_on(instance.call::<()>(check, allowed)).unwrap();
    }
}

#[test]
fn capture_is_available_without_initializing_a_device() {
    run(
        r#"
        local capture = require("@media/capture")
        assert(type(capture.cameras) == "function")
        assert(type(capture.microphones) == "function")
    "#,
        Capabilities::new(),
    );
}

#[test]
#[ignore = "opens the default audio input"]
fn capture_microphone() {
    run(
        r#"
        local capture = require("@media/capture")
        local mic = assert(capture.microphones()[1])
        assert(mic.id and mic.name and #mic:formats() > 0)
        assert(not pcall(function() mic:open({sampleRate = 0}) end))
        assert(not pcall(function() mic:open({channels = 1.5}) end))
        local stream = mic:open(mic.defaultFormat)
        assert(stream.sampleRate == mic.defaultFormat.sampleRate)
        assert(stream.channels == mic.defaultFormat.channels)
        local audio, timestamp, first = stream:read(128)
        assert(#audio == 128 and audio.channels == stream.channels)
        assert(timestamp >= 0 and first >= 0)
        stream:close()
    "#,
        Capabilities::new(),
    );
}
