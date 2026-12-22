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
