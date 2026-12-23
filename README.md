# Lightforest Runtime

`lightforest-runtime` embeds Luau in Rust. Optional libraries provide FFmpeg
media I/O and CPU and CUDA tensor operations through LibTorch.

## Why Luau?

[Luau](https://luau.org/) is a variant of Lua with additional sandboxing and type-checking
features.

Lightforest is designed with several properties in mind:
  * **Isolation:** Each instance has its own VM, even when instances share compiled code.
  * **Hot-Reloading:** Script reloads should be ~instantaneous.
  * **Embeddability:** Scripts are fast to run because a host process already owns the CUDA context and preloaded kernels.

The reason for these goals is to enable **liquid computing**: the ability to work with a coding agent to modify software in place.

Our torch/cuda interface is NOT designed to be **memory safe**.

## Portable Distribution

`lfo-dist` produces a portable distribution of libtorch and other libraries needed to run
Lightforest locally.

## Libraries and capabilities

Each runtime includes `@std`. The embedder chooses additional libraries and
their namespaces when building the runtime. Load a module to compile a source
snapshot, then instantiate it on the worker that will drive it. Each instance
runs `init.luau` once and exposes the returned table through `exports()`.
Use `call()` to run exported functions with coroutine scheduling.

| Library | Modules |
|---|---|
| `@std` | `file`, `fs`, `http`, `io`, `json`, `process`, `task` |
| `@media` (optional) | `image`, `video`, `audio`, `capture` |
| `@inference` (optional) | `checkpoint`, `cuda`, `device`, `nn`, `safetensors`, `tensor` |

The host grants filesystem, HTTP and process access per instance through
`InstanceConfig`. Grants take effect after initialization and default to denied.
Child processes run with the host's permissions and can access resources outside
these grants.

Calls share state. Background tasks make progress during `call()`, `run_until()`
and `run_until_idle()`. Dropping a pending call discards its result. Its coroutine
can still resume the next time the host drives the instance. Drop the instance
to cancel outstanding tasks.
For hot reload, instantiate the replacement before retiring the previous instance.

Run the inference example with `cargo run -p lightforest-inference --example 01-hello-world`.

## Live capture

Registering `lightforest_media_luau::library()` gives scripts access to cameras
and microphones under the host's OS permissions. There are no per-script
capture grants. On Linux the native backends need ALSA development files and
libclang at build time.

```luau
local capture = require("@media/capture")
local camera = assert(capture.cameras()[1], "No camera")
local mic = assert(capture.microphones()[1], "No microphone")
local video = camera:open():buffered(2)
local audio = mic:open({ sampleRate = 48000 }):buffered(48000)

local frame = video:readLatest()
local samples, timestamp, firstSample = audio:read(480)
video:close()
audio:close()
```

Devices expose `id`, `name`, optional `description`, `isDefault`, `defaultFormat`
and `:formats()`. Device IDs identify the current discovery result. The first
usable camera is the default. Camera formats list combinations of `width`,
`height` and `fps`. Audio ranges pair `channels` with `minSampleRate` and
`maxSampleRate`. Omit settings for defaults. Explicit settings must match.
The stream exposes the negotiated fields, including `sampleRate` for audio.

- A `VideoStream` keeps the newest frame. An `AudioStream` holds up to one
  second of samples. Calling `:buffered(n)` consumes the stream and returns
  a `BufferedVideoStream` or `BufferedAudioStream`. The device writes directly
  to a fresh queue of n frames or n samples per channel. Overflow evicts the
  oldest data. Timestamps and positions continue across the switch.
- `:read()` yields for the oldest unread video frame. Buffered video also has
  `:readLatest()` to skip the backlog. Each frame carries an `image`, a one-based
  `sequence` and a `timestamp`. Sequence gaps count frames skipped after capture.
- `:read(n)` yields until exactly n samples per channel are available. The
  count must fit the queue. The first return is an `Audio` value. The other
  two give the timestamp and zero-based index of its first sample. An overrun
  during a read raises an error to avoid splicing discontinuous audio.
- Both streams use monotonic seconds since the media library initialized in
  this VM. `:tryRead(...)` returns nil immediately if data is incomplete.
  Only one read can be pending. Closing wakes readers. A disconnected input
  reports an error once its remaining complete reads have been consumed.

Run the synthetic tests with `cargo test -p lightforest-capture -p lightforest-media-luau`.
To exercise real devices, run `cargo test -p lightforest-capture --test hardware -- --ignored`.

## Media and inference

Register `lightforest_media_luau::library()` under `media` to enable image,
video and audio decoding from Luau buffers or paths on the instance's filesystem.
This library requires FFmpeg. Writers return encoded buffers.

Enable the `media` feature on `lightforest-inference` to add
`tensor.fromImage`, `tensor.fromVideo` and `tensor.fromAudio`. These copy into
contiguous CPU tensors, preserving sample values and widening unsigned 16-bit
pixels to `i32`. Color and timing information stay with the image and reader.

```luau
local video = require("@media/video")
local tensor = require("@inference/tensor")

return {
    sample = function(path: string)
        local movie = video.reader(path):intoIndexed()
        return tensor.fromVideo(movie:batch({1, 12, 24}))
    end,
}
```
