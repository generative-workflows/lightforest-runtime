# Lightforest Runtime

`lightforest-runtime` embeds Luau in Rust. The optional `lightforest-inference`
crate provides CPU and CUDA tensor operations through LibTorch.

## Why Luau?

[Luau](https://luau.org/) is a variant of Lua with additional sandboxing and type-checking
features.

Lightforest is designed with several properties in mind:
  * **Isolation:** Scripts, or even distinct invocations of the same script, should be isolated from others.
  * **Hot-Reloading:** Script reloads should be ~instantaneous.
  * **Embeddability:** Scripts are fast to run because a host process already owns the CUDA context and preloaded kernels.

The reason for these goals is to enable **liquid computing**: the ability to work with a coding agent to modify software in place.

Our torch/cuda interface is NOT designed to be **memory safe**.

## Portable Distribution

`lfo-dist` produces a portable distribution of libtorch and other libraries needed to run
Lightforest locally.

## Libraries and capabilities

Each runtime includes `@std`. The embedder chooses additional libraries and
their namespaces when building the runtime. Each module retains its runtime
and runs each entrypoint in a fresh VM.

| Library | Modules |
|---|---|
| `@std` | `file`, `fs`, `http`, `io`, `json`, `process`, `task` |
| `@inference` (optional) | `checkpoint`, `cuda`, `device`, `nn`, `safetensors`, `tensor` |

The host grants filesystem, HTTP and process access per call through
`Capabilities`. All three default to denied. Child processes run with the
host's permissions and can access resources outside these grants.

Run the inference example with `cargo run -p lightforest-inference --example 01-hello-world`.
