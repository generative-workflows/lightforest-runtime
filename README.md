# Lightforest Runtime

Lightforest's script runtime, written in Rust and C++.
This provides a small SDK for writing machine learning and media processing functions, 
along with the ability to make network calls.

ML functionality is powered by LibTorch and CUDA.
Scripts are written in Luau.

`lightforest-runtime` runs Luau programs in Rust with CPU and CUDA tensors.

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

## Standard Library Mode

The runtime exposes two modes, **Inference** and **Extension** mode. Each is given a different subset of the standard library.

Inference scripts (which include both local and remote inference and API calls) are designed for
portability and have limited access to the local machine.
Extension hosts are designed to be long-lived and to have full access to the underlying machine.

| Module | Inference | Extension |
|---|:---:|:---:|
| `@std/file` | ✓ | ✓ |
| `@std/fs` | | ✓ |
| `@std/http` | ✓ | ✓ |
| `@std/io` | ✓ | ✓ |
| `@std/json` | ✓ | ✓ |
| `@std/task` | ✓ | ✓ |
| `@std/checkpoint` | ✓ | |
| `@std/cuda` | ✓ | |
| `@std/device` | ✓ | |
| `@std/nn` | ✓ | |
| `@std/safetensors` | ✓ | |
| `@std/tensor` | ✓ | |
| `@std/process` | | ✓ |

Submodules follow their parent library's availability. In both modes, the host's
HTTP policy controls which requests are allowed.
