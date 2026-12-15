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
