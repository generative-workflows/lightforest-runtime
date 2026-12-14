# Lightforest Runtime

`lightforest-runtime` is a Rust library for running Luau programs with an
embedded inference standard library.
The current implementation exercises the CPU path from the
[Node SDK design](https://github.com/generative-workflows/home/issues/7#issuecomment-7638072117).

## Run locally

Install Rust with Cargo, a C++20 compiler and curl. Run these commands from
the repository root. The installer currently ships pins for Linux x86-64 GNU.

```sh
cargo run --locked -p lfo-dist -- install
cargo run --locked --example 01-hello-world
cargo run --locked --example 01-hello-world -- tests/transformer.luau
cargo test --locked
./check-luau.sh
```

### Portable distributions

`lfo-dist` is a separate workspace crate. You can build and test it before
installing LibTorch with `cargo test --locked -p lfo-dist`. The old
`./setup-libtorch.sh` command forwards to `install`.

The first compatible distribution in [dist/manifest.toml](dist/manifest.toml)
wins. Selection checks each package's target and combines its series and local
requirements. A single device must satisfy all CUDA requirements. The installer
queries `nvidia-smi` for driver version and compute capability. If no compatible
device is found, it explains why and selects CPU. Both distributions use
standalone LibTorch 2.15.0. The CUDA 13.2 build still runs the SDK's CPU tensor
operations. Selecting it does not add a Luau CUDA device.

```sh
cargo run -p lfo-dist -- list
cargo run -p lfo-dist -- detect
cargo run -p lfo-dist -- install linux-x64-cu132
cargo run -p lfo-dist -- verify
```

An explicit ID skips hardware detection so CI can assemble a distribution
on a machine without that GPU. Installation caches SHA-256-checked ZIPs in
`.dist/cache/`, extracts packages into a fresh directory, then updates
`.dist/active`. Switching distributions keeps previous installations.
`verify` checks cached archive hashes and the size and CRC of each installed
file. Run `install` again after changing the manifest. Download or verification
errors stop installation and leave the previous selection in place.

Use `--path` to install or verify under another root. Set `LIBTORCH` to
the unpacked directory containing `include/` and `lib/` to override the
default active installation, including on other platforms. For example,

```sh
cargo run -p lfo-dist -- install linux-x64-cpu --path /tmp/lfo
LIBTORCH="/tmp/lfo/$(cat /tmp/lfo/active)/libtorch" cargo test --locked
```

The [example host](examples/01-hello-world/main.rs) runs an embedded greeting
when invoked without a script. The
[transformer example](tests/transformer.luau) binds a small synthetic
checkpoint and runs one transformer block with and without prefetch.
The [NVFP4 test](tests/luau/nvfp4.luau) covers quantized weights and dense fallback.

Pass a Luau file to run your own program.

```lua
local tensor = require("@std/tensor")
local x = tensor.fromTable({1, 2, 3, 4}, "f32", "cpu"):reshape({2, 2})
local y = tensor.matmul(x, x:transpose(1, 2))
print(y.shape[1], y.shape[2])
```

## Tensor operations

Use the flat `tensor` namespace for both native and custom tensors.
Dimensions start at one. The stop value in `arange(start, stop, step, dtype, device)`
is exclusive.

```lua
local tensor = require("@std/tensor")
local x = tensor.arange(0, 6, 1, "f32", "cpu"):reshape({2, 3})
local probabilities = tensor.softmax(x, 2)
local rowMeans = tensor.mean(x, 2, true) -- shape {2, 1}
local columns = tensor.split(x, 1, 2)
local restored = tensor.cat(columns, 2)
```

- `sum`, `mean`, `amax` and `amin` accept an optional dimension and a
  `keepDim` flag. Omit the dimension to reduce all elements.
- `clamp(x, min, max)` and `pow(x, exponent)` take scalar arguments.
- `cat` and `stack` take a list of tensors with matching dtypes.
  `chunk(x, count, dim)` and `split(x, size, dim)` return lists of views
  for native inputs. All four operations default to dimension one.
- `flatten(x, first, last)` defaults to the full dimension range.
  `squeeze(x)` removes all singleton dimensions. Pass a dimension to target one.

## Tensor indexing

Dimensions and positions start at one. Negative positions count from the end,
so `-1` selects the last element. Both endpoints of a span are inclusive.

```lua
local tensor = require("@std/tensor")
local all, span = tensor.all, tensor.span
local x = tensor.zeros({5, 8}, "f32", "cpu")
local indices = tensor.fromTable({3, 1, -1}, "i64", "cpu")

local row = x[3]
local column = x[{all, 3}]
local rows = x[{span(2, 5), all}]
local even = x[{all, span(2, 8, 2)}]
local tail = x[{all, span(3)}]
local head = x[{all, span(nil, 5)}]
local last = x[{all, -1}]
local first = x[{tensor.ellipsis, 1}]
local gathered = x[{indices, all}]
```

`tensor.index(x, all, 3)` is the functional form of `x[{all, 3}]`.
Omitted trailing dimensions stay intact. One ellipsis can cover any number
of dimensions. Spans require a positive integer step and in-range bounds.
Each read accepts at most one one-dimensional `i32` or `i64` index tensor.
Indexed assignment is unsupported.

## Luau modules and types

Use `require("@std/tensor")` for the embedded standard library. The project's
`.luaurc` points the analyzer at the same sources. Use `require("./models/block")`
or `require("../helper")` for local modules. Paths are relative to the importing
module. A directory with an `init.luau` acts like a file at the directory's path.
The runtime caches each resolved module once per program.

Run `./check-luau.sh` to check the standard library, examples and tests in strict
mode. It downloads and verifies luau-lsp 1.70.1 on Linux x86-64, Linux arm64
and macOS. For VS Code, open this repository with the Luau Language Server
extension. Both the editor and CLI load public host types from `std.d.luau`.
Private binding interfaces stay in the Luau modules that use them.

```lua
local tensor = require("@std/tensor")

local function project(x: tensor.Tensor, weight: tensor.TensorLike): tensor.TensorLike
    return tensor.linear(x, weight)
end
```

Native tensors have methods such as `x:reshape(shape)`. For a result that
could have a custom representation, use `tensor.reshape(result, shape)`.
Shape compatibility and device availability are checked at runtime.

## Program context

The example host grants read access under the entry script's directory.
This root bounds local imports and file access through `safetensors.map`.
The runtime reserves `@std/` for embedded modules.

Embedded hosts start without filesystem access and can opt in with the builder.

```rust
use lightforest_runtime::{Program, ProgramContext};

let context = ProgramContext::builder().root("tests").build()?;
let program = Program::new(context)?;
program.execute("local nn = require('@std/nn')")?;
Ok::<(), mlua::Error>(())
```

Use trusted programs and checkpoints. The runtime has no process isolation,
execution timeouts or memory budgets.

## Source layout

- `src/program.rs` and `src/resolver.rs` host the VM and resolve imports.
- `src/bindings/` registers native Luau modules and userdata.
- `src/tensor/` owns tensor metadata, operations, storage and kernel validation.
- `src/safetensors.rs` reads headers using the safetensors crate and creates
  file-backed tensor handles.
- `native/` and `src/tensor/aten.rs` connect Rust to ATen through CXX.
- `std/` contains the Luau tensor, quantization, checkpoint and neural network
  modules. Cargo embeds these sources when building the runtime.

## CPU implementation

Mapping records validated file regions and keeps the open file alive. Binding
a managed weight records its computation dtype. The first operation requiring
the data reads the region and copies it into ATen-owned storage. This uses
synchronous file reads without OS memory mapping. Keep the checkpoint
unchanged while it is in use. Resident buffers live as long as their handles
or ATen aliases need them. Prefetch is advisory and currently does no work.

The CPU path supports dense weights and the
[Comfy NVFP4 layout](https://github.com/Comfy-Org/comfy-quants/blob/main/docs/formats/nvfp4.md)
with a per-layer format marker, packed weights and blocked scales.
NVFP4 linear decodes weights in row tiles and runs ATen linear on CPU.
Ordinary tensors are native userdata. Custom Luau tensors can supply a
`__tensor` protocol with a `dequantize` handler. Nonmutating operations
can fall back to dense values when no specialization applies. See [tensor dispatch and execution](docs/tensor-execution.md)
for the selection rules, temporary storage and residency guarantees.

Fused NVFP4 linear, quantization, nonempty attention options, public autograd
APIs and GPU execution are outside this initial build.

## Release layout

Build the library with `cargo build --release --locked`. A host linking the
library must arrange for its native dependencies to be discoverable at runtime.
For CUDA on Linux the final host should retain `libtorch_cuda.so` for ATen
kernel registration. The runtime's own executables use
`-Wl,--push-state,--no-as-needed,-ltorch_cuda,--pop-state` for this.
Downstream Cargo hosts need to supply their own final linker arguments.

Build the example host with `cargo build --release --locked --example 01-hello-world`.
For Linux, place `target/release/examples/01-hello-world`
under `bin/` and its matching LibTorch shared libraries and dependencies under
the sibling `lib/`. The example searches `$ORIGIN/../lib`. Debug builds
also search the local development installation. Build and ship the bridge and
LibTorch together for each supported target.
