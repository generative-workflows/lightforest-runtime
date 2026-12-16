# Tensor dispatch and execution

This document summarizes the dispatch, conversion and residency rules in
[the SDK design](https://github.com/generative-workflows/home/issues/7#issuecomment-7638072117).
The model API stays the same.

## Native tensors and the Luau protocol

Constructors, ordinary operations and safetensors lookups return native
userdata directly. Import `@inference/tensor` for both native and custom objects.
Native bindings are private. Code that previously read `x.data` on an ordinary
tensor should use `x` itself.

A representation shares a table of operations through its metatable's
`__tensor` field. The only handler required for ordinary nonmutating
computation is `dequantize`. It returns a native tensor of the logical
dtype. Here a custom object represents a tensor scaled by a second tensor.

```lua
local tensor = require("@inference/tensor")
local ops = {}
function ops.dequantize(t)
    return t.values * t.scale
end

local mt = {
    __tensor = ops, __index = tensor.__index,
    __add = tensor.add, __sub = tensor.sub,
    __mul = tensor.mul, __div = tensor.div,
}
local values = tensor.fromTable({1, 2}, "f32", "cpu")
local scaled = setmetatable({
    values = values, scale = tensor.fromTable({2}, "f32", "cpu"),
    shape = values.shape, device = values.device, dtype = values.dtype,
}, mt)
local y = tensor.gelu(scaled)
```

Functions such as `tensor.slice(t, ...)` work without `__index`. The example
adds it to support `t:slice(...)` and supplies metamethods for operator syntax.
A representation can implement `bind` to override shallow binding and
`storages` to participate in prefetch. Binding and prefetch never dequantize.

## Indexing

`tensor.__index` forwards method names to the tensor module and bracket reads
to `tensor.index(x, ...)`. Use the functional form for generic code that also
accepts custom objects without this metatable hook.

A representation may implement `ops.index(x, ...)`. It receives the original
selectors, including negative positions and ellipses. A tensor used as an
index participates in protocol selection too. The usual `NotImplemented` and
mixed-protocol rules apply. Dense fallback converts each operand once and
applies basic views before gathering so it copies only the selected region.

On a native tensor, numbers remove dimensions and spans preserve them.
Both share storage. An index vector preserves its dimension and allocates
a new result. A custom representation may dequantize, so callers cannot
assume storage sharing across representations.

## Dispatch and fallback

Dispatch considers tensor operands in their original order, including optional
biases. Each operation knows its signature and passes other arguments through.
Native operands alone go straight to the primitive. A shared protocol gets
one chance to handle the operation, even when it appears on multiple operands.

For a nonmutating value operation, a missing handler, distinct protocols or
the exact `tensor.NotImplemented` sentinel requests dense fallback. The runtime
reports the implicit conversion, dequantizes custom operands and invokes the
native operation. Errors propagate. Neither `nil` nor `false` declines a call.

Native slice, select and transpose share storage. Reshape may copy. Clone
and indexSelect allocate independent storage. Dimensions and indices are
one-based, and both slice endpoints are inclusive.

Custom operations promise equivalent values. NVFP4 matrix transpose swaps
logical dimensions and toggles a flag while sharing packed parts. A slice
without a specialized handler can retain an entire dequantized allocation.
Never use this fallback for mutation or an explicit alias guarantee.

## Native code selects the implementation

A representation installs optional handlers when its module loads if the
corresponding kernel exists. Native operations have stable signatures.
There are no public capability
queries or special return values for unsupported operations. The backend
chooses its implementation before execution. An error propagates to the
caller without trying another implementation.

The CPU implementation of NVFP4 linear validates metadata before acquiring
the inputs. Rust chooses output-row tiles for the decoded weights and owns
the temporary buffers. The decoder writes directly into the requested dtype.
ATen applies linear with the corresponding bias slice. A future fused kernel
can replace this implementation without changing the layout or model.

The CPU backend targets 4 MiB of decoded weights per tile, with at least one row.
It excludes packed inputs, outputs, ATen workspace and tensors retained by
autograd. Explicit dequantization allocates the entire requested output.

## Execution and storage

The host grants filesystem access per invocation. Each VM has its own
inference execution context for native computation, including residency
acquisition and temporary storage. CPU operations are synchronous. Dense CUDA
operations use ATen's default stream on each GPU. The first operation on a
mapped weight reads the file on CPU and transfers the data to its target
device before use.

- Binding and advisory prefetch require no reads of weight data.
- An operation acquires an owned resident handle for every input it uses.
  Shallow ATen handles share storage and preserve graph history.
- The initial cache keeps mapped data resident. Its lifetime is private to
  storage. Callers depend only on the acquired handle.
- ATen manages allocation lifetimes on the default stream. Host reads and
  transfers to CPU wait for the data to become available.

Eviction, custom streams and graph capture remain future work.
