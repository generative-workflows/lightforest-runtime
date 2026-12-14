local indexing = require("@std/tensor/indexing")
local dispatch = require("@std/tensor/dispatch")

export type Tensor = dispatch.NativeTensor
export type TensorLike = dispatch.TensorLike
export type DType = dispatch.DType
export type Shape = dispatch.Shape
export type Device = dispatch.Device
export type Selector = TensorSelector
export type Span = TensorSpan
export type Protocol<T> = {
    dequantize: (T) -> Tensor,
    bind: ((T, DType) -> T)?,
    storages: ((T) -> {Tensor})?,
}

type Factory = (Shape, DType, Device) -> Tensor
type Unary = (Tensor) -> Tensor
type Reduction = (Tensor, number?, boolean?) -> Tensor

type Native = {
    -- Construction
    arange: (number, number, number, DType, Device) -> Tensor,
    empty: Factory,
    fromTable: ({number}, DType, Device) -> Tensor,
    ones: Factory,
    onesLike: Unary,
    rand: Factory,
    randn: Factory,
    zeros: Factory,
    zerosLike: Unary,

    -- Storage
    bind: (Tensor, DType) -> Tensor,
    cast: (Tensor, DType) -> Tensor,
    prefetch: ({Tensor}) -> (),

    -- Pointwise
    abs: Unary,
    clamp: (Tensor, number, number) -> Tensor,
    cos: Unary,
    exp: Unary,
    log: Unary,
    neg: Unary,
    pow: (Tensor, number) -> Tensor,
    rsqrt: Unary,
    sin: Unary,
    sqrt: Unary,
    square: Unary,

    -- Reductions
    amax: Reduction,
    amin: Reduction,
    mean: Reduction,
    sum: Reduction,

    -- Composition
    cat: ({Tensor}, number?) -> Tensor,
    stack: ({Tensor}, number?) -> Tensor,

    -- Activations
    gelu: Unary,
    relu: Unary,
    sigmoid: Unary,
    silu: Unary,
    softmax: (Tensor, number) -> Tensor,
    tanh: Unary,

    -- Layers
    attention: (Tensor, Tensor, Tensor, {}?) -> Tensor,
    linear: (Tensor, Tensor, Tensor?) -> Tensor,
    matmul: (Tensor, Tensor) -> Tensor,
    rmsNorm: (Tensor, Tensor, number) -> Tensor,
}

local native: Native = ...

local function bind(t: TensorLike, dtype: DType): TensorLike
    local ops = dispatch.protocol(t)
    if not ops then
        return native.bind(t :: Tensor, dtype)
    end
    if ops.bind then
        return ops.bind(t, dtype)
    end
    local bound = table.clone(t :: any)
    bound.dtype = dtype
    return bound
end

local function prefetch(tensors: {TensorLike})
    local handles: {Tensor} = {}
    for _, t in tensors do
        local ops = dispatch.protocol(t)
        if not ops then
            table.insert(handles, t :: Tensor)
        elseif ops.storages then
            for _, handle in ops.storages(t) do
                table.insert(handles, handle)
            end
        end
    end
    native.prefetch(handles)
end

local attention = dispatch.ternary("attention", function(q: Tensor, k: Tensor, v: Tensor?, options: {}?)
    return native.attention(q, k, assert(v), options)
end)

local tensor = {
    NotImplemented = dispatch.NotImplemented,

    -- Construction
    arange = native.arange,
    empty = native.empty,
    fromTable = native.fromTable,
    ones = native.ones,
    onesLike = dispatch.unary("onesLike", native.onesLike),
    rand = native.rand,
    randn = native.randn,
    zeros = native.zeros,
    zerosLike = dispatch.unary("zerosLike", native.zerosLike),

    -- Storage
    bind = bind,
    cast = dispatch.unary("cast", native.cast),
    clone = dispatch.unary("clone", function(x: Tensor) return x:clone() end),
    contiguous = dispatch.unary("contiguous", function(x: Tensor) return x:contiguous() end),
    prefetch = prefetch,

    -- Indexing
    all = "all" :: "all",
    ellipsis = "ellipsis" :: "ellipsis",
    index = dispatch.index,
    indexSelect = dispatch.indexSelect,
    select = dispatch.unary("select", function(x: Tensor, dim: number, i: number) return x:select(dim, i) end),
    slice = dispatch.unary("slice", function(x: Tensor, dim: number, a: number, b: number, step: number?)
        return x:slice(dim, a, b, step)
    end),
    span = indexing.span,

    -- Shape
    expand = dispatch.unary("expand", function(x: Tensor, shape: Shape) return x:expand(shape) end),
    flatten = dispatch.unary("flatten", function(x: Tensor, first: number?, last: number?)
        return x:flatten(first, last)
    end),
    permute = dispatch.unary("permute", function(x: Tensor, dims: {number}) return x:permute(dims) end),
    reshape = dispatch.unary("reshape", function(x: Tensor, shape: Shape) return x:reshape(shape) end),
    squeeze = dispatch.unary("squeeze", function(x: Tensor, dim: number?) return x:squeeze(dim) end),
    transpose = dispatch.unary("transpose", function(x: Tensor, a: number, b: number) return x:transpose(a, b) end),
    unsqueeze = dispatch.unary("unsqueeze", function(x: Tensor, dim: number) return x:unsqueeze(dim) end),

    -- Pointwise
    abs = dispatch.unary("abs", native.abs),
    add = dispatch.binary("add", function(a: Tensor, b: Tensor) return a + b end),
    clamp = dispatch.unary("clamp", native.clamp),
    cos = dispatch.unary("cos", native.cos),
    div = dispatch.binary("div", function(a: Tensor, b: Tensor) return a / b end),
    exp = dispatch.unary("exp", native.exp),
    log = dispatch.unary("log", native.log),
    mul = dispatch.binary("mul", function(a: Tensor, b: Tensor) return a * b end),
    neg = dispatch.unary("neg", native.neg),
    pow = dispatch.unary("pow", native.pow),
    rsqrt = dispatch.unary("rsqrt", native.rsqrt),
    sin = dispatch.unary("sin", native.sin),
    sqrt = dispatch.unary("sqrt", native.sqrt),
    square = dispatch.unary("square", native.square),
    sub = dispatch.binary("sub", function(a: Tensor, b: Tensor) return a - b end),

    -- Reductions
    amax = dispatch.unary("amax", native.amax),
    amin = dispatch.unary("amin", native.amin),
    mean = dispatch.unary("mean", native.mean),
    sum = dispatch.unary("sum", native.sum),

    -- Composition
    cat = dispatch.join("cat", native.cat),
    chunk = dispatch.partition("chunk", function(x, chunks, dim) return x:chunk(chunks, dim) end),
    split = dispatch.partition("split", function(x, size, dim) return x:split(size, dim) end),
    stack = dispatch.join("stack", native.stack),

    -- Activations
    gelu = dispatch.unary("gelu", native.gelu),
    relu = dispatch.unary("relu", native.relu),
    sigmoid = dispatch.unary("sigmoid", native.sigmoid),
    silu = dispatch.unary("silu", native.silu),
    softmax = dispatch.unary("softmax", native.softmax),
    tanh = dispatch.unary("tanh", native.tanh),

    -- Layers
    attention = function(q: TensorLike, k: TensorLike, v: TensorLike, options: {}?)
        return attention(q, k, v, options)
    end,
    linear = dispatch.ternary("linear", native.linear),
    matmul = dispatch.binary("matmul", native.matmul),
    rmsNorm = dispatch.binary("rmsNorm", native.rmsNorm),
}

-- Custom representations can opt into the same bracket and method syntax.
function tensor.__index(x: TensorLike, key: any): any
    if type(key) == "string" then
        return (tensor :: any)[key]
    elseif type(key) == "number" then
        return tensor.index(x, key)
    end
    assert(type(key) == "table", "expected a position or selector list")
    local limit = #x.shape + 1
    local count = 0
    for i in next, key do
        count += 1
        assert(type(i) == "number" and i % 1 == 0 and i > 0 and i <= limit,
            "invalid selector list")
    end
    assert(count == #key, "expected a contiguous selector list")
    return tensor.index(x, table.unpack(key))
end

return tensor
