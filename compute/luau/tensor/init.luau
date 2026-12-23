local devices = require("@lib/device")
local indexing = require("@lib/tensor/indexing")
local dispatch = require("@lib/tensor/dispatch")

export type Tensor = dispatch.NativeTensor
export type TensorLike = dispatch.TensorLike
export type DType = dispatch.DType
export type Shape = dispatch.Shape
export type Device = devices.Device
export type DeviceLike = devices.DeviceLike
export type Selector = TensorSelector
export type Span = TensorSpan
export type Protocol<T> = {
    dequantize: (T) -> Tensor,
    bind: ((T, DType) -> T)?,
    storages: ((T) -> {Tensor})?,
}

export type Interpolation = "nearest" | "bilinear" | "bicubic"
export type Padding = "zeros" | "border" | "reflection"
type Pair = number | {number}
export type Conv2dOptions = {
    stride: Pair?,
    padding: Pair?,
    dilation: Pair?,
    groups: number?,
}

type TensorList = {read [number]: TensorLike}
type Factory = (Shape, DType, DeviceLike) -> Tensor
type Unary = (Tensor) -> Tensor
type Reduction = (Tensor, number?, boolean?) -> Tensor

type Native = {
    registerOperations: (any) -> (),
    -- Construction
    arange: (number, number, number, DType, DeviceLike) -> Tensor,
    empty: Factory,
    fromImage: (NativeImage) -> Tensor,
    fromVideo: ({NativeImage}) -> Tensor,
    fromAudio: (NativeAudio) -> Tensor,
    fromTable: ({number}, DType, DeviceLike) -> Tensor,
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
    batchNorm: (Tensor, Tensor, Tensor, Tensor, Tensor, number?) -> Tensor,
    conv2d: (Tensor, Tensor, Tensor?, Conv2dOptions?) -> Tensor,
    gridSample: (Tensor, Tensor, Interpolation, Padding, boolean) -> Tensor,
    interpolate: (Tensor, Shape, Interpolation, boolean) -> Tensor,
    linear: (Tensor, Tensor, Tensor?) -> Tensor,
    matmul: (Tensor, Tensor) -> Tensor,
    rmsNorm: (Tensor, Tensor, number) -> Tensor,
}

local native: Native = ...

local tensor = {
    --[[ Return this sentinel from a custom handler to request dense fallback. ]]
    NotImplemented = dispatch.NotImplemented,
    --[[ Selects every position in one dimension. ]]
    all = "all" :: "all",
    --[[ Covers any number of omitted dimensions in a selector list. ]]
    ellipsis = "ellipsis" :: "ellipsis",
}

-- Construction

--[[ Creates a sequence from start up to, but excluding, stop. ]]
function tensor.arange(start: number, stop: number, step: number, dtype: DType, device: DeviceLike): Tensor
    return native.arange(start, stop, step, dtype, device)
end

--[[ Allocates a tensor with uninitialized elements. ]]
function tensor.empty(shape: Shape, dtype: DType, device: DeviceLike): Tensor
    return native.empty(shape, dtype, device)
end

--[[ Creates a one-dimensional tensor from the values in list order. ]]
function tensor.fromTable(values: {number}, dtype: DType, device: DeviceLike): Tensor
    return native.fromTable(values, dtype, device)
end

if native.fromImage then
    --[[ Copies pixels to a CPU tensor in height, width, channel order. Preserves raw values, widening u16 to i32. ]]
    function tensor.fromImage(image: NativeImage): Tensor
        return native.fromImage(image)
    end

    --[[ Copies matching images into one CPU tensor in frame, height, width, channel order. ]]
    function tensor.fromVideo(frames: {NativeImage}): Tensor
        return native.fromVideo(frames)
    end

    --[[ Copies interleaved samples into an f32 CPU tensor with one row per sample frame. ]]
    function tensor.fromAudio(audio: NativeAudio): Tensor
        return native.fromAudio(audio)
    end
end

--[[ Creates a tensor filled with ones. ]]
function tensor.ones(shape: Shape, dtype: DType, device: DeviceLike): Tensor
    return native.ones(shape, dtype, device)
end

local onesLike = dispatch.unary("onesLike", native.onesLike)

--[[ Creates a tensor of ones with the shape, dtype and device of x. ]]
function tensor.onesLike(x: TensorLike): TensorLike
    return onesLike(x)
end

--[[ Samples uniformly from the interval [0, 1). ]]
function tensor.rand(shape: Shape, dtype: DType, device: DeviceLike): Tensor
    return native.rand(shape, dtype, device)
end

--[[ Samples from the standard normal distribution. ]]
function tensor.randn(shape: Shape, dtype: DType, device: DeviceLike): Tensor
    return native.randn(shape, dtype, device)
end

--[[ Creates a tensor filled with zeros. ]]
function tensor.zeros(shape: Shape, dtype: DType, device: DeviceLike): Tensor
    return native.zeros(shape, dtype, device)
end

local zerosLike = dispatch.unary("zerosLike", native.zerosLike)

--[[ Creates a tensor of zeros with the shape, dtype and device of x. ]]
function tensor.zerosLike(x: TensorLike): TensorLike
    return zerosLike(x)
end

-- Storage

--[[ Binds a logical dtype to a weight without dequantizing it. ]]
function tensor.bind(t: TensorLike, dtype: DType): TensorLike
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

local cast = dispatch.unary("cast", native.cast)

--[[ Converts the elements of x to the requested dtype. ]]
function tensor.cast(x: TensorLike, dtype: DType): TensorLike
    return cast(x, dtype)
end

local clone = dispatch.unary("clone", function(x: Tensor) return x:clone() end)

--[[ Copies x into independent storage. ]]
function tensor.clone(x: TensorLike): TensorLike
    return clone(x)
end

local contiguous = dispatch.unary("contiguous", function(x: Tensor) return x:contiguous() end)

--[[ Returns x in contiguous memory, copying only when needed. ]]
function tensor.contiguous(x: TensorLike): TensorLike
    return contiguous(x)
end

--[[ Requests the backing storage of each tensor without dequantizing custom weights. ]]
function tensor.prefetch(tensors: {TensorLike}): ()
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

-- Indexing

--[[ Applies one-based selectors in order. Negative positions count from the end. ]]
function tensor.index(x: TensorLike, ...: Selector): TensorLike
    return dispatch.index(x, ...)
end

--[[ Gathers positions along dim using a one-dimensional i32 or i64 index tensor. ]]
function tensor.indexSelect(x: TensorLike, dim: number, indices: TensorLike): TensorLike
    return dispatch.indexSelect(x, dim, indices)
end

local selectAt = dispatch.unary("select", function(x: Tensor, dim: number, i: number) return x:select(dim, i) end)

--[[ Selects one position along dim and removes that dimension. ]]
function tensor.select(x: TensorLike, dim: number, index: number): TensorLike
    return selectAt(x, dim, index)
end

local slice = dispatch.unary("slice", function(x: Tensor, dim: number, a: number, b: number, step: number?)
    return x:slice(dim, a, b, step)
end)

--[[ Selects positions from first through last with a positive step that defaults to one. ]]
function tensor.slice(x: TensorLike, dim: number, first: number, last: number, step: number?): TensorLike
    return slice(x, dim, first, last, step)
end

--[[ Creates an inclusive slice selector. Omitted bounds extend to the start or end of the dimension. ]]
function tensor.span(first: number?, last: number?, step: number?): Span
    return indexing.span(first, last, step)
end

-- Shape

local expand = dispatch.unary("expand", function(x: Tensor, shape: Shape) return x:expand(shape) end)

--[[ Broadcasts singleton dimensions to the requested shape. Use -1 to keep a size. ]]
function tensor.expand(x: TensorLike, shape: Shape): TensorLike
    return expand(x, shape)
end

local flatten = dispatch.unary("flatten", function(x: Tensor, first: number?, last: number?)
    return x:flatten(first, last)
end)

--[[ Combines dimensions first through last into one. Defaults to flattening all dimensions. ]]
function tensor.flatten(x: TensorLike, first: number?, last: number?): TensorLike
    return flatten(x, first, last)
end

local permute = dispatch.unary("permute", function(x: Tensor, dims: {number}) return x:permute(dims) end)

--[[ Reorders the dimensions of x according to the one-based dimension list. ]]
function tensor.permute(x: TensorLike, dims: {number}): TensorLike
    return permute(x, dims)
end

local reshape = dispatch.unary("reshape", function(x: Tensor, shape: Shape) return x:reshape(shape) end)

--[[ Changes the shape while preserving element order, copying only when needed. ]]
function tensor.reshape(x: TensorLike, shape: Shape): TensorLike
    return reshape(x, shape)
end

local squeeze = dispatch.unary("squeeze", function(x: Tensor, dim: number?) return x:squeeze(dim) end)

--[[ Removes singleton dimensions, optionally restricting the operation to dim. ]]
function tensor.squeeze(x: TensorLike, dim: number?): TensorLike
    return squeeze(x, dim)
end

local transpose = dispatch.unary("transpose", function(x: Tensor, a: number, b: number) return x:transpose(a, b) end)

--[[ Swaps dimensions a and b. ]]
function tensor.transpose(x: TensorLike, a: number, b: number): TensorLike
    return transpose(x, a, b)
end

local unsqueeze = dispatch.unary("unsqueeze", function(x: Tensor, dim: number) return x:unsqueeze(dim) end)

--[[ Inserts a dimension of size one at dim. ]]
function tensor.unsqueeze(x: TensorLike, dim: number): TensorLike
    return unsqueeze(x, dim)
end

-- Pointwise

local abs = dispatch.unary("abs", native.abs)

--[[ Returns the absolute value of each element. ]]
function tensor.abs(x: TensorLike): TensorLike
    return abs(x)
end

local add = dispatch.binary("add", function(a: Tensor, b: Tensor) return a + b end)

--[[ Adds x and y elementwise with broadcasting. ]]
function tensor.add(x: TensorLike, y: TensorLike): TensorLike
    return add(x, y)
end

local clamp = dispatch.unary("clamp", native.clamp)

--[[ Clamps each element to the inclusive range from min to max. ]]
function tensor.clamp(x: TensorLike, min: number, max: number): TensorLike
    return clamp(x, min, max)
end

local cos = dispatch.unary("cos", native.cos)

--[[ Computes the cosine of each angle in radians. ]]
function tensor.cos(x: TensorLike): TensorLike
    return cos(x)
end

local div = dispatch.binary("div", function(a: Tensor, b: Tensor) return a / b end)

--[[ Divides x by y elementwise with broadcasting. ]]
function tensor.div(x: TensorLike, y: TensorLike): TensorLike
    return div(x, y)
end

local exp = dispatch.unary("exp", native.exp)

--[[ Returns the natural exponential of each element. ]]
function tensor.exp(x: TensorLike): TensorLike
    return exp(x)
end

local log = dispatch.unary("log", native.log)

--[[ Returns the natural logarithm of each element. ]]
function tensor.log(x: TensorLike): TensorLike
    return log(x)
end

local mul = dispatch.binary("mul", function(a: Tensor, b: Tensor) return a * b end)

--[[ Multiplies x and y elementwise with broadcasting. ]]
function tensor.mul(x: TensorLike, y: TensorLike): TensorLike
    return mul(x, y)
end

local neg = dispatch.unary("neg", native.neg)

--[[ Negates each element. ]]
function tensor.neg(x: TensorLike): TensorLike
    return neg(x)
end

local pow = dispatch.unary("pow", native.pow)

--[[ Raises each element to the given scalar power. ]]
function tensor.pow(x: TensorLike, exponent: number): TensorLike
    return pow(x, exponent)
end

local rsqrt = dispatch.unary("rsqrt", native.rsqrt)

--[[ Returns the reciprocal square root of each element. ]]
function tensor.rsqrt(x: TensorLike): TensorLike
    return rsqrt(x)
end

local sin = dispatch.unary("sin", native.sin)

--[[ Computes the sine of each angle in radians. ]]
function tensor.sin(x: TensorLike): TensorLike
    return sin(x)
end

local sqrt = dispatch.unary("sqrt", native.sqrt)

--[[ Returns the square root of each element. ]]
function tensor.sqrt(x: TensorLike): TensorLike
    return sqrt(x)
end

local square = dispatch.unary("square", native.square)

--[[ Squares each element. ]]
function tensor.square(x: TensorLike): TensorLike
    return square(x)
end

local sub = dispatch.binary("sub", function(a: Tensor, b: Tensor) return a - b end)

--[[ Subtracts y from x elementwise with broadcasting. ]]
function tensor.sub(x: TensorLike, y: TensorLike): TensorLike
    return sub(x, y)
end

-- Reductions

local amax = dispatch.unary("amax", native.amax)

--[[ Computes the maximum along dim or over all elements. Set keepDim to retain reduced dimensions at size one. ]]
function tensor.amax(x: TensorLike, dim: number?, keepDim: boolean?): TensorLike
    return amax(x, dim, keepDim)
end

local amin = dispatch.unary("amin", native.amin)

--[[ Computes the minimum along dim or over all elements. Set keepDim to retain reduced dimensions at size one. ]]
function tensor.amin(x: TensorLike, dim: number?, keepDim: boolean?): TensorLike
    return amin(x, dim, keepDim)
end

local mean = dispatch.unary("mean", native.mean)

--[[ Computes the mean along dim or over all elements. Set keepDim to retain reduced dimensions at size one. ]]
function tensor.mean(x: TensorLike, dim: number?, keepDim: boolean?): TensorLike
    return mean(x, dim, keepDim)
end

local sum = dispatch.unary("sum", native.sum)

--[[ Sums along dim or over all elements. Set keepDim to retain reduced dimensions at size one. ]]
function tensor.sum(x: TensorLike, dim: number?, keepDim: boolean?): TensorLike
    return sum(x, dim, keepDim)
end

-- Composition

local cat = dispatch.join("cat", native.cat)

--[[ Concatenates tensors along an existing dimension. Defaults to dimension one. ]]
function tensor.cat(inputs: TensorList, dim: number?): TensorLike
    return cat(inputs, dim)
end

local chunk = dispatch.partition("chunk", function(x, chunks, dim) return x:chunk(chunks, dim) end)

--[[ Splits x into up to count chunks along dim, which defaults to one. ]]
function tensor.chunk(x: TensorLike, count: number, dim: number?): TensorList
    return chunk(x, count, dim)
end

local split = dispatch.partition("split", function(x, size, dim) return x:split(size, dim) end)

--[[ Splits x along dim (default one) into pieces of the given size. The last piece may be shorter. ]]
function tensor.split(x: TensorLike, size: number, dim: number?): TensorList
    return split(x, size, dim)
end

local stack = dispatch.join("stack", native.stack)

--[[ Stacks equally shaped tensors along a new dimension. Defaults to dimension one. ]]
function tensor.stack(inputs: TensorList, dim: number?): TensorLike
    return stack(inputs, dim)
end

-- Activations

local gelu = dispatch.unary("gelu", native.gelu)

--[[ Applies the Gaussian error linear unit activation elementwise. ]]
function tensor.gelu(x: TensorLike): TensorLike
    return gelu(x)
end

local relu = dispatch.unary("relu", native.relu)

--[[ Replaces negative elements with zero. ]]
function tensor.relu(x: TensorLike): TensorLike
    return relu(x)
end

local sigmoid = dispatch.unary("sigmoid", native.sigmoid)

--[[ Applies the logistic sigmoid elementwise. ]]
function tensor.sigmoid(x: TensorLike): TensorLike
    return sigmoid(x)
end

local silu = dispatch.unary("silu", native.silu)

--[[ Multiplies each element by its logistic sigmoid. ]]
function tensor.silu(x: TensorLike): TensorLike
    return silu(x)
end

local softmax = dispatch.unary("softmax", native.softmax)

--[[ Normalizes exponentials along dim so each slice sums to one. ]]
function tensor.softmax(x: TensorLike, dim: number): TensorLike
    return softmax(x, dim)
end

local tanh = dispatch.unary("tanh", native.tanh)

--[[ Applies the hyperbolic tangent elementwise. ]]
function tensor.tanh(x: TensorLike): TensorLike
    return tanh(x)
end

-- Layers

local scaled_dot_product_attention = dispatch.ternary("scaled_dot_product_attention", function(q: Tensor, k: Tensor, v: Tensor?, options: {}?)
    return native.attention(q, k, assert(v), options)
end)

--[[ Computes scaled dot-product attention. The native implementation accepts only empty or omitted options. ]]
function tensor.scaled_dot_product_attention(q: TensorLike, k: TensorLike, v: TensorLike, options: {}?): TensorLike
    return scaled_dot_product_attention(q, k, v, options)
end

local batchNorm = dispatch.unary("batchNorm", native.batchNorm)

--[[ Normalizes each channel using saved mean and variance, then applies weight and bias. Defaults to epsilon 1e-5. ]]
function tensor.batchNorm(x: TensorLike, mean: Tensor, variance: Tensor, weight: Tensor, bias: Tensor, eps: number?): TensorLike
    return batchNorm(x, mean, variance, weight, bias, eps)
end

local conv2d = dispatch.ternary("conv2d", native.conv2d)

--[[ Convolves a channel-first image or batch with 2D kernels. Stride, padding and dilation accept scalars or height-width pairs. ]]
function tensor.conv2d(x: TensorLike, weight: TensorLike, bias: TensorLike?, options: Conv2dOptions?): TensorLike
    return conv2d(x, weight, bias, options)
end

local gridSample = dispatch.binary("gridSample", native.gridSample)

--[[ Samples a batch at normalized grid coordinates in [-1, 1]. Defaults to bilinear, zero padding and unaligned corners. ]]
function tensor.gridSample(x: TensorLike, grid: TensorLike, mode: Interpolation?, padding: Padding?, alignCorners: boolean?): TensorLike
    return gridSample(x, grid, mode or "bilinear", padding or "zeros", alignCorners or false)
end

local interpolate = dispatch.unary("interpolate", native.interpolate)

--[[ Resizes an NCHW batch to {height, width}. Defaults to nearest sampling and unaligned corners. ]]
function tensor.interpolate(x: TensorLike, size: Shape, mode: Interpolation?, alignCorners: boolean?): TensorLike
    return interpolate(x, size, mode or "nearest", alignCorners or false)
end

local linear = dispatch.ternary("linear", native.linear)

--[[ Multiplies x by the transposed weight matrix and adds the optional bias. ]]
function tensor.linear(x: TensorLike, weight: TensorLike, bias: TensorLike?): TensorLike
    return linear(x, weight, bias)
end

local matmul = dispatch.binary("matmul", native.matmul)

--[[ Computes the matrix product of x and y, broadcasting batch dimensions. ]]
function tensor.matmul(x: TensorLike, y: TensorLike): TensorLike
    return matmul(x, y)
end

local rmsNorm = dispatch.binary("rmsNorm", native.rmsNorm)

--[[ Normalizes x by its root mean square with stabilizer eps and scales the result by weight. ]]
function tensor.rmsNorm(x: TensorLike, weight: TensorLike, eps: number): TensorLike
    return rmsNorm(x, weight, eps)
end

--[[ Provides bracket indexing and tensor methods to custom representations. ]]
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

native.registerOperations(tensor)
return tensor
