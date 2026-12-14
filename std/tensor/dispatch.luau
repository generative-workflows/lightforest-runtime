local indexing = require("@std/tensor/indexing")

export type NativeTensor = Tensor
export type DType = TensorDType
export type Shape = {number}
export type Device = string
export type TensorLike = TensorOperand

-- Handler names and representation-specific fields are dynamic at this boundary.
type Handlers = {[string]: (...any) -> any}
local dispatch = {}
local declined: Handlers = table.freeze({} :: Handlers)
dispatch.NotImplemented = declined

function dispatch.protocol(value: unknown): Handlers?
    if type(value) == "table" then
        local mt = getmetatable(value)
        if type(mt) == "table" then
            return rawget(mt :: any, "__tensor")
        end
    end
    return nil
end

local function operand(t: TensorLike): Handlers?
    if typeof(t) == "Tensor" then
        return nil
    end
    local ops = assert(dispatch.protocol(t), "expected a tensor")
    assert(t.dtype, "bind an encoded tensor before computation")
    return ops
end

local function combine(a: Handlers?, b: Handlers?): Handlers?
    if a and b and not rawequal(a, b) then
        return declined
    end
    return a or b
end

local function handler(ops: Handlers, name: string, ...: any): any
    if not rawequal(ops, declined) and ops[name] then
        return ops[name](...)
    end
    return declined
end

local function convert(t: TensorLike, ops: Handlers?): Tensor
    if not ops then
        return t :: Tensor
    end
    local value = ops.dequantize(t)
    assert(typeof(value) == "Tensor" and value.dtype == t.dtype,
        "dequantize must return a native tensor of the logical dtype")
    return value
end

-- Only value-producing operations may use these helpers. Never retry errors.
local function diagnostic(name: string)
    print(`Implicit dequantization for tensor.{name}`)
end

local function unary<R, A...>(name: string, native: (Tensor, A...) -> R)
    return function(x: TensorLike, ...: A...): R
        local ops = operand(x)
        if not ops then
            return native(x :: Tensor, ...)
        end
        local result = handler(ops, name, x, ...)
        if not rawequal(result, declined) then
            return result
        end
        diagnostic(name)
        return native(convert(x, ops), ...)
    end
end

function dispatch.unary<A...>(name: string, native: (Tensor, A...) -> Tensor): (TensorLike, A...) -> TensorLike
    return unary(name, native)
end

type TensorList = {read [number]: TensorLike}
function dispatch.partition(name: string, native: (Tensor, number, number?) -> {Tensor}): (TensorLike, number, number?) -> TensorList
    return unary(name, native)
end

function dispatch.join(name: string, native: ({Tensor}, number?) -> Tensor)
    return function(inputs: TensorList, dim: number?): TensorLike
        local ops: Handlers? = nil
        for i = 1, #inputs do
            ops = combine(ops, operand(inputs[i]))
            assert(inputs[i].dtype == inputs[1].dtype, "incompatible logical dtypes")
        end
        if not ops then
            return native(inputs :: {Tensor}, dim)
        end
        local result = handler(ops, name, inputs, dim)
        if not rawequal(result, declined) then
            return result
        end
        diagnostic(name)
        local dense: {Tensor} = {}
        for i = 1, #inputs do
            dense[i] = convert(inputs[i], dispatch.protocol(inputs[i]))
        end
        return native(dense, dim)
    end
end

function dispatch.binary<A...>(name: string, native: (Tensor, Tensor, A...) -> Tensor)
    return function(x: TensorLike, y: TensorLike, ...: A...): TensorLike
        local a, b = operand(x), operand(y)
        local ops = combine(a, b)
        if not ops then
            return native(x :: Tensor, y :: Tensor, ...)
        end
        assert(x.dtype == y.dtype, "incompatible logical dtypes")
        local result = handler(ops, name, x, y, ...)
        if not rawequal(result, declined) then
            return result
        end
        diagnostic(name)
        return native(convert(x, a), convert(y, b), ...)
    end
end

function dispatch.ternary<A...>(name: string, native: (Tensor, Tensor, Tensor?, A...) -> Tensor)
    return function(x: TensorLike, y: TensorLike, z: TensorLike?, ...: A...): TensorLike
        local a, b = operand(x), operand(y)
        local c = if z ~= nil then operand(z) else nil
        local ops = combine(combine(a, b), c)
        if not ops then
            return native(x :: Tensor, y :: Tensor, z :: Tensor?, ...)
        end
        assert(x.dtype == y.dtype and (z == nil or x.dtype == z.dtype), "incompatible logical dtypes")
        local result = handler(ops, name, x, y, z, ...)
        if not rawequal(result, declined) then
            return result
        end
        diagnostic(name)
        return native(convert(x, a), convert(y, b), if z then convert(z, c) else nil, ...)
    end
end

function dispatch.index(x: TensorLike, ...: TensorSelector): TensorLike
    local selectors = { ... }
    local vector = indexing.normalize(x.shape, selectors, select("#", ...))
    local indices = if vector then selectors[vector] :: TensorLike else nil
    local a = operand(x)
    local b = if indices then operand(indices) else nil
    local ops = combine(a, b)
    if ops then
        local result = handler(ops, "index", x, ...)
        if not rawequal(result, declined) then
            return result
        end
        diagnostic("index")
    end
    if vector and indices then
        selectors[vector] = convert(indices, b)
    end
    return indexing.apply(convert(x, a), selectors)
end

function dispatch.indexSelect(x: TensorLike, dim: number, indices: TensorLike): TensorLike
    local a, b = operand(x), operand(indices)
    assert(indices.dtype == "i64" or indices.dtype == "i32", "expected integer indices")
    local ops = combine(a, b)
    if ops then
        local result = handler(ops, "indexSelect", x, dim, indices)
        if not rawequal(result, declined) then
            return result
        end
        diagnostic("indexSelect")
    end
    return convert(x, a):indexSelect(dim, convert(indices, b))
end

return table.freeze(dispatch)
