local tensor = require("@std/tensor")
local kernels = require("@std/tensor/kernels/nvfp4")

export type Parts = kernels.Parts
export type Weight = {
    read [number | {read [number]: tensor.Selector}]: tensor.TensorLike,
    shape: tensor.Shape,
    physicalShape: tensor.Shape,
    parts: Parts,
    device: tensor.Device,
    dtype: tensor.DType?,
    transposed: boolean?,
}
local nvfp4 = {}
local ops = {}
local mt = {
    __tensor = ops,
    __index = tensor.__index,
    __newindex = function(t, key, value)
        assert(type(key) == "string", "indexed assignment is unsupported")
        rawset(t, key, value)
    end,
    __add = tensor.add,
    __sub = tensor.sub,
    __mul = tensor.mul,
    __div = tensor.div,
}

export type NVFP4 = setmetatable<Weight, typeof(mt)>

function nvfp4.fromParts(shape: tensor.Shape, parts: Parts): NVFP4
    kernels.validate(shape, parts)
    return setmetatable({
        shape = shape,
        physicalShape = shape,
        parts = parts,
        device = parts.data.device,
    }, mt)
end

function ops.storages(w: Weight): {tensor.Tensor}
    local p = w.parts
    local handles = { p.data, p.blockScale, p.globalScale }
    if p.inputScale then table.insert(handles, p.inputScale) end
    return handles
end

function ops.transpose(w: Weight, a: number, b: number): Weight
    assert((a == 1 or a == 2) and (b == 1 or b == 2), "dimension out of range")
    if a == b then
        return w
    end
    local result = table.clone(w)
    result.shape = { w.shape[2], w.shape[1] }
    result.transposed = not w.transposed
    return result
end

function ops.dequantize(w: Weight): tensor.Tensor
    local result = kernels.dequantize(w.parts, w.physicalShape, assert(w.dtype))
    return if w.transposed then result:transpose(1, 2) else result
end

local linear = kernels.linear
if linear then
    function ops.linear(x: tensor.TensorLike, w: tensor.TensorLike, bias: tensor.TensorLike?): tensor.Tensor | typeof(tensor.NotImplemented)
        if getmetatable(w) ~= mt or (w :: Weight).transposed
            or type(x) == "table" or type(bias) == "table" then
            return tensor.NotImplemented
        end
        local weight = w :: Weight
        return linear(x :: tensor.Tensor, weight.parts, weight.shape, bias :: tensor.Tensor?, assert(weight.dtype))
    end
end

return nvfp4
