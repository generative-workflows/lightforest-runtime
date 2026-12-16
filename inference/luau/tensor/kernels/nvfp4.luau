local tensor = require("@lib/tensor/dispatch")

export type Parts = {
    data: Tensor,
    blockScale: Tensor,
    globalScale: Tensor,
    inputScale: Tensor?,
}

type Native = {
    validate: (tensor.Shape, Parts) -> (),
    dequantize: (Parts, tensor.Shape, tensor.DType) -> Tensor,
    linear: ((Tensor, Parts, tensor.Shape, Tensor?, tensor.DType) -> Tensor)?,
}

local native: Native = ...
local nvfp4 = { linear = nil :: typeof(native.linear) }

--[[ Checks the packed data and scales against the logical matrix shape. Raises an error on mismatch. ]]
function nvfp4.validate(shape: tensor.Shape, parts: Parts): ()
    native.validate(shape, parts)
end

--[[ Decodes a packed matrix into a dense tensor of the requested floating-point type. ]]
function nvfp4.dequantize(parts: Parts, shape: tensor.Shape, dtype: tensor.DType): Tensor
    return native.dequantize(parts, shape, dtype)
end

local linear = native.linear
if linear then
    --[[ Applies a packed weight matrix and optional bias when the runtime provides this kernel. ]]
    function nvfp4.linear(x: Tensor, parts: Parts, shape: tensor.Shape, bias: Tensor?, dtype: tensor.DType): Tensor
        return linear(x, parts, shape, bias, dtype)
    end
end

return table.freeze(nvfp4)
