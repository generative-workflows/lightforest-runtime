local tensor = require("@std/tensor/dispatch")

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
return native
