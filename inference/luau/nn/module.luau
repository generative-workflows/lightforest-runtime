local tensor = require("@lib/tensor")
local dispatch = require("@lib/tensor/dispatch")
local nn = {}
local parameter = {}
export type Options = { dtype: tensor.DType? }
export type Parameter = { shape: tensor.Shape, dtype: tensor.DType? }
export type Weights = { resolve: (any, string, tensor.Shape) -> tensor.TensorLike }

function nn.parameter(shape: tensor.Shape, dtype: tensor.DType?): Parameter
    return setmetatable({ shape = shape, dtype = dtype }, parameter)
end

function nn.module<T, A..., R...>(fields: T, forward: (T, A...) -> R...)
    return setmetatable(fields, { __call = forward })
end

local function bind(value: any, path: string, weights: Weights, options: Options): any
    if type(value) ~= "table" or dispatch.protocol(value) then
        return value
    end
    if getmetatable(value) == parameter then
        local spec: Parameter = value
        local source = weights:resolve(path, spec.shape)
        local dtype: tensor.DType? = spec.dtype or options.dtype or source.dtype
        assert(dtype, "missing logical dtype")
        return tensor.bind(source, dtype)
    end
    local result = {}
    for key, child in pairs(value) do
        local name = if path == "" then tostring(key) else `{path}.{key}`
        result[key] = bind(child, name, weights, options)
    end
    return setmetatable(result, getmetatable(value))
end

function nn.bind<T>(module: T, weights: Weights, options: Options?): T
    return bind(module, "", weights, options or {})
end

local function collect(value: any, parameters: {tensor.TensorLike})
    if typeof(value) == "Tensor" or dispatch.protocol(value) then
        table.insert(parameters, value)
        return
    end
    if type(value) ~= "table" then
        return
    end
    for _, child in pairs(value) do
        collect(child, parameters)
    end
end

function nn.parameters(module: unknown): {tensor.TensorLike}
    local parameters = {}
    collect(module, parameters)
    return parameters
end

return nn
