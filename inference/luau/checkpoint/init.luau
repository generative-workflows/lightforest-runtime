local tensor = require("@lib/tensor")
local safetensors = require("@lib/safetensors")
local comfy = require("@lib/checkpoint/comfy")
local checkpoint = {}
local weights = {}
type State = {
    file: safetensors.File,
    packed: {[string]: string},
    auxiliary: {[string]: boolean},
}
export type Weights = setmetatable<State, { __index: typeof(weights) }>

function checkpoint.open(file: safetensors.File): Weights
    local packed, auxiliary = comfy.inspect(file)
    return setmetatable({ file = file, packed = packed, auxiliary = auxiliary }, { __index = weights })
end

function weights.keys(self: Weights): {string}
    local names = {}
    for _, name in self.file:keys() do
        if not self.auxiliary[name] then
            table.insert(names, name)
        end
    end
    return names
end

function weights.has(self: Weights, name: string): boolean
    return not self.auxiliary[name] and self.file:has(name)
end

function weights.shape(self: Weights, name: string): tensor.Shape?
    if not self:has(name) or self.packed[name] then
        return nil
    end
    return self.file:tensor(name).shape
end

function weights.resolve(self: Weights, name: string, expected: tensor.Shape): tensor.TensorLike
    assert(self:has(name), `unknown parameter {name}`)
    if self.packed[name] then
        return comfy.resolve(self.file, name, expected, self.packed[name])
    end
    local value = self.file:tensor(name)
    local shape = value.shape
    assert(#shape == #expected, `invalid rank for {name}`)
    for i, size in expected do
        assert(size == shape[i], `invalid shape for {name}`)
    end
    return value
end

return checkpoint
