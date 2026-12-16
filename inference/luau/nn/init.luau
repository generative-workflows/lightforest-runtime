local modules = require("@lib/nn/module")
local nn = {
    parameter = modules.parameter,
    module = modules.module,
    bind = modules.bind,
    parameters = modules.parameters,
}
export type Parameter = modules.Parameter
export type Options = modules.Options
export type Weights = modules.Weights
local tensor = require("@lib/tensor")

function nn.linear(inFeatures: number, outFeatures: number)
    return nn.module({
        weight = nn.parameter({ outFeatures, inFeatures }),
    }, function(self, x: tensor.TensorLike)
        return tensor.linear(x, self.weight :: tensor.TensorLike)
    end)
end

function nn.rmsNorm(dim: number, eps: number?)
    return nn.module({
        weight = nn.parameter({ dim }),
    }, function(self, x: tensor.TensorLike)
        return tensor.rmsNorm(x, self.weight :: tensor.TensorLike, eps or 1e-6)
    end)
end

return nn
