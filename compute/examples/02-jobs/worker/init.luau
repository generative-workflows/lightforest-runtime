local safetensors = require("@compute/safetensors")

local function init(config: { weights: NativeFile })
    local weights = safetensors.map(config.weights, "cpu")
    return function(input: { name: string })
        local tensor = weights:tensor(input.name)
        return {
            shape = tensor.shape,
            dtype = tensor.dtype,
            data = weights:readBytes(input.name),
        }
    end
end

return {
    name = "Inspect a checkpoint tensor",
    input = {
        type = "object",
        properties = { name = { type = "string" } },
        required = { "name" },
    },
    init = init,
}
