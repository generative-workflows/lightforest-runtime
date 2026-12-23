local tensor = require("@lib/tensor")
local safetensors = require("@lib/safetensors")
local comfy = {}

-- Inspect only the small format markers. The caller supplies logical shapes.
function comfy.inspect(file: safetensors.File): ({[string]: string}, {[string]: boolean})
    local packed, auxiliary = {}, {}
    for _, name in file:keys() do
        local prefix = name:match("^(.*)%.comfy_quant$")
        if prefix then
            local marker = buffer.tostring(file:readBytes(name))
            local format = marker:match('"format"%s*:%s*"([^"]+)"')
            packed[prefix .. ".weight"] = format or "unknown"
            auxiliary[name] = true
            for _, suffix in { ".weight_scale", ".weight_scale_2", ".input_scale" } do
                auxiliary[prefix .. suffix] = true
            end
        end
    end
    return packed, auxiliary
end

function comfy.resolve(file: safetensors.File, name: string, shape: tensor.Shape, format: string)
    assert(format == "nvfp4", `unsupported checkpoint encoding {format}`)
    local quant = require("@lib/tensor/quant")
    local input = name:gsub("%.weight$", ".input_scale")
    return quant.nvfp4.fromParts(shape, {
        data = file:tensor(name),
        blockScale = file:tensor(name .. "_scale"),
        globalScale = file:tensor(name .. "_scale_2"),
        inputScale = file:has(input) and file:tensor(input) or nil,
    })
end

return comfy
