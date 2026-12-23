local file = require("@std/file")
local jobs = require("@compute/jobs")

local function main()
    local weights = file.open("/models/tiny.safetensors")
    local job = jobs.submit("inspect", {
        config = { weights = weights },
        input = { name = "norm.weight" },
    })
    weights:close()

    local result = job:await()
    print(jobs.discover().inspect.name, result.dtype, result.shape[1], buffer.len(result.data))
end

return { main = main }
