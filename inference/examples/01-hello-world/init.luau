local tensor = require("@inference/tensor")

local function main()
    local x = tensor.fromTable({1, 2, 3}, "f32", "cpu")
    print(`Hello, world! Tensor shape = {x.shape[1]}`)
end

return { main = main }
