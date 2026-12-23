local devices = require("@compute/device")
local tensor = require("@compute/tensor")

local function value(x: tensor.TensorLike, index: number): number
    assert(typeof(x) == "Tensor")
    return buffer.readf32(x:cpu():toBuffer(), 4 * (index - 1))
end

for _, device in devices.list() do
    local pixels = tensor.fromTable({1, 2, 3, 4, 5, 6}, "f32", device):reshape({1, 1, 2, 3})
    local kernel = tensor.ones({1, 1, 2, 2}, "f32", device)
    local bias = tensor.fromTable({2}, "f32", device)
    local sums = tensor.conv2d(pixels, kernel, bias)
    assert(sums.shape[4] == 2 and value(sums, 2) == 18)
    local padded = tensor.conv2d(pixels, kernel, nil, { stride = 2, padding = {0, 1} })
    assert(value(padded, 1) == 5)
    assert(not pcall(function() tensor.conv2d(pixels, kernel, nil, { groups = 0 }) end))
    local normalized = tensor.batchNorm(sums, bias, tensor.fromTable({4}, "f32", device), bias, bias, 0)
    assert(value(normalized, 1) == 14)

    local small = tensor.fromTable({1, 2, 3, 4}, "f32", device):reshape({1, 1, 2, 2})
    local resized = tensor.interpolate(small, {3, 3}, "bilinear")
    assert(value(resized, 5) == 2.5)
    local nearest = tensor.interpolate(small, {4, 4})
    assert(value(nearest, 3) == 2)
    local grid = tensor.fromTable({0, 0, 2, 2}, "f32", device):reshape({1, 1, 2, 2})
    local sampled = tensor.gridSample(small, grid)
    assert(value(sampled, 1) == 2.5)
    assert(value(sampled, 2) == 0)
    local border = tensor.gridSample(small, grid, "nearest", "border", true)
    assert(value(border, 2) == 4)
    assert(not pcall(function() tensor.interpolate(small, {0, 1}) end))
    assert(not pcall(function() tensor.gridSample(small, small:flatten()) end))
end
