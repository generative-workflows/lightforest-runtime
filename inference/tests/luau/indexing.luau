local tensor = require("@inference/tensor")
local all, span = tensor.all, tensor.span
local x = tensor.zeros({5, 8}, "f32", "cpu")
local indices = tensor.fromTable({5, -1, 1}, "i64", "cpu")

local function check(t: tensor.TensorLike, expected: tensor.Shape)
    assert(#t.shape == #expected)
    for i, size in expected do
        assert(t.shape[i] == size)
    end
end

check(x[3], {8})
check(x[{all, 3}], {5})
check(x[{span(2, 5), all}], {4, 8})
check(x[{all, span(2, 8, 2)}], {5, 4})
check(x[{all, span(3)}], {5, 6})
check(x[{all, span(nil, 5)}], {5, 5})
check(x[{all, -1}], {5})
check(x[{tensor.ellipsis, 1}], {5})
check(x[{indices, all}], {3, 8})
check(x[{indices, span(2, 8, 2)}], {3, 4})
check(x[{indices, -1}], {3})
-- Use the selected value as an index to distinguish the first and last rows.
local positions = tensor.fromTable({0, 1}, "i32", "cpu"):reshape({2, 1})
check(x[{positions[-1], all}], {1, 8})
assert(not pcall(function() return x[{positions[1], all}] end))
check(x[-5], {8})
check(x[{1, -1}], {})
check(x[{span(-4, -1, 2), -2}], {2})
check(x[{1, tensor.ellipsis, 2}], {})
check(tensor.index(x, all, span(2, -1)), {5, 7})
assert(x[{all, 3}].strides[1] == 8)
assert(x[{all, span(2, 8, 2)}].strides[2] == 2)
assert(x[1]:reshape({2, 4}).shape[2] == 4)
local y = tensor.zeros({2, 3, 4, 5}, "f32", "cpu")
check(y[{1, tensor.ellipsis, -5}], {3, 4})
check(y[{1, tensor.ellipsis, span(-3)}], {3, 4, 3})
check(y[{1, 3, -4, -5}], {})
check(y[{1, tensor.fromTable({1, -1, 2}, "i32", "cpu"), all, 1}], {3, 4})

assert(not pcall(function() return x[0] end))
assert(not pcall(function() return x[-6] end))
assert(not pcall(function() return x[1.5] end))
assert(not pcall(function() return x[{all, 9}] end))
assert(not pcall(function() return x[{all, span(0, 2)}] end))
assert(not pcall(function() return x[{all, span(4, 2)}] end))
assert(not pcall(function() return x[{span(1, 4, 0)}] end))
assert(not pcall(function() return x[{all, all, 1}] end))
assert(not pcall(function() return x[{tensor.ellipsis, tensor.ellipsis}] end))
assert(not pcall(function() return x[{indices, indices}] end))
assert(not pcall(function() return x[{x, all}] end))
assert(not pcall(function() return x[{tensor.fromTable({-6}, "i32", "cpu")}] end))
assert(not pcall(function() return x[{tensor.fromTable({1, 0, -1}, "i32", "cpu")}] end))
assert(not pcall(function() x[1] = x end))

local calls, conversions = 0, 0
local ops = {
    dequantize = function()
        conversions += 1
        return x
    end,
    index = function(_: tensor.TensorLike, first: tensor.Selector, last: tensor.Selector?): tensor.Tensor | typeof(tensor.NotImplemented)
        calls += 1
        if first == all and last == -1 then
            return x[{all, -1}]
        end
        return tensor.NotImplemented
    end,
}
local custom = setmetatable({shape = x.shape, device = x.device, dtype = x.dtype}, {
    __tensor = ops, __index = tensor.__index,
})
check(custom[{all, -1}], {5})
check(tensor.index(custom, all, -1), {5})
assert(calls == 2 and conversions == 0)
check(tensor.index(custom, 1), {8})
assert(calls == 3 and conversions == 1)
assert(not pcall(function() return tensor.index(custom, 0) end))
assert(calls == 3 and conversions == 1)
