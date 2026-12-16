local tensor = require("@inference/tensor")
local x = tensor.fromTable({1, 2, 3, 4, 5, 6}, "f32", "cpu"):reshape({2, 3})
local conversions = 0
local function decode(t: { read value: tensor.Tensor }): tensor.Tensor
    conversions += 1
    return t.value
end

local function custom<T>(value: tensor.Tensor, ops: T)
    return setmetatable({
        shape = value.shape, device = value.device, dtype = value.dtype, value = value,
    }, { __tensor = ops, __index = tensor, __add = tensor.add, __sub = tensor.sub })
end

-- A protocol with just one method can participate in ordinary computation.
local minimal: tensor.Protocol<{ read value: tensor.Tensor }> = { dequantize = decode }
local a = custom(x, minimal)
tensor.prefetch({a})
assert(conversions == 0)
assert(tensor.gelu(a).shape[1] == 2 and conversions == 1)
assert(a:slice(2, 2, 3).shape[2] == 2)
assert(a:select(1, 2).shape[1] == 3)
assert(a:transpose(1, 2).shape[1] == 3)
assert(a:reshape({6}).shape[1] == 6)
assert(a:clone().shape[1] == 2)
assert((x + a).dtype == "f32" and (a + x).dtype == "f32")
assert((a - a).dtype == "f32")
local indices = custom(tensor.fromTable({2}, "i64", "cpu"), minimal)
assert(tensor.indexSelect(x, 1, indices).shape[1] == 1)
assert(x:indexSelect(1, indices).shape[1] == 1)
assert(x[{indices, tensor.all}].shape[1] == 1)

local calls = 0
local ops: {[string]: (...any) -> any} = {
    dequantize = decode,
    linear = function(input, w, bias)
        calls += 1
        if type(input) == "table" or type(bias) == "table" then
            return tensor.NotImplemented
        end
        return input
    end,
    gelu = function() error("handler failure") end,
    matmul = function(left, right) return right end,
    sub = function(left, right) return left end,
}
local b = custom(x, ops)
local bias = custom(tensor.zeros({2}, "f32", "cpu"), ops)
conversions = 0
assert(rawequal(tensor.matmul(x, b), b) and rawequal(tensor.matmul(b, x), x))
assert(rawequal(x - b, x) and rawequal(b - x, b))
assert(rawequal(tensor.linear(x, b), x) and calls == 1)
local ok, message = pcall(function() tensor.gelu(b) end)
assert(not ok and string.find(tostring(message), "handler failure") and conversions == 0)

-- Same protocol across multiple operands is offered the call exactly once.
assert(tensor.linear(b, b, bias).shape[2] == 2)
assert(calls == 2 and conversions == 3)
-- Mixed protocols bypass the handler, including a conflict on the last argument.
assert(tensor.linear(a, b, bias).shape[2] == 2)
assert(tensor.linear(x, b, custom(bias.value, minimal)).shape[2] == 2)
assert(calls == 2 and conversions == 8)
ops.gelu = function() return nil end
assert(tensor.gelu(b) == nil)
ops.gelu = function() return false end
assert((tensor.gelu(b) :: unknown) == false)
ops.gelu = function() return {} end
assert(type(tensor.gelu(b)) == "table" and conversions == 8)
ops.gelu = function() return tensor.NotImplemented end
assert(tensor.gelu(b).shape[1] == 2 and conversions == 9)
assert(not pcall(tensor.matmul, b, tensor.cast(x, "f16")))
assert(conversions == 9)

ops.stack = function(inputs, dim)
    assert(inputs[1] == b and inputs[2] == x and dim == 1)
    return b
end
assert(rawequal(tensor.stack({b, x}, 1), b) and conversions == 9)
assert(tensor.stack({a, b}).shape[1] == 2 and conversions == 11)
assert(tensor.cat({x, a}, 2).shape[2] == 6 and conversions == 12)
assert(#tensor.split(a, 1) == 2 and conversions == 13)
assert(tensor.sum(a, 1).shape[1] == 3 and conversions == 14)

-- A custom representation can be just a table with a shared operation table.
local bare = setmetatable({ dtype = "f32" :: tensor.DType }, {
    __tensor = { dequantize = function() return x end },
})
assert(tensor.slice(bare :: tensor.TensorLike, 1, 1, 1).shape[1] == 1)
local specialized = {
    bind = function(t, dtype)
        assert(t.dtype == nil and dtype == "f32")
        return bare
    end,
    storages = function() return {x} end,
}
local source = setmetatable({}, { __tensor = specialized }) :: tensor.TensorLike
assert(rawequal(tensor.bind(source, "f32"), bare))
assert(not pcall(function() tensor.gelu(source) end))
tensor.prefetch({source})
