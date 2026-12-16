local nn = require("@inference/nn")
local tensor = require("@inference/tensor")
local checkpoint = require("@inference/checkpoint")
local safetensors = require("@inference/safetensors")

local function block()
    local fields = {
        norm1 = nn.rmsNorm(2),
        q = nn.linear(2, 2),
        k = nn.linear(2, 2),
        v = nn.linear(2, 2),
        proj = nn.linear(2, 2),
        norm2 = nn.rmsNorm(2),
        up = nn.linear(2, 2),
        down = nn.linear(2, 2),
    }
    return nn.module(fields, function(self: typeof(fields), x: tensor.TensorLike)
        local h = self.norm1(x)
        local function heads(t: tensor.TensorLike)
            return tensor.transpose(tensor.reshape(t, {1, 2, 1, 2}), 2, 3)
        end
        h = tensor.scaled_dot_product_attention(heads(self.q(h)), heads(self.k(h)), heads(self.v(h)))
        x = tensor.add(x, self.proj(tensor.reshape(tensor.transpose(h, 2, 3), {1, 2, 2})))
        return tensor.add(x, self.down(tensor.gelu(self.up(self.norm2(x)))))
    end)
end

local layers = { blocks = { block() }, norm = nn.rmsNorm(2) }
local model = nn.module(layers, function(self: typeof(layers), x: tensor.TensorLike)
    return self.norm(self.blocks[1](x))
end)
local file = safetensors.map("/fixtures/tiny.safetensors", "cpu")
assert(typeof(file) == "Weights")
assert(file:metadata().model == "tiny")
assert(buffer.len(file:readBytes("norm.weight")) == 8)
local weights = checkpoint.open(file)
assert(weights:has("norm.weight") and assert(weights:shape("norm.weight"))[1] == 2)
assert(not pcall(function() weights:resolve("norm.weight", {3}) end))
local bound = nn.bind(model, weights, { dtype = "f32" })
local params = nn.parameters(bound)
assert(#params == 9)
local x = tensor.fromTable({1, 2, 3, 4}, "f32", "cpu"):reshape({1, 2, 2})
assert(bound(x).shape[3] == 2)
tensor.prefetch(params)
assert(bound(x).dtype == "f32")
