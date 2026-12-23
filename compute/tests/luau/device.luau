local checkpoint = require("@compute/checkpoint")
local cuda = require("@compute/cuda")
local device = require("@compute/device")
local nn = require("@compute/nn")
local safetensors = require("@compute/safetensors")
local tensor = require("@compute/tensor")

local cpu: device.Device = device.new("cpu")
assert(typeof(cpu) == "Device" and tostring(cpu) == "cpu")
assert(cpu.type == "cpu" and cpu.index == nil and cpu.name == "CPU")
assert(device.isAvailable("cpu") and device.count("cpu") == 1)
assert(cpu == device.current("cpu"))
assert(not pcall(function() (cpu :: any).index = 1 end))

local x = tensor.fromTable({1, 2}, "f32", cpu)
assert(x.device == cpu)
assert(rawequal(x:to("cpu"), x) and rawequal(x:cpu(), x))
assert(x:to(cpu, "bf16").dtype == "bf16" and x.dtype == "f32")
assert(not pcall(function() cuda.synchronize(cpu) end))
assert(not pcall(function() cuda.getDeviceProperties("cpu") end))
assert(not pcall(function() device.new("cpu", 0) end))
assert(not pcall(function() device.new("cuda:0", 0) end))
assert(not pcall(function() device.new("cuda", 0.5) end))
for _, name in {"unknown", "cuda:", "cuda:-1", "cuda:0.5", "cuda:256"} do
    assert(not pcall(function() x:to(name) end))
end

local count = device.count("cuda")
local devices = device.list()
assert(#devices == count + 1 and devices[1] == cpu)
assert(device.isAvailable("cuda") == (count > 0))
assert(not pcall(function() x:cuda(count) end))
assert(not pcall(function() tensor.zeros({2}, "f32", `cuda:{count}`) end))
assert(not pcall(function() safetensors.map("/fixtures/tiny.safetensors", `cuda:{count}`) end))

if count == 0 then
    assert(not pcall(function() device.current("cuda") end))
    assert(not pcall(function() x:cuda() end))
    assert(not pcall(function() cuda.synchronize() end))
    assert(not pcall(function() cuda.getDeviceProperties() end))
    return
end

assert(not pcall(function() x:cuda():toBuffer() end))
assert(buffer.readf32(x:cuda():cpu():toBuffer(), 4) == 2)

for i = 0, count - 1 do
    local d = devices[i + 2]
    assert(d.type == "cuda" and d.index == i)
    assert(d == device.new("cuda", i) and d == device.new(`cuda:{i}`))
    assert(tostring(d) == `cuda:{i}`)
end

local gpu = device.current("cuda")
assert(gpu == device.new("cuda") and gpu ~= cpu)
local props = cuda.getDeviceProperties(gpu)
assert(props.name == gpu.name and props.name == cuda.getDeviceProperties().name)
assert(props.totalMemory > 0 and props.multiProcessorCount > 0)
assert(props.major > 0 and props.minor >= 0)
local y = x:cuda()
assert((y + y):reshape({1, 2}).device == gpu)
local ok, message = pcall(function() return y:cpu() + y end)
assert(not ok and string.find(tostring(message), "device"))
assert(y.device == gpu and x.device == cpu)
assert(rawequal(y:to(gpu), y))
assert(y:cpu().device == cpu and x:cuda(0).device == devices[2])
assert(x:to(gpu, "bf16").dtype == "bf16")
assert(tensor.cast(y, "f16").device == gpu)
assert(tensor.arange(0, 2, 1, "f32", "cuda").device == gpu)
assert(tensor.ones({2}, "f32", gpu).device == gpu)
assert(tensor.zerosLike(y).device == gpu)
assert(tensor.indexSelect(y, 1, tensor.fromTable({2, 1}, "i64", gpu)).device == gpu)

local file = safetensors.map("/fixtures/tiny.safetensors", gpu)
local weight = file:tensor("norm.weight")
assert(weight.device == gpu)
assert(tensor.mul(weight, y).device == gpu)
local model = nn.bind({norm = nn.rmsNorm(2)}, checkpoint.open(file), {dtype = "bf16"})
local parameter = nn.parameters(model)[1]
assert(parameter.device == gpu and parameter.dtype == "bf16")
assert(model.norm(y:to(gpu, "bf16")).device == gpu)
cuda.synchronize()
cuda.synchronize(gpu)
