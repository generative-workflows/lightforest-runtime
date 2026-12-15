-- Exercise dynamic resolution from the module source root.
local load = require
local helper = load("./helper")
local safetensors = require("@std/safetensors")
local path = "/fixtures/tiny.safetensors"

local function disabled()
    assert(not pcall(safetensors.map, path, "cpu"))
    assert(not pcall(safetensors.map, "tiny.safetensors", "cpu"))
end

disabled()

return {
    disabled = disabled,
    mounted = function()
        assert(load("./nested")() == helper)
        local ok, err = pcall(load, "./nested/child")
        assert(not ok and string.find(tostring(err), "invalid module path: ../helper", 1, true))
        assert(not pcall(require, "fixtures.helper"))
        assert(not pcall(require, "std.tensor"))
        assert(not pcall(require, "@std/../fixtures/helper"))
        assert(not pcall(require, "../transformer"))
        assert(not pcall(require, "/fixtures/helper"))
        assert(safetensors.map(path, "cpu"))
    end,
}
