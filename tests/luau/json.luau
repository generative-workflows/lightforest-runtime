local json = require("@std/json")

local data = json.decode([[
    {"name":"example","description":null,"images":[],"settings":{}}
]])
local null: json.Null = json.null
assert(typeof(null) == "JsonNull" and tostring(null) == "null")
assert(data.name == "example" and data.description == null and data.missing == nil)
assert(json.isArray(data.images) and not json.isArray(data.settings))
assert(json.decode("null") == null and json.encode(null) == "null")
assert(json.encode({}) == "{}" and json.encode(json.array()) == "[]")
assert(json.encode({1, 2, 3}) == "[1,2,3]")
assert(json.encode({name = "Rob"}) == '{"name":"Rob"}')

local videos: {string} = json.array<<string>>()
local body = json.encode({
    prompt = "A forest at dusk 🌲\n\0",
    images = { "a.png", "b.png" },
    videos = videos,
    settings = {},
    seed = null,
    flags = {true, null, false},
})
local result = json.decode(body)
assert(result.prompt == "A forest at dusk 🌲\n\0" and result.seed == null)
assert(result.images[2] == "b.png" and json.isArray(result.videos))
assert(result.flags[1] and result.flags[2] == null and result.flags[3] == false)
assert(json.encode(result.settings) == "{}")

local plain = {1, 2}
assert(json.isArray(plain) and json.isArray(result.images))
table.clear(plain)
table.clear(result.images)
assert(json.encode(plain) == "{}" and json.encode(result.images) == "[]")
assert(table.isfrozen(getmetatable(data.images)))
assert(json.isArray(table.freeze(table.clone(videos))))
setmetatable(result.videos, nil)
assert(json.encode(result.videos) == "{}")
data.images.name = "Rob"
assert(not json.isArray(data.images) and json.encode(data.images) == '{"name":"Rob"}')
assert(not json.isArray(null) and not json.isArray(nil))

local function reject(value: unknown, reason: string)
    local ok, err = pcall(json.encode, value)
    assert(not ok and string.find(tostring(err), reason, 1, true), tostring(err))
end

local function invalidShape(value: unknown, reason: string)
    assert(not json.isArray(value))
    reject({input = value}, reason .. " at $.input")
end

invalidShape({[1] = "a", [3] = "c"}, "sparse array")
invalidShape({"a", name = "Rob"}, "mixed table")
invalidShape({[0] = "a"}, "invalid array index")
invalidShape({[true] = "a"}, "invalid object key")
invalidShape({["\xff"] = 1}, "invalid UTF-8")
reject(nil, "nil at $")
reject("\xff", "invalid UTF-8 at $")
reject({input = buffer.create(1)}, "unsupported type buffer at $.input")
reject({["a.b"] = {function() end}}, 'unsupported type function at $["a.b"][1]')
reject({settings = {strength = math.huge}}, "non-finite number at $.settings.strength")
reject(-math.huge, "non-finite number")
reject(0/0, "non-finite number")
assert(not pcall(json.decode, '"\xff"'))
local numericSource: any = 42
assert(not pcall(json.decode, numericSource))
local ok, err = pcall(json.decode, '{\n"key": }')
assert(not ok and string.find(tostring(err), "line 2 column", 1, true))

assert(json.encode(42) == "42" and json.encode(1.25) == "1.25")
assert(json.encode(9007199254740991) == "9007199254740991")
assert(json.decode("9007199254740993") == 9007199254740992)
local child = {1}
assert(json.encode({child, child}) == "[[1],[1]]")
local cycle: any = {children = {{}, {}}}
cycle.children[2].parent = cycle
reject(cycle, "cyclic reference at $.children[2].parent")

local deep = string.rep("[", 127) .. "0" .. string.rep("]", 127)
local nested = json.decode(deep)
assert(json.encode(nested) == deep)
assert(not pcall(json.decode, "[" .. deep .. "]"))
reject({nested}, "nesting limit")
local objects = string.rep('{"a":', 127) .. "null" .. string.rep("}", 127)
assert(json.encode(json.decode(objects)) == objects)
