local file = require("@std/file")
local task = require("@std/task")

local function read(f: file.File)
    assert(typeof(f) == "File" and table.isfrozen(file) and type(file.open) == "function")
    assert(f:len() == 8)
    assert(buffer.tostring(f:read()) == "abcdefgh")
    assert(buffer.tostring(f:read(0, 1)) == "a")
    assert(buffer.tostring(f:read(nil, 3)) == "abc")
    assert(buffer.tostring(f:read(6)) == "gh")
    assert(buffer.len(f:read(8)) == 0 and buffer.len(f:read(8, 0)) == 0)

    local a = task.spawn(function() return f:read(1, 3) end)
    local b = task.spawn(function() return f:read(4, 3) end)
    assert(buffer.tostring(task.join(b)) == "efg")
    assert(buffer.tostring(task.join(a)) == "bcd")
end

local function write(f: file.File)
    f:write("hello")
end

local function invalid(f: file.File)
    for _, n in {-1, 0.5, 0 / 0, math.huge, 2 ^ 53} do
        assert(not pcall(function() f:read(n, 1) end))
        assert(not pcall(function() f:read(0, n) end))
    end
    assert(not pcall(function() f:read("1" :: any, 1) end))
    assert(not pcall(function() f:read(7, 2) end))
    assert(not pcall(function() f:read(9, 0) end))
    assert(not pcall(function() f:read(9) end))
    assert(buffer.tostring(f:read(7, 1)) == "h")
end

local function large(f: file.File)
    assert(f:len() == 2 ^ 32 + 1)
    local ok, err = pcall(function() return f:read() end)
    assert(not ok and string.find(tostring(err), "buffer size limit", 1, true))
    assert(buffer.readu8(f:read(2 ^ 32), 0) == 0)
end

local function ioFailure(f: file.File)
    assert(f:len() == 4)
    assert(not pcall(function() f:read(0, 1) end))
end

local function cancel(f: file.File)
    local started, finished = false, false
    local pending = task.spawn(function()
        started = true
        f:read()
        finished = true
    end)
    assert(started and not finished)
    task.cancel(pending)
    assert(not pcall(task.join, pending))
    assert(not finished)
end

return { read = read, write = write, invalid = invalid, large = large, ioFailure = ioFailure, cancel = cancel }
