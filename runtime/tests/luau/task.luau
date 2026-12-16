local task = require("@std/task")

assert(not pcall(task.spawn, function() end))

local function run()
    assert(coroutine.running() ~= nil and coroutine.isyieldable())
    local started = false
    local child = task.spawn(function(n: number)
        started = true
        return n + 1, nil, "done"
    end, 41)
    assert(started)
    local n, empty, label = task.join(child)
    assert(n == 42 and empty == nil and label == "done")

    local suspended: thread? = nil
    local manual = task.spawn(function()
        suspended = coroutine.running()
        coroutine.yield()
        return "resumed"
    end)
    assert(coroutine.resume(assert(suspended)))
    assert(task.join(manual) == "resumed")

    local failed = task.spawn(function()
        error("child failure")
    end)
    local ok, err = pcall(task.join, failed)
    assert(not ok and string.find(tostring(err), "child failure", 1, true))
end

return { run = run }
