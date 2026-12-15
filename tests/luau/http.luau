local http = require("@std/http")
local task = require("@std/task")

local function run()
    local first = task.spawn(http.request, { method = "GET", url = "$URL/one" })
    local second = task.spawn(http.request, { method = "GET", url = "$URL/two" })
    local response = task.join(second)
    assert(response.status == 302 and response:header("location") == "/next")
    assert(task.join(first).status == 404)
    assert(not pcall(function() task.join(first) end))
end

return { run = run }
