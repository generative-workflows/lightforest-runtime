local http = require("@std/http")

local function run()
    local first = http.requestAsync({ method = "GET", url = "$URL/one" })
    local second = http.requestAsync({ method = "GET", url = "$URL/two" })
    local response = second:wait()
    assert(response.status == 302 and response:header("location") == "/next")
    assert(first:wait().status == 404)
    assert(not pcall(function() first:wait() end))
end

return { run = run }
