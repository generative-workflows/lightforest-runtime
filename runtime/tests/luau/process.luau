local process = require("@std/process")
local task = require("@std/task")
local io = require("@std/io")

-- Importing the library does not allow running commands during initialization.
local ok, err = pcall(function() process.run({"echo"}) end)
assert(not ok and string.find(tostring(err), "unavailable during initialization", 1, true))

local function capture()
    local payload = "hello\0\xff"
    local literal = "a b; $HOME *"
    local result = process.run({"sh", "-c", [[
        test "$PWD" = "/" && test -n "$PATH" || exit 2
        printf '%s' "$1"
        cat
        printf '%s' "$SETTING" >&2
        exit 7
    ]], "test", literal}, {
        cwd = "/",
        env = { SETTING = "value" },
        stdin = buffer.fromstring(payload),
    })
    assert(not result.ok and result.exitCode == 7 and not result.timedOut)
    assert(result.stdout == literal .. payload and result.stderr == "value")
    assert(process.run({"cat"}).stdout == "")
    local input = buffer.fromstring(payload)
    local pending = task.spawn(function() return process.run({"cat"}, {stdin = input}) end)
    buffer.fill(input, 0, 0)
    assert(task.join(pending).stdout == payload)
end

local function duplex()
    local payload = string.rep("a", 1024 * 1024)
    local result = process.run({"sh", "-c", "head -c 1048576 /dev/zero >&2; cat"}, {
        stdin = payload,
        timeout = 10,
    })
    assert(result.ok and result.stdout == payload and #result.stderr == #payload)
end

local function interactive()
    local child = process.spawn({"cat"})
    local stdin: io.WriteStream = child.stdin
    local stdout: io.ReadStream = child.stdout
    assert(stdin == child.stdin and stdout == child.stdout)
    assert(typeof(child) == "Child" and typeof(stdout) == "ReadStream" and typeof(stdin) == "WriteStream")
    local waiting = task.spawn(function() return child:wait() end)
    local first = task.spawn(function() return stdout:readLine() end)
    assert(not pcall(function() child.stdout:read(1) end))
    stdin:write("hello\r\n\n")
    assert(task.join(first) == "hello")
    assert(stdout:readLine() == "")
    stdin:write(buffer.fromstring("\x00\xffxyz"))
    assert(buffer.len(stdout:readExactly(0)) == 0)
    assert(buffer.tostring(stdout:readExactly(2)) == "\x00\xff")
    assert(buffer.tostring(assert(stdout:read(1))) == "x")
    stdin:close()
    stdin:close()
    assert(not pcall(function() stdin:write("more") end))
    assert(task.join(waiting).ok)
    assert(child:wait().exitCode == 0 and child:kill().ok)
    assert(stdout:readLine() == "yz")
    assert(stdout:readLine() == nil and stdout:read(16) == nil and child.stderr:readLine() == nil)
    assert(not pcall(function() stdout:readExactly(1) end))
end

local function afterExit()
    local child = process.spawn({"sh", "-c", [[printf '%s' "$VALUE"; printf 'error\n' >&2; exit 41]]}, {
        env = { VALUE = "text" },
    })
    local status = child:wait()
    assert(status.exitCode == 41 and not status.ok)
    assert(child.stderr:readLine() == "error")
    assert(child.stdout:readLine() == "text")
end

local function kill()
    local child = process.spawn({"sleep", "30"})
    local cancelled = task.spawn(function() child:wait() end)
    task.cancel(cancelled)
    local waiting = task.spawn(function() return child:wait() end)
    local writing = task.spawn(function() child.stdin:write(string.rep("x", 4 * 1024 * 1024)) end)
    assert(not pcall(function() child.stdin:write("overlap") end))
    task.cancel(writing)
    local status = child:kill()
    assert(not status.ok and status.exitCode == nil)
    assert(not task.join(waiting).ok and not child:wait().ok and not child:kill().ok)
    assert(child.stdout:readLine() == nil)
end

local function cancelWait()
    local child = process.spawn({"cat"})
    local pending = task.spawn(function() child:wait() end)
    task.cancel(pending)
    child.stdin:write("still alive\n")
    child.stdin:close()
    assert(child.stdout:readLine() == "still alive")
    assert(child:wait().ok)
end

local function timeout()
    local result = process.run({"sleep", "30"}, {timeout = 0.05})
    assert(result.timedOut and not result.ok)
end

local function errors()
    assert(not pcall(function() process.run({"./nonexistent-binary"}) end))
    assert(not pcall(function() process.spawn({"./nonexistent-binary"}) end))
    assert(not pcall(function() process.run({}) end))
    assert(not pcall(function() process.run({"echo", 3} :: any) end))
    assert(not pcall(function() process.run({ [1] = "echo", [3] = "hole" } :: any) end))
    assert(not pcall(function() process.run({"echo"}, {timeout = -1}) end))
    assert(not pcall(function() process.run({"echo"}, {env = { ["BAD=KEY"] = "value" }}) end))
    local child = process.spawn({"cat"})
    assert(not pcall(function() child.stdout:read(-1) end))
    assert(not pcall(function() child.stdout:readExactly(1.25) end))
    assert(not pcall(function() child.stdin:write(1 :: any) end))
    child.stdin:close()
    assert(child:wait().ok)
end

return {
    capture = capture,
    duplex = duplex,
    interactive = interactive,
    afterExit = afterExit,
    kill = kill,
    cancelWait = cancelWait,
    timeout = timeout,
    errors = errors,
}
