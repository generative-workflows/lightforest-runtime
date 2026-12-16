export type Options = {
    cwd: string?,
    env: {[string]: string}?,
}

export type RunOptions = Options & {
    stdin: (string | buffer)?,
    timeout: number?,
}

export type Status = ProcessStatus
export type Result = Status & {
    stdout: string,
    stderr: string,
    timedOut: boolean,
}

export type Child = NativeChild

type Native = {
    run: ({string}, RunOptions) -> Result,
    spawn: ({string}, Options) -> Child,
}

local native: Native = ...
local process = {}

--[[ Runs args[1] directly with the remaining arguments, inheriting the environment
with optional overrides. Yields while sending stdin and capturing stdout and stderr.
Timeout is in seconds. Timeout and cancellation request child termination.
Nonzero exits return a result. Policy denial, launch and I/O errors raise. ]]
function process.run(args: {string}, options: RunOptions?): Result
    return native.run(args, if options == nil then {} else options)
end

--[[ Starts a child directly with piped stdin, stdout and stderr. Raises if the
host denies the launch. Keep the child handle alive while using its streams.
Drain both output streams as needed so the child can finish writing. Collection
or VM teardown requests termination of the direct child only. Use wait or kill
to ensure it has exited. ]]
function process.spawn(args: {string}, options: Options?): Child
    return native.spawn(args, if options == nil then {} else options)
end

return table.freeze(process)
