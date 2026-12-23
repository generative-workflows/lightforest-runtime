export type Socket = { reader: NativeReadStream, writer: NativeWriteStream }
export type Fields = { [string]: any }
export type Request = { config: Fields?, input: Fields? }
export type Descriptor = {
    name: string?,
    description: string?,
    config: unknown?,
    input: unknown?,
    output: unknown?,
}
export type Job = {
    await: (Job) -> Fields,
    cancel: (Job) -> (),
}

type Native = {
    discover: () -> { [string]: Descriptor },
    submit: (string, Request) -> Job,
    connect: (string, Request) -> (Job, Socket),
}

local native: Native = ...
assert(native, "the host has not installed a compute registry")
local jobs = {}

--[[ Returns the currently registered operations keyed by ID. ]]
function jobs.discover(): { [string]: Descriptor }
    return native.discover()
end

--[[ Starts an isolated invocation. Await its result once, or cancel it. ]]
function jobs.submit(id: string, request: Request?): Job
    return native.submit(id, request or {})
end

--[[ Starts the same job with a pair of independent byte streams. Close the
writer to signal EOF. The reader can still receive the rest of the reply. ]]
function jobs.connect(id: string, request: Request?): (Job, Socket)
    return native.connect(id, request or {})
end

return table.freeze(jobs)
