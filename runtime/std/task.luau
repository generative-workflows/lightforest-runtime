export type Handle<R...> = Task & { read _result: (() -> R...)? }

type Native = {
    spawn: <A..., R...>(fn: (A...) -> R..., A...) -> Handle<R...>,
    join: <R...>(handle: Handle<R...>) -> R...,
    cancel: (handle: Task) -> (),
}

local native: Native = ...
local task = {}

--[[ Starts a function immediately and returns once it yields or finishes.
The task belongs to the instance and can outlive the call that spawned it.
It makes progress while the host drives the instance. ]]
function task.spawn<A..., R...>(fn: (A...) -> R..., ...: A...): Handle<R...>
    return native.spawn(fn, ...)
end

--[[ Waits for a task once, returning its values or raising its error. ]]
function task.join<R...>(handle: Handle<R...>): R...
    return native.join(handle)
end

--[[ Stops a suspended task and cancels its pending operation. ]]
function task.cancel(handle: Task): ()
    native.cancel(handle)
end

return table.freeze(task)
