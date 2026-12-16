--[[ An open binary file. Reads use independent zero-based byte offsets and
never move the write position. Concurrent positional operations are unordered.
Close the handle when done, or let garbage collection release it. ]]
export type File = NativeFile
export type OpenMode = "r" | "r+" | "w" | "w+" | "a" | "a+" | "x" | "x+"

type Native = {
    open: (string, OpenMode?) -> File,
}

local native: Native = ...
local file = {}

--[[ Yields while opening a file in the invocation's filesystem. The default "r"
requires an existing file. "w" creates or truncates, "a" creates or appends,
and "x" creates exclusively. Add "+" for both reading and writing. The host
must grant the requested access. Cancelling a coroutine stops waiting for I/O.
A started operation may still finish, including modifying a file. ]]
function file.open(path: string, mode: OpenMode?): File
    return native.open(path, mode)
end

return table.freeze(file)
