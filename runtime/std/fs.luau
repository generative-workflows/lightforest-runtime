local file = require("@std/file")

export type Metadata = {
    kind: "file" | "directory" | "other",
    size: number,
}

type Native = {
    exists: (string) -> boolean,
    metadata: (string) -> Metadata,
    list: (string) -> {string},
    createDirectory: (string, boolean?) -> (),
    removeDirectory: (string, boolean?) -> (),
    removeFile: (string) -> (),
    rename: (string, string) -> (),
    copy: (string, string) -> (),
}

local native: Native = ...
local fs = {}

--[[ Alias for file.open. All operations yield and use the instance's filesystem. ]]
fs.open = file.open

--[[ Returns false for missing paths. Permission and other I/O errors raise. ]]
function fs.exists(path: string): boolean
    return native.exists(path)
end

--[[ Returns the kind and size in bytes of the entry at path. ]]
function fs.metadata(path: string): Metadata
    return native.metadata(path)
end

--[[ Returns immediate entry names. On a mounted filesystem, listing / returns the available mount names. ]]
function fs.list(path: string): {string}
    return native.list(path)
end

--[[ Creates a directory. Set recursive to true to create missing parents. ]]
function fs.createDirectory(path: string, recursive: boolean?): ()
    native.createDirectory(path, recursive)
end

--[[ Removes a file. ]]
function fs.removeFile(path: string): ()
    native.removeFile(path)
end

--[[ Removes an empty directory. Set recursive to true to remove its contents too. ]]
function fs.removeDirectory(path: string, recursive: boolean?): ()
    native.removeDirectory(path, recursive)
end

--[[ Renames an entry within the same mount or host filesystem. ]]
function fs.rename(from: string, to: string): ()
    native.rename(from, to)
end

--[[ Copies a file to a writable destination, overwriting an existing file. ]]
function fs.copy(from: string, to: string): ()
    native.copy(from, to)
end

return table.freeze(fs)
