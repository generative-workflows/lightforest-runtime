--[[ An open, read-only handle supplied by the host. File:read uses zero-based
byte offsets, just like Luau buffers. Each read is independent of all others. ]]
export type File = NativeFile

return table.freeze({})
