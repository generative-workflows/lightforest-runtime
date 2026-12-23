-- Mapped weights can produce tensors before the caller imports tensor.
require("@lib/tensor")
local devices = require("@lib/device")

export type File = Weights

type Native = {
    map: (string | NativeFile, devices.DeviceLike) -> File,
}

local native: Native = ...
local safetensors = {}

--[[ Maps a safetensors path or readable file for use on the requested device. ]]
function safetensors.map(path: string | NativeFile, device: devices.DeviceLike): File
    return native.map(path, device)
end

return table.freeze(safetensors)
