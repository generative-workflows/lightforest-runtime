export type File = Weights

type Native = {
    map: (string, string) -> File,
}

local native: Native = ...
local safetensors = {}

--[[ Maps a safetensors file under the program root for use on the requested device. ]]
function safetensors.map(path: string, device: string): File
    return native.map(path, device)
end

return table.freeze(safetensors)
