local device = require("@lib/device")

export type DeviceProperties = {
    read name: string,
    read totalMemory: number,
    read major: number,
    read minor: number,
    read multiProcessorCount: number,
}

type Native = {
    getDeviceProperties: (device.DeviceLike) -> DeviceProperties,
    synchronize: (device.DeviceLike) -> (),
}

local native: Native = ...
local cuda = {}

--[[ Returns hardware properties for the specified or current GPU, with memory in bytes. ]]
function cuda.getDeviceProperties(target: device.DeviceLike?): DeviceProperties
    return native.getDeviceProperties(target or "cuda")
end

--[[ Waits for all work on the specified or current GPU to finish. ]]
function cuda.synchronize(target: device.DeviceLike?): ()
    native.synchronize(target or "cuda")
end

return table.freeze(cuda)
