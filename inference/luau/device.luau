export type Device = NativeDevice
export type DeviceLike = Device | string
export type DeviceType = "cpu" | "cuda"

type Native = {
    new: (string, number?) -> Device,
    count: (DeviceType) -> number,
}

local native: Native = ...
local device = {}

--[[ Resolves a device string or a device type and zero-based CUDA index. ]]
function device.new(name: string, index: number?): Device
    return native.new(name, index)
end

--[[ Reports whether the runtime can use this device type. ]]
function device.isAvailable(kind: DeviceType): boolean
    return native.count(kind) > 0
end

--[[ Returns the number of visible devices of this type. ]]
function device.count(kind: DeviceType): number
    return native.count(kind)
end

--[[ Returns the current device of this type, raising an error if unavailable. ]]
function device.current(kind: DeviceType): Device
    return native.new(kind)
end

--[[ Lists the CPU followed by visible CUDA devices in index order. ]]
function device.list(): {Device}
    local devices = {native.new("cpu")}
    for index = 0, native.count("cuda") - 1 do
        table.insert(devices, native.new("cuda", index))
    end
    return devices
end

return table.freeze(device)
