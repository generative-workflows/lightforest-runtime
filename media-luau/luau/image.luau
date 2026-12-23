export type Image = NativeImage
export type PixelFormat = MediaPixelFormat
export type ColorInfo = MediaColorInfo

type Native = {
    decode: (string | buffer | NativeFile) -> Image,
    fromBuffer: (buffer, number, number, PixelFormat, ColorInfo?) -> Image,
}

local native: Native = ...
local image = {}

--[[ Decodes the first picture from a path, open file, or encoded bytes. ]]
function image.decode(source: string | buffer | NativeFile): Image
    return native.decode(source)
end

--[[ Copies tightly packed rows. Omitted color tags are unknown. ]]
function image.fromBuffer(pixels: buffer, width: number, height: number, format: PixelFormat, color: ColorInfo?): Image
    return native.fromBuffer(pixels, width, height, format, color)
end

return table.freeze(image)
