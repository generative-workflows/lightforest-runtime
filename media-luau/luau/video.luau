export type Video = {NativeImage}
export type VideoReader = NativeVideoReader
export type IndexedVideo = NativeIndexedVideo
export type VideoWriter = NativeVideoWriter
export type VideoFormat = "h264" | "h265" | "vp9" | "av1" | "prores" | "ffv1"

type Native = {
    decode: (string | buffer) -> Video,
    reader: (string | buffer) -> VideoReader,
    writer: (VideoFormat, number) -> VideoWriter,
}

local native: Native = ...
local video = {}

--[[ Decodes all pictures in presentation order from an instance path or encoded bytes. ]]
function video.decode(source: string | buffer): Video
    return native.decode(source)
end

--[[ Opens a seekable decoder without indexing. Leave encoded buffers unchanged while reading. ]]
function video.reader(source: string | buffer): VideoReader
    return native.reader(source)
end

--[[ Encodes pictures in memory at the given default frame rate. ]]
function video.writer(format: VideoFormat, fps: number): VideoWriter
    return native.writer(format, fps)
end

return table.freeze(video)
