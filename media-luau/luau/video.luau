export type Video = {NativeImage}
export type VideoReader = NativeVideoReader
export type IndexedVideo = NativeIndexedVideo
export type VideoWriter = NativeVideoWriter
export type VideoFormat = "h264" | "h265" | "vp9" | "av1" | "prores" | "ffv1"

export type VideoFileWriter = NativeVideoFileWriter
type Writer = ((VideoFormat, number) -> VideoWriter) & ((VideoFormat, number, NativeFile) -> VideoFileWriter)

type Native = {
    decode: (string | buffer | NativeFile) -> Video,
    reader: (string | buffer | NativeFile) -> VideoReader,
    writer: (VideoFormat, number, NativeFile?) -> VideoWriter | VideoFileWriter,
}

local native: Native = ...
local video = {}

--[[ Decodes all pictures in presentation order from a path, open file, or encoded bytes. ]]
function video.decode(source: string | buffer | NativeFile): Video
    return native.decode(source)
end

--[[ Opens a seekable decoder without indexing. Leave encoded buffers unchanged while reading. ]]
function video.reader(source: string | buffer | NativeFile): VideoReader
    return native.reader(source)
end

--[[ Encodes pictures to a file or in memory at the given default frame rate.
A destination must be seekable and is truncated when opened. ]]
function video.writer(format: VideoFormat, fps: number, destination: NativeFile?): VideoWriter | VideoFileWriter
    return native.writer(format, fps, destination)
end

return table.freeze(video) :: {
    read decode: typeof(video.decode),
    read reader: typeof(video.reader),
    read writer: Writer,
}
