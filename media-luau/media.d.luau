export type MediaPixelFormat = "gray8" | "gray16" | "rgb8" | "rgba8" | "rgb16" | "rgba16" | "rgbf32" | "rgbaf32"
export type MediaColorInfo = {
    read primaries: "unknown" | "bt709" | "bt2020" | "displayP3",
    read transfer: "unknown" | "bt709" | "srgb" | "linear" | "pq" | "hlg",
}

declare extern type Image with
    read width: number
    read height: number
    read format: MediaPixelFormat
    read color: MediaColorInfo
    --[[ Converts pixel storage, preserving primaries and transfer. ]]
    function convert(self, format: MediaPixelFormat): Image
    --[[ Copies packed pixels in row order. ]]
    function toBuffer(self): buffer
end

export type NativeImage = Image

declare extern type VideoReader with
    read width: number
    read height: number
    read duration: number?
    read avgFps: number?
    --[[ Returns the next picture or nil at end of stream. ]]
    function read(self): Image?
    --[[ Positions the next read on the picture visible at this time in seconds. ]]
    function seek(self, seconds: number): ()
    --[[ Start of the last picture in seconds, if known. Cleared by seek. ]]
    function timestamp(self): number?
    --[[ Consumes this reader and scans the stream to index every picture. ]]
    function intoIndexed(self): IndexedVideo
end

declare extern type IndexedVideo with
    function __len(self): number
    --[[ Decodes one picture by its one-based index. ]]
    function frame(self, index: number): Image
    --[[ Decodes each requested index once and returns pictures in request order. ]]
    function batch(self, indices: {number}): {Image}
    --[[ Returns the start and exclusive end in seconds, or two nils if unknown. ]]
    function timestamp(self, index: number): (number?, number?)
end

export type NativeVideoReader = VideoReader
export type NativeIndexedVideo = IndexedVideo

declare extern type VideoWriter with
    --[[ Appends a picture for the given seconds or one frame at the default rate. ]]
    function write(self, image: Image, duration: number?): ()
    --[[ Flushes the encoder and consumes the writer. ]]
    function finish(self): buffer
end

export type NativeVideoWriter = VideoWriter

declare extern type Audio with
    read sampleRate: number
    read channels: number
    read duration: number
    --[[ Number of sample frames, independent of channel count. ]]
    function __len(self): number
    --[[ Copies the interleaved f32 samples. ]]
    function toBuffer(self): buffer
end

declare extern type AudioReader with
    read sampleRate: number
    read channels: number
    read duration: number?
    --[[ Reads up to count sample frames. Returns empty audio at end of stream. ]]
    function read(self, count: number): Audio
    --[[ Seeks to the first sample at or after this time in seconds. ]]
    function seek(self, seconds: number): ()
    --[[ Start of the last nonempty block in seconds, including track offset. ]]
    function timestamp(self): number?
end

declare extern type AudioWriter with
    --[[ Appends audio at the same sample rate and channel count as the first block. ]]
    function write(self, block: Audio): ()
    --[[ Flushes the encoder and consumes the writer. ]]
    function finish(self): buffer
end

export type NativeAudio = Audio
export type NativeAudioReader = AudioReader
export type NativeAudioWriter = AudioWriter
