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

declare extern type VideoFileWriter with
    --[[ Appends a picture for the given seconds or one frame at the default rate. ]]
    function write(self, image: Image, duration: number?): ()
    --[[ Flushes the encoder and consumes the writer. ]]
    function finish(self): ()
end

export type NativeVideoFileWriter = VideoFileWriter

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

declare extern type AudioFileWriter with
    --[[ Appends audio at the same sample rate and channel count as the first block. ]]
    function write(self, block: Audio): ()
    --[[ Flushes the encoder and consumes the writer. ]]
    function finish(self): ()
end

export type NativeAudioFileWriter = AudioFileWriter

export type CaptureVideoFormat = { read width: number, read height: number, read fps: number }
export type CaptureAudioFormat = { read sampleRate: number, read channels: number }
export type CaptureAudioRange = { read minSampleRate: number, read maxSampleRate: number, read channels: number }
export type CaptureVideoFrame = { read image: Image, read timestamp: number, read sequence: number }

declare extern type BufferedVideoStream with
    read width: number
    read height: number
    read fps: number
    --[[ Yields for the oldest unread frame. ]]
    function read(self): CaptureVideoFrame
    --[[ Yields for the newest frame, discarding any backlog. ]]
    function readLatest(self): CaptureVideoFrame
    --[[ Returns nil immediately if no frame is available. ]]
    function tryRead(self): CaptureVideoFrame?
    function close(self): ()
end

declare extern type CaptureVideoStream with
    read width: number
    read height: number
    read fps: number
    --[[ Consumes this handle. Retains up to capacity frames, evicting the oldest. ]]
    function buffered(self, capacity: number): BufferedVideoStream
    --[[ Yields for the next frame. Only the newest unread frame is retained. ]]
    function read(self): CaptureVideoFrame
    --[[ Returns nil immediately if no frame is available. ]]
    function tryRead(self): CaptureVideoFrame?
    function close(self): ()
end

declare extern type BufferedAudioStream with
    read sampleRate: number
    read channels: number
    --[[ Yields for count samples per channel. Returns audio, time in seconds and zero-based first sample. ]]
    function read(self, count: number): (Audio, number, number)
    --[[ Returns three nils without consuming a partial read. ]]
    function tryRead(self, count: number): (Audio?, number?, number?)
    function close(self): ()
end

declare extern type CaptureAudioStream with
    read sampleRate: number
    read channels: number
    --[[ Consumes this handle. Retains up to capacity samples per channel. ]]
    function buffered(self, capacity: number): BufferedAudioStream
    --[[ Yields for count samples per channel. Returns audio, time in seconds and zero-based first sample. ]]
    function read(self, count: number): (Audio, number, number)
    --[[ Returns three nils without consuming a partial read. ]]
    function tryRead(self, count: number): (Audio?, number?, number?)
    function close(self): ()
end

declare extern type Camera with
    read id: string
    read name: string
    read description: string?
    read isDefault: boolean
    read defaultFormat: CaptureVideoFormat
    function formats(self): {CaptureVideoFormat}
    --[[ Requests exact settings for specified fields. Omit all settings for the default. ]]
    function open(self, request: { width: number?, height: number?, fps: number? }?): CaptureVideoStream
end

declare extern type Microphone with
    read id: string
    read name: string
    read description: string?
    read isDefault: boolean
    read defaultFormat: CaptureAudioFormat
    function formats(self): {CaptureAudioRange}
    --[[ Requests exact settings for specified fields. Omit all settings for the default. ]]
    function open(self, request: { sampleRate: number?, channels: number? }?): CaptureAudioStream
end

export type NativeBufferedVideoStream = BufferedVideoStream
export type NativeBufferedAudioStream = BufferedAudioStream
export type NativeVideoStream = CaptureVideoStream
export type NativeAudioStream = CaptureAudioStream
export type NativeCamera = Camera
export type NativeMicrophone = Microphone
