export type Audio = NativeAudio
export type AudioReader = NativeAudioReader
export type AudioWriter = NativeAudioWriter
export type AudioFormat = "wav" | "flac" | "mp3" | "aac" | "opus"

export type AudioFileWriter = NativeAudioFileWriter
type Writer = ((AudioFormat) -> AudioWriter) & ((AudioFormat, NativeFile) -> AudioFileWriter)

type Native = {
    decode: (string | buffer | NativeFile) -> Audio,
    fromBuffer: (buffer, number, number) -> Audio,
    reader: (string | buffer | NativeFile) -> AudioReader,
    writer: (AudioFormat, NativeFile?) -> AudioWriter | AudioFileWriter,
}

local native: Native = ...
local audio = {}

--[[ Decodes the default audio track from a path, open file, or encoded bytes. ]]
function audio.decode(source: string | buffer | NativeFile): Audio
    return native.decode(source)
end

--[[ Copies interleaved f32 samples into a new audio block. ]]
function audio.fromBuffer(samples: buffer, sampleRate: number, channels: number): Audio
    return native.fromBuffer(samples, sampleRate, channels)
end

--[[ Opens a seekable audio decoder. Leave encoded buffers unchanged while reading. ]]
function audio.reader(source: string | buffer | NativeFile): AudioReader
    return native.reader(source)
end

--[[ Encodes successive audio blocks to a file or in memory.
A destination must be seekable and is truncated when opened. ]]
function audio.writer(format: AudioFormat, destination: NativeFile?): AudioWriter | AudioFileWriter
    return native.writer(format, destination)
end

return table.freeze(audio) :: {
    read decode: typeof(audio.decode),
    read fromBuffer: typeof(audio.fromBuffer),
    read reader: typeof(audio.reader),
    read writer: Writer,
}
