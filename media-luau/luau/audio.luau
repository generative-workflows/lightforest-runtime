export type Audio = NativeAudio
export type AudioReader = NativeAudioReader
export type AudioWriter = NativeAudioWriter
export type AudioFormat = "wav" | "flac" | "mp3" | "aac" | "opus"

type Native = {
    decode: (string | buffer) -> Audio,
    fromBuffer: (buffer, number, number) -> Audio,
    reader: (string | buffer) -> AudioReader,
    writer: (AudioFormat) -> AudioWriter,
}

local native: Native = ...
local audio = {}

--[[ Decodes the default audio track from an instance path or encoded bytes. ]]
function audio.decode(source: string | buffer): Audio
    return native.decode(source)
end

--[[ Copies interleaved f32 samples into a new audio block. ]]
function audio.fromBuffer(samples: buffer, sampleRate: number, channels: number): Audio
    return native.fromBuffer(samples, sampleRate, channels)
end

--[[ Opens a seekable audio decoder. Leave encoded buffers unchanged while reading. ]]
function audio.reader(source: string | buffer): AudioReader
    return native.reader(source)
end

--[[ Encodes successive audio blocks in memory. ]]
function audio.writer(format: AudioFormat): AudioWriter
    return native.writer(format)
end

return table.freeze(audio)
