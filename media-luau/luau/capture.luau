export type Camera = NativeCamera
export type Microphone = NativeMicrophone
export type VideoStream = NativeVideoStream
export type BufferedVideoStream = NativeBufferedVideoStream
export type AudioStream = NativeAudioStream
export type BufferedAudioStream = NativeBufferedAudioStream
export type VideoFrame = CaptureVideoFrame

type Native = {
    cameras: () -> { Camera },
    microphones: () -> { Microphone },
}
local native: Native = ...
local capture = {}

--[[ Lists available cameras. ]]
function capture.cameras(): { Camera }
    return native.cameras()
end

--[[ Lists available input devices. ]]
function capture.microphones(): { Microphone }
    return native.microphones()
end

return table.freeze(capture)
