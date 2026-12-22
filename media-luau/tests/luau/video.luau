local video = require("@media/video")
local path = "/fixtures/delayed.mkv"
local frames = video.decode(path)
assert(#frames == 10)
local reader = video.reader(path)
assert(reader.width == 16 and reader.height == 16 and reader.avgFps == 10)
reader:seek(0.455)
assert(reader:timestamp() == nil)
local frame = assert(reader:read())
assert(reader:timestamp() == 0.4)
assert(buffer.tostring(frame:toBuffer()) == buffer.tostring(frames[5]:toBuffer()))

local indexed = reader:intoIndexed()
assert(not pcall(function() reader:read() end))
assert(#indexed == 10)
local start, finish = indexed:timestamp(4)
assert(start == 0.3 and finish == 0.4)
assert(indexed:frame(10).width == 16)
local batch = indexed:batch({9, 3, 9, 1})
for i, index in {9, 3, 9, 1} do
    assert(buffer.tostring(batch[i]:toBuffer()) == buffer.tostring(frames[index]:toBuffer()))
end
assert(not pcall(function() indexed:frame(0) end))
assert(not pcall(function() indexed:timestamp(11) end))
assert(not pcall(function() indexed:batch({1, 1.5}) end))
assert(not pcall(video.reader, "/fixtures/../tests/delayed.mkv"))

local sparse = { [1] = 1, [3] = 3 }
assert(not pcall(function() indexed:batch(sparse) end))
