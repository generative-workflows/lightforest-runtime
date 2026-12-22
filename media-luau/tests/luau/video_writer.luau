local video = require("@media/video")
local source = video.decode("/fixtures/delayed.mkv")
local writer = video.writer("ffv1", 25)
writer:write(source[1])
writer:write(source[2], 0.12)
writer:write(source[3])
local bytes = writer:finish()
assert(not pcall(function() writer:finish() end))

local reader = video.reader(bytes)
for i = 1, 3 do
    local frame = assert(reader:read())
    assert(buffer.tostring(frame:toBuffer()) == buffer.tostring(source[i]:toBuffer()))
end
assert(reader:read() == nil)
local indexed = reader:intoIndexed()
local start, finish = indexed:timestamp(2)
assert(start == 0.04 and finish == 0.16)
