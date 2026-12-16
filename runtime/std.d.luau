-- Public userdata supplied by the runtime. Names match Luau's typeof tags.
declare extern type File with
    --[[ Returns the current file size in bytes. ]]
    function len(self): number
    --[[ Yields while reading from a zero-based byte offset (default 0). Reads
    through EOF when length is omitted. An incomplete range raises an error. ]]
    function read(self, offset: number?, length: number?): buffer
    --[[ Yields while writing all bytes at the current write position (initially
    zero), advancing it by the bytes written. Append mode always writes at EOF.
    Sequential writes on this handle are serialized. Errors may leave partial data. ]]
    function write(self, data: string | buffer): ()
    --[[ Yields while writing all bytes at a zero-based offset. Leaves the write
    position unchanged. Unavailable in append mode. Coordinate overlapping ranges. ]]
    function writeAt(self, data: string | buffer, offset: number): ()
    --[[ Yields while truncating or extending with zeros. Leaves the write
    position unchanged. Unavailable in append mode. ]]
    function setLen(self, length: number): ()
    --[[ Releases this handle. Safe to repeat. Pending operations may finish. ]]
    function close(self): ()
end

export type NativeFile = File

declare extern type JsonNull with
end

declare extern type HttpResponse with
    read status: number
    read body: string
    function header(self, name: string): string?
end

declare extern type Task with
end

declare extern type ReadStream with
    --[[ Returns up to maxBytes bytes as data arrives, or nil at EOF. ]]
    function read(self, maxBytes: number): buffer?
    --[[ Yields until the requested byte count is available. Raises on premature EOF. ]]
    function readExactly(self, count: number): buffer
    --[[ Strips LF or CRLF. Returns a final unterminated line before nil at EOF. ]]
    function readLine(self): string?
end

declare extern type WriteStream with
    --[[ Yields until all bytes have been written. ]]
    function write(self, data: string | buffer): ()
    --[[ Closes the stream, signalling EOF. Safe to repeat. ]]
    function close(self): ()
end

export type NativeReadStream = ReadStream
export type NativeWriteStream = WriteStream

export type ProcessStatus = {
    ok: boolean,
    exitCode: number?,
}

declare extern type Child with
    read stdin: WriteStream
    read stdout: ReadStream
    read stderr: ReadStream
    --[[ Waits for exit without closing stdin. Cancelling a wait leaves the child running. ]]
    function wait(self): ProcessStatus
    --[[ Forcibly terminates the child and waits for its exit. Safe to repeat. ]]
    function kill(self): ProcessStatus
end

export type NativeChild = Child
