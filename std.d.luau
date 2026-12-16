-- Public userdata supplied by the runtime. Names match Luau's typeof tags.
declare extern type Device with
    read type: "cpu" | "cuda"
    read index: number?
    read name: string
end

export type NativeDevice = Device
export type TensorDType = "f32" | "f16" | "bf16" | "f64" | "i64" | "i32" | "i8" | "u8" | "f8_e4m3"
export type TensorOperand = Tensor | { read shape: {number}, read dtype: TensorDType?, read device: Device }

export type TensorSpan = { read kind: "span", read first: number?, read last: number?, read step: number }
export type TensorSelector = number | "all" | "ellipsis" | TensorSpan | TensorOperand

declare extern type Tensor with
    [number | {read [number]: TensorSelector}]: Tensor
    read shape: {number}
    read strides: {number}
    read dtype: TensorDType
    read device: Device
    function to(self, device: Device | string, dtype: TensorDType?): Tensor
    function cpu(self): Tensor
    function cuda(self, index: number?): Tensor
    function reshape(self, shape: {number}): Tensor
    function permute(self, dims: {number}): Tensor
    function expand(self, shape: {number}): Tensor
    function squeeze(self, dim: number?): Tensor
    function unsqueeze(self, dim: number): Tensor
    function flatten(self, first: number?, last: number?): Tensor
    function chunk(self, chunks: number, dim: number?): {Tensor}
    function split(self, size: number, dim: number?): {Tensor}
    function transpose(self, a: number, b: number): Tensor
    function slice(self, dim: number, first: number, last: number, step: number?): Tensor
    function select(self, dim: number, index: number): Tensor
    function indexSelect(self, dim: number, indices: TensorOperand): Tensor
    function clone(self): Tensor
    function contiguous(self): Tensor
    function __add(self, other: TensorOperand): Tensor
    function __sub(self, other: TensorOperand): Tensor
    function __mul(self, other: TensorOperand): Tensor
    function __div(self, other: TensorOperand): Tensor
end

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

-- File returned by @std/safetensors.map.
declare extern type Weights with
    function keys(self): {string}
    function has(self, name: string): boolean
    function metadata(self): {[string]: string}
    function tensor(self, name: string): Tensor
    function readBytes(self, name: string): buffer
end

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
