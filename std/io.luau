--[[ Sequential byte streams supplied by native operations. Each stream accepts
one operation at a time. Different streams can make progress concurrently.

Cancelling an operation can consume or transmit part of its data. The runtime
does not retry it. A cancelled coroutine may hold its exclusive borrow until
garbage collection. For reliable reuse, let pending operations finish. ]]
export type ReadStream = NativeReadStream
export type WriteStream = NativeWriteStream

return table.freeze({})
