export type Null = JsonNull

type Native = {
    read null: Null,
    encode: (unknown) -> string,
    decode: (string) -> any,
    array: <T>() -> {T},
    isArray: (unknown) -> boolean,
}

local native: Native = ...
local json = { null = native.null }

--[[ Encodes a value as JSON. Use json.null for explicit nulls. ]]
function json.encode(value: unknown): string
    return native.encode(value)
end

--[[ Decodes JSON into Luau values, preserving nulls and empty arrays. ]]
function json.decode(source: string): any
    return native.decode(source)
end

--[[ Creates an empty table that encodes as a JSON array even after table.clear. ]]
function json.array<T>(): {T}
    return native.array()
end

--[[ Returns true for dense sequences and for empty tables marked as arrays. ]]
function json.isArray(value: unknown): boolean
    return native.isArray(value)
end

return table.freeze(json)
