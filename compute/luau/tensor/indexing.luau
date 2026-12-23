local indexing = {}

function indexing.span(first: number?, last: number?, step: number?): TensorSpan
    local stride = step or 1
    assert(stride > 0 and stride % 1 == 0, "expected a positive integer step")
    return table.freeze({ kind = "span" :: "span", first = first, last = last, step = stride })
end

local function position(index: number, size: number): number
    local value = if index < 0 then size + index + 1 else index
    assert(index % 1 == 0 and value >= 1 and value <= size, "index out of range")
    return value
end

-- Normalize a private copy for native fallback. Handlers see the original arguments.
function indexing.normalize(shape: {number}, selectors: {TensorSelector}, count: number): number?
    assert(count > 0 and count <= #shape + 1, "invalid number of selectors")
    local vector: number? = nil
    local ellipsis = false
    local dim = 1
    for i = 1, count do
        local key = selectors[i]
        if key == "ellipsis" then
            assert(not ellipsis, "duplicate ellipsis")
            ellipsis = true
            dim += #shape - count + 1
            continue
        end
        local size = assert(shape[dim], "too many selectors")
        if type(key) == "number" then
            selectors[i] = position(key, size)
        elseif type(key) == "table" and rawget(key :: any, "kind") == "span" then
            local span = key :: TensorSpan
            local first = position(span.first or 1, size)
            local last = position(span.last or size, size)
            assert(first <= last and span.step > 0 and span.step % 1 == 0, "invalid span")
            selectors[i] = { kind = "span", first = first, last = last, step = span.step }
        elseif key ~= "all" then
            assert(typeof(key) == "Tensor" or type(key) == "table", "invalid selector")
            local indices = key :: TensorOperand
            assert(indices.dtype == "i32" or indices.dtype == "i64", "expected integer indices")
            assert(#indices.shape == 1 and not vector, "expected one index vector")
            vector = i
        end
        dim += 1
    end
    return vector
end

-- Finish the views before gathering so we only copy the requested region.
function indexing.apply(x: Tensor, selectors: {TensorSelector}): Tensor
    local dim = 1
    local gatherDim = 0
    local indices: Tensor? = nil
    for i, key in selectors do
        if key == "ellipsis" then
            dim = #x.shape - (#selectors - i) + 1
        elseif type(key) == "number" then
            x = x:select(dim, key)
        else
            if typeof(key) == "Tensor" then
                gatherDim, indices = dim, key
            elseif key ~= "all" then
                local span = key :: TensorSpan
                x = x:slice(dim, assert(span.first), assert(span.last), span.step)
            end
            dim += 1
        end
    end
    return if indices then x:indexSelect(gatherDim, indices) else x
end

return indexing
