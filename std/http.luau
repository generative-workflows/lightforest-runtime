export type Request = {
    read method: string,
    read url: string,
    read headers: {[string]: string}?,
    read body: (string | buffer)?,
}
export type Response = HttpResponse

type Native = {
    request: (request: Request) -> Response,
}

local native: Native = ...
local http = {}

--[[ Yields the calling coroutine until the response and its body are available. ]]
function http.request(request: Request): Response
    return native.request(request)
end

return table.freeze(http)
