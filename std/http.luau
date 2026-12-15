export type Request = {
    method: string,
    url: string,
    headers: {[string]: string}?,
    body: string?,
}
export type Response = HttpResponse
export type Pending = PendingRequest

type Native = {
    submit: (request: Request) -> Pending,
}

local native: Native = ...
local http = {}

--[[ Sends a request and waits for the response, including its body. ]]
function http.request(request: Request): Response
    return native.submit(request):wait()
end

--[[ Starts a request immediately. Call wait() once to retrieve the response. ]]
function http.requestAsync(request: Request): Pending
    return native.submit(request)
end

return table.freeze(http)
