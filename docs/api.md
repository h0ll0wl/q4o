# The HTTP API

The server speaks OpenAI's chat-completions format, with a few fields of its own. It runs on the head:

    http://HEAD_HOST:8080

It is for the LAN only and has no authentication: any API key a client sends is ignored. The code is `engine/run/server.cpp`, which parses
requests and streams answers, and `engine/run/chat.cpp`, which turns messages into the prompt and parses tool calls.

## Routes

| route | answer |
|---|---|
| `POST /v1/chat/completions` | A chat completion, streamed or whole. |
| `GET /v1/models` | `{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model","created":0,"owned_by":"local","context_length":131072}]}` |
| `GET /health` | `{"status":"ok","active":N}` with 200. After a failed generation (a drive read failed or a logit was NaN; see the journal) it is `{"status":"error",...}` with 503, until a generation succeeds. `active` counts the running request and those waiting. |
| `GET /metrics` | Prometheus text format. The series are listed in [features.md](features.md#metrics-get-metrics). |
| anything else | 404, with the error body below. |

## Examples

Both were run against the live server on 2026-12-18, exactly as shown but for the address. `HEAD_HOST` is the head's, from `q4o.env`. Without reasoning:

```
curl -s http://HEAD_HOST:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is the capital of Portugal? One word."}],"reasoning_effort":"none","max_tokens":16}'
```

```json
{"id":"chatcmpl-28d30281d750069c","object":"chat.completion","created":1797621981,"model":"qwen4-35b-a3b","choices":[{"index":0,"message":{"role":"assistant","content":"Lisbon"},"finish_reason":"stop"}],"usage":{"prompt_tokens":33,"completion_tokens":4,"total_tokens":37,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0},"q4o_sampling":{"temperature":0.3,"top_k":20,"top_p":0.95,"reasoning_effort":"none"}}}
```

Streamed, with thinking, in Python with only the standard library. The thinking and the answer are printed one after the other:

```python
import json, urllib.request

URL = "http://HEAD_HOST:8080/v1/chat/completions"
body = {
    "messages": [{"role": "user", "content": "Name three rivers in Portugal."}],
    "reasoning_effort": "low",            # none, low, medium (the default), high
    "max_tokens": 600,
    "stream": True,
    "stream_options": {"include_usage": True},
}
req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=600) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue                      # blank lines and ": working" keep-alives
        chunk = json.loads(line[6:])
        if "error" in chunk:
            raise RuntimeError(chunk["error"]["message"])
        for c in chunk["choices"]:
            d = c["delta"]
            print(d.get("reasoning_content", ""), end="", flush=True)  # the thinking
            print(d.get("content", ""), end="", flush=True)            # the answer
        if chunk.get("usage"):
            print("\n", chunk["usage"])
```

It ended with `{'prompt_tokens': 28, 'completion_tokens': 206, 'total_tokens': 234, 'prompt_tokens_details': {'cached_tokens': 0},
'completion_tokens_details': {'reasoning_tokens': 56}, 'q4o_sampling': {'temperature': 0.3, 'top_k': 20, 'top_p':
0.95, 'reasoning_effort': 'low'}}`.

Any OpenAI-compatible client works if you set its base URL to `http://HEAD_HOST:8080/v1`. The agent eval reaches the server that way,
through Inspect's `openai-api` provider (`eval/run.sh`).

## Request fields

Fields that would change the answer, if we ignored them, are refused with a 400 rather than ignored. Fields not listed here, such as
`model` and `user`, are ignored.

| field | what the server does with it |
|---|---|
| `messages` | Required: a list of at least one message. Roles are `system`, `developer` (treated as `system`), `user`, `assistant` and `tool`; any other role is refused. `content` may be a string, null, or a list of parts. A part must be a string or have `"type":"text"`; any other part, such as an image, is refused, because the model is text only. |
| `assistant` messages | `content`, `tool_calls`, and `reasoning_content` (or `reasoning`). Send the thinking back as it came. If you leave it out, the state kept after the answer no longer matches the next prompt, and the whole answer is read again. |
| `tool` messages | `content` and `tool_call_id`. The results of one round of calls are put in the order of the calls, as long as each one names its call. |
| `tools` | A list of `{"type":"function","function":{"name":...,"description":...,"parameters":{JSON Schema}}}`. A bare function object without the wrapper is accepted too. |
| `tool_choice` | `"auto"` (the default when there are tools), `"none"`, `"required"`, or `{"type":"function","function":{"name":"X"}}`. `required` and a named function force the answer to start with a call; a named function also allows only one call. Asking for a call with no tools is refused. |
| `parallel_tool_calls` | `false` stops the answer after the first call. Default `true`. |
| `stream` | `true` for server-sent events. Default `false`. |
| `stream_options.include_usage` | `true` adds a last chunk carrying `usage`. |
| `max_completion_tokens`, or `max_tokens` | The most tokens to generate, counting the thinking. The default is all the room the context has left. If both are given, `max_completion_tokens` wins. |
| `temperature` | 0 to 2; 0 is greedy. The default is the server's `--default-temp`, which is 0.3 on the service. |
| `top_k` | 0 to 248320; 0 means all tokens. Default 20. |
| `top_p` | 0 to 1. Default 0.95. |
| `seed` | A whole number within ±2^53. Without one, or with -1, every request gets a random seed. A fixed seed did not make the eval's runs repeat, since the kept states differed between runs (see [quality.md](quality.md)). |
| `reasoning_effort` | `none`, `low`, `medium` or `high`. The default is the server's `--default-effort`, which is `medium` on the service. See below. |
| `thinking_budget` | Another limit for the thinking, in tokens (0 to 1048576). Ignored with effort `none`. |
| `n` | Only 1. |
| `response_format` | Only `{"type":"text"}`. JSON mode, and any value other than that object, is refused. |
| `stop`, `logprobs`, `logit_bias`, `functions` | Refused, unless null, false or empty. |
| `frequency_penalty`, `presence_penalty` | Refused, unless 0. |

The defaults for temperature, top-k and top-p are the model's own, from its GGUF, except that the service sets temperature 0.3. Every response
reports what the request actually ran with in `usage.q4o_sampling`, so a client can see the defaults it got.

## Reasoning effort and the thinking budget

The model thinks first, between its think tokens, then answers. The effort sets two things: the line the chat template puts in the system
part, and the most thinking tokens allowed. When the budget is used up, the server ends the thinking itself.

| `reasoning_effort` | template line | thinking tokens at most |
|---|---|---|
| `none` | `Reasoning effort is set to off.`, and the thinking is closed before the model starts | 0 |
| `low` | `... set to low.` | 512 |
| `medium` (the service's default) | `... set to high.` | 2048 |
| `high` | `... set to high.` | 8192 |

`medium` and `high` give the model the same template line and differ only in the budget. The thinking comes back as `reasoning_content`, apart
from `content`, and `usage.completion_tokens_details.reasoning_tokens` counts it. A tool call can only appear after the thinking.

## Tool calls

The tools are written into the system part as the model's own template does it. The model writes calls in its own XML-like form; the server
turns each one into an OpenAI `tool_calls` entry with a random `call_...` id and the arguments as a JSON string.

Arguments are typed by the tool's JSON Schema. A parameter whose schema says `string` stays a string. Any other value is parsed as JSON, and
Python's `True`, `False` and `None` are accepted too. Whatever is wrong is listed, as strings, in `tool_call_errors` next to `tool_calls`, and
the call is still returned:

- a tool that does not exist,
- a parameter the schema does not have,
- a value that is not valid JSON where the schema wants a non-string type (the value stays a string),
- a required parameter that is missing,
- a call that is cut off.

If a call has no `<function=...>` at all, it comes back as text in `content`. `finish_reason` is `tool_calls` when the answer ended after at
least one call.

## Streaming

With `"stream": true` the answer comes as server-sent events, `data: {json}` lines separated by blank lines:

1. A first chunk with `delta: {"role":"assistant","content":""}`.
2. Chunks with `delta.reasoning_content` (the thinking), `delta.content` (the answer) or `delta.tool_calls` (a whole call at once, with its
   `index`), and `delta.tool_call_errors` when a call has problems. A multi-byte character is never split across two chunks.
3. A chunk with an empty delta and the `finish_reason`.
4. If `stream_options.include_usage` is set, a chunk with `choices: []` and `usage`.
5. `data: [DONE]`.

While the prompt is being read, which takes up to about 14 minutes for 130000 tokens, and whenever 5 seconds pass without a chunk, the
server sends a `: working` comment line, so that clients and proxies do not give up. If the generation fails after the stream has begun,
an `{"error":{...}}` event comes before `[DONE]`.

A client that hangs up ends its generation at the next token or prompt chunk.

## Finish reasons

| `finish_reason` | when |
|---|---|
| `stop` | The model ended its answer. |
| `length` | `max_tokens` or the context ran out. |
| `tool_calls` | The answer ended after one or more tool calls. |

## Errors

Every error has OpenAI's shape:

```json
{"error":{"message":"stop is not supported","type":"invalid_request_error","param":null,"code":null}}
```

| status | `type` | when |
|---|---|---|
| 400 | `invalid_request_error` | Bad JSON, a field of the wrong type or out of range, a refused field, an unknown role, a non-text content part, an unknown tool in `tool_choice`, JSON nested more than 64 deep. |
| 400 | `invalid_request_error` | **The prompt does not fit**: `the prompt has N tokens, the context is 131072`. The prompt must leave room for at least one token. `eval/report.py` looks for exactly this message. |
| 404 | `invalid_request_error` | An unknown route, for example `GET /nope: Not Found`. |
| 503 | `overloaded_error` | 4 requests are waiting already. Comes with `Retry-After: 30`. |
| 500 | `server_error` | The generation failed: a drive read failed, or a logit was NaN. `/health` turns to 503 until a later generation succeeds. A failure on the worker's side lands here too, and the next request connects again. |

## Limits

- **One generation at a time.** Requests run in the order they arrive. Up to 4 more wait, and the next gets a 503. A request that waits gets
  no bytes until its turn.
- **Context**: 131072 tokens in total, prompt and answer together.
- **Body**: at most 16 MiB.
- **Speed**, from the service's measurements ([performance.md](performance.md)): about 35 tokens a second at 130000 tokens of context and
  43 on a short prompt, with temperature 0.3. A new prompt is read at about 150 tokens a second.
- **Answers are bit-identical** with and without the worker's guessing, and with two boards against one.

## Kept states: what a client should do

The server keeps the model's state, on the head's and the worker's drives, at three points of each request: after the system part, after the last
message, and after its own answer. The next request starts from the longest kept state that is a prefix of its prompt, and only the rest is
read. `usage.prompt_tokens_details.cached_tokens` says how much was reused. For this to work in a chat:

- Send the earlier messages back unchanged, with their `reasoning_content`.
- Keep the system part and the tools the same from one request to the next.

The head keeps 8 GiB of them; the worker drops its half of whatever the head drops, and its own limit is twice that. The states used least recently are dropped first. They survive restarts.
