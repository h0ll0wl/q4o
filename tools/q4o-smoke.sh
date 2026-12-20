#!/bin/bash
# q4o-smoke.sh [URL]   the server (q4o.env's, or the one at URL) through curl: a tool call and back, streaming, kept states, refusals. A few minutes; non-zero if something is off.
set -euo pipefail
[ $# -gt 0 ] || { . "$(dirname "$0")/../engine/site.sh"; set -- "http://$HEAD_HOST:$SERVE_PORT"; }
U=$1; T=$(mktemp -d); trap 'rm -rf $T' EXIT
post() { curl -s -m 600 -w '\n%{http_code}' "$U/v1/chat/completions" -d @-; }
check() { python3 -c "
import json, sys
body, code = sys.stdin.read().rsplit('\n', 1)
try: r = json.loads(body)
except ValueError: r = None
m = r['choices'][0]['message'] if r and 'choices' in r else None
ok = bool($2)
print('OK  ' if ok else 'BAD ', '$1'); ok or print(code, body[:2000]); sys.exit(not ok)"; }
TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Weather forecast for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"]}}}]'
ASK='{"role":"user","content":"What is the weather in Porto for the next 2 days? Use the tool."}'

echo "{\"messages\":[$ASK],\"tools\":$TOOLS,\"reasoning_effort\":\"low\",\"temperature\":0}" | post > $T/1
check "tool call" "r['choices'][0]['finish_reason'] == 'tool_calls' and json.loads(m['tool_calls'][0]['function']['arguments']) == {'city': 'Porto', 'days': 2}" < $T/1
python3 - $T/1 "$ASK" "$TOOLS" > $T/2.json <<'P'
import json, sys
m = json.loads(open(sys.argv[1]).read().rsplit("\n", 1)[0])["choices"][0]["message"]
print(json.dumps({"messages": [json.loads(sys.argv[2]), m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": '{"days": [{"sky": "rain", "max_c": 14}, {"sky": "sun", "max_c": 17}]}'}],
                  "tools": json.loads(sys.argv[3]), "reasoning_effort": "low", "temperature": 0}))
P
post < $T/2.json > $T/2
check "its result becomes an answer, the conversation so far is not read again" "'17' in m['content'] and r['choices'][0]['finish_reason'] == 'stop' and r['usage']['prompt_tokens_details']['cached_tokens'] > 200" < $T/2
python3 -c "import json,sys; print(json.loads(open('$T/2').read().rsplit('\n',1)[0])['choices'][0]['message']['content'])"
echo "{\"messages\":[$ASK],\"tools\":$TOOLS,\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}},\"reasoning_effort\":\"none\"}" | post |
  check "tool_choice forces a call without thinking" "m['tool_calls'][0]['function']['name'] == 'get_weather' and 'reasoning_content' not in m"
echo "{\"messages\":[$ASK],\"tools\":$TOOLS,\"tool_choice\":\"none\",\"reasoning_effort\":\"none\",\"max_tokens\":24}" | post | check "tool_choice none" "'tool_calls' not in m and m['content']"
echo '{"messages":[{"role":"user","content":"What is 17*19? Only the number."}],"thinking_budget":20,"temperature":0}' | post |
  check "the thinking budget ends the thinking" "r['usage']['completion_tokens_details']['reasoning_tokens'] <= 20 and '323' in m['content']"

curl -sN -m 600 $U/v1/chat/completions -d '{"messages":[{"role":"user","content":"Repeat this line exactly and write nothing else: olá 👋 日本"}],"stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"none","temperature":0}' > $T/s
python3 - $T/s <<'P'
import json, sys
ev = [l[6:] for l in open(sys.argv[1]).read().split("\n") if l.startswith("data: ")]
ch = [json.loads(e) for e in ev[:-1]]
text = "".join(c["choices"][0]["delta"].get("content") or "" for c in ch if c["choices"])
ok = ev[-1] == "[DONE]" and ch[-1]["usage"]["completion_tokens"] > 0 and ch[-2]["choices"][0]["finish_reason"] == "stop" and "olá 👋 日本" in text
print("OK  " if ok else "BAD ", "streaming:", text); sys.exit(not ok)
P
refused() { post | check "refused: $1" "code == '400' and 'error' in r"; }
echo '{"messages":[' | refused "broken JSON"
echo '{"messages":[{"role":"user","content":"x"}],"stop":["a"]}' | refused "an option it does not have"
echo '{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{"}}]}]}' | refused "broken arguments"
python3 -c 'print("{\"messages\":[{\"role\":\"user\",\"content\":\"" + "word " * 140000 + "\"}]}")' | refused "a prompt longer than the context"
echo '{"messages":"x","temperature":"hot"}' | refused "fields of the wrong kind"
curl -sf $U/v1/models | grep -q qwen4 && curl -sf $U/health | grep -q '"ok"' && curl -sf $U/metrics | grep -q '^q4o_output_tokens_total [1-9]' && echo "OK   models, health, metrics"
