#!/usr/bin/env python3
"""chat_cases.py TEMPLATE.jinja VOCAB.json   what tests/test_chat.cpp compares with, into tests/: conversations as the
model's own template renders them, and texts as the oracle tokenizer splits them. Needs jinja2 and regex."""
import json, random, re, sys
import jinja2
import tok

call = lambda i, name, **a: {"id": i, "type": "function", "function": {"name": name, "arguments": a}}
tool = lambda name, props, **k: {"type": "function", "function": {"name": name, "description": f"Does \"{name}\" & <more>, é", "parameters": {"type": "object", "properties": props, **k}}}
TOOLS = [tool("get_weather", {"city": {"type": "string"}, "days": {"type": "integer", "default": 3}}, required=["city"]),
         tool("write_file", {"path": {"type": "string"}, "content": {"type": "string"}, "opts": {"type": "object", "x": [1.5, 1e-7, None, True, {}, []]}})]
U = lambda t: {"role": "user", "content": t}
CASES = [
    ([U("Hi")], None, "off"), ([U("Hi\n ")], None, "high"), ([U("olá 👋")], TOOLS, "low"), ([U("x")], TOOLS, "xhigh"),
    ([{"role": "system", "content": "Be brief."}, U([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]), {"role": "assistant", "content": " yes \n"}, U("more")], None, "high"),
    ([{"role": "developer", "content": "D"}, U("weather?"), {"role": "assistant", "content": None, "reasoning_content": "\nlook it up\n", "tool_calls": [
        call("a", "get_weather", city="Porto", days=2), call("b", "write_file", path="x", content="l1\nl2\n", opts={"k": [1, 2.0, "é"], "n": None})]},
      {"role": "tool", "tool_call_id": "b", "content": "written"}, {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "sun"}]}], TOOLS, "high"),
    ([U("q"), {"role": "assistant", "content": "", "tool_calls": [call("a", "get_weather"), call("b", "get_weather", city="P")]},
      {"role": "tool", "tool_call_id": "b", "content": "1"}, {"role": "tool", "content": "2"}, U("and?")], TOOLS, "off"),
]

if __name__ == "__main__":
    src = re.sub(r"\{%-? *(end)?generation *-?%\}", lambda m: "{%- if true -%}" if not m[1] else "{%- endif -%}", open(sys.argv[1]).read())
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
    def die(m): raise ValueError(m)
    env.globals["raise_exception"] = die
    t = env.from_string(src)
    chats = []
    for messages, tools, effort in CASES:
        want = t.render(messages=messages, tools=tools, reasoning_effort=effort, add_generation_prompt=True)
        api = json.loads(json.dumps(messages))
        for m in api:
            for c in m.get("tool_calls", []): c["function"]["arguments"] = json.dumps(c["function"]["arguments"])  # as the API has it
        chats.append({"messages": api, "tools": tools, "effort": effort, "text": want})
    vocab = json.load(open(sys.argv[2]))
    rnd, words = random.Random(1), [b for b in vocab["tokens"][:248044]]
    back = {c: b for b, c in tok.byte_chars().items()}
    texts = ["", " ", "  ", "\n", " \n \n  x", "a\r\n\r\n b", "I'M we'LL don't 'sx 'R 're's", "x  \t\n", "12 345,6.7e-8", "tab\tab", "  def f(x):\n\treturn  x  # ok\n\n\n", "日本語のテキスト、です。",
             "e\u0301 \u0301a \u0301", "नमस्ते दुनिया", "👨‍👩‍👧 ok\u00a0\u3000z", "=" * 70 + "\n" + "-" * 33, "a" * 300, "<|im_end|><think>", "\u2028x\x85y\x1cz", "ſ 'ſ K ½²"]
    for _ in range(150):
        texts.append(bytes(back[c] for w in rnd.choices(words, k=rnd.randint(1, 8)) for c in w).decode(errors="ignore"))
    enc, plain = tok.encoder(vocab), tok.encoder(vocab, control=False)
    for c in chats: c["ids"] = enc(c["text"])
    json.dump({"chats": chats, "texts": [[s, plain(s)] for s in texts]}, open("../tests/chat_cases.json", "w"), ensure_ascii=False)
