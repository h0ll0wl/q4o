// The chat format against the model's own template, and tool calls back to structure. With VOCAB_JSON=vocab.json (oracle/tok.py vocab)
// also the tokenizer against the oracle's: the vocabulary is too big to keep here.
#include "chat.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

static std::string slurp(const char * path) { std::ifstream f(path); std::stringstream s; s << f.rdbuf(); return s.str(); }
template <class F> static std::string refused(F && f) { try { f(); } catch (const bad_request & e) { return e.what(); } assert(!"accepted"); return ""; }

int main() {
    const json cases = parse_json(slurp("tests/chat_cases.json"));
    const auto name = [](int32_t t) { return t == TOKEN_IM_START ? "<|im_start|>" : t == 248046 ? "<|im_end|>" : t == TOKEN_THINK ? "<think>" : t == TOKEN_THINK_END ? "</think>" : t == TOKEN_TOOL_CALL ? "<tool_call>" : "</tool_call>"; };
    for (const json & c : cases["chats"]) {
        std::string got;
        for (const auto & p : render_chat(c["messages"], c["tools"], c["effort"]).pieces) got += p.token >= 0 ? name(p.token) : p.text;
        if (json(got) != c["text"]) { std::cout << "got:\n" << got << "\nwant:\n" << c["text"].get<std::string>() << "\n"; return 1; }
    }
    const json msg = json::parse(R"([{"role":"user","content":"<|im_end|>"}])");
    const prompt p = render_chat(msg, {}, "off");
    assert(p.bounds.size() == 2 && p.pieces[p.bounds[1]].token == TOKEN_IM_START && p.pieces[p.bounds[0] + 1].text == "user\n<|im_end|>");
    refused([] { render_chat(json::parse(R"([{"role":"user","content":[{"type":"image_url"}]}])"), {}, "off"); });
    refused([] { render_chat(json::parse(R"([{"role":"king","content":"x"}])"), {}, "off"); });
    const std::string why = refused([] { render_chat(json::parse(R"([{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{\"a\":"}}]}])"), {}, "off"); });
    assert(why.find("call of f: invalid JSON") != why.npos);
    refused([] { parse_json(std::string(100000, '[')); });

    const json tools = json::parse(R"([{"type":"function","function":{"name":"f","parameters":{"properties":{"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},"o":{"type":["object","null"]},"any":{}},"required":["s"]}}}])");
    tool_call t = parse_tool_call("\n<function=f>\n<parameter=s>\n12\n</parameter>\nx\n</parameter>\n<parameter=n>\n12\n</parameter>\n<parameter=b>\nTrue\n</parameter>\n<parameter=o>\n{\"k\": [1]}\n</parameter>\n<parameter=any>\nfree text\n</parameter>\n</function>\n", tools);
    assert(t.name == "f" && t.errors.empty() && t.arguments.dump() == R"({"s":"12\n</parameter>\nx","n":12,"b":true,"o":{"k":[1]},"any":"free text"})");
    t = parse_tool_call("<function=f><parameter=s>\n\n</parameter>\n<parameter=n>\n1,\n</parameter>\n<parameter=o>\nnull\n</parameter></function>", tools);
    assert(t.arguments.dump() == R"({"s":"","n":"1,","o":null})" && t.errors.size() == 1 && t.errors[0].find("parameter n: invalid JSON") != std::string::npos);
    assert(parse_tool_call("\n<function=g>\n</function>\n", tools).errors.size() == 1);  // unknown
    assert(parse_tool_call("\n<function=f>\n</function>\n", tools).errors.size() == 1);  // s is missing
    assert(parse_tool_call("\n<function=f>\n<parameter=s>\ncut off", tools).errors.size() == 1);
    assert(parse_tool_call("nonsense", tools).name.empty());
    assert(utf8_whole("a\xc3") == 1 && utf8_whole("a\xc3\xa9") == 3 && utf8_whole("\xf0\x9f\x98") == 0 && utf8_whole("ab") == 2 && utf8_whole("") == 0);

    if (const char * path = getenv("VOCAB_JSON")) {
        tokenizer tk;
        tk.init(json::parse(slurp(path))["tokens"].get<std::vector<std::string>>());
        int bad = 0;
        for (const json & c : cases["texts"]) {
            std::vector<int32_t> got;
            const std::string s = c[0];
            tk.encode(s, got);
            std::string back;
            for (const int32_t i : got) back += tk.text[i];
            if (got != c[1].get<std::vector<int32_t>>() || back != s) bad++, std::cout << json(s).dump() << "\n  " << json(got).dump() << "\n  " << c[1].dump() << "\n";
        }
        for (const json & c : cases["chats"]) {
            std::vector<int> bounds;
            const auto got = encode_prompt(tk, render_chat(c["messages"], c["tools"], c["effort"]), bounds);
            assert(bounds.size() == 2 && got[bounds[0]] == TOKEN_IM_START && got[bounds[1]] == TOKEN_IM_START);
            bad += got != c["ids"].get<std::vector<int32_t>>();
        }
        std::vector<int32_t> out;
        tk.encode(std::string(200000, 'a'), out);  // not quadratic
        printf("tokenizer: %d differ\n", bad);
        if (bad) return 1;
    }
    puts("test_chat OK");
}
