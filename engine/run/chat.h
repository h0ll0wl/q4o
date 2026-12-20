// Qwen4's chat format: OpenAI-style messages and tools to a prompt, and what the model writes back to content, reasoning and tool calls.
// The same text as the template in the GGUF gives (tests/test_chat.cpp), except that text from messages never becomes a control token.
#pragma once
#include "json.hpp"
#include "qwen4.h"
#include "tokenizer.h"
#include <stdexcept>

using json = nlohmann::ordered_json;  // the order of the keys is part of the prompt
struct bad_request : std::runtime_error { using std::runtime_error::runtime_error; };

enum : int32_t { TOKEN_IM_START = 248045, TOKEN_TOOL_CALL = 248058, TOKEN_TOOL_CALL_END = 248059, TOKEN_THINK = 248068, TOKEN_THINK_END = 248069 };

struct prompt {
    struct piece { int32_t token; std::string text; };  // token -1: text
    std::vector<piece> pieces;
    std::vector<size_t> bounds;                          // after how many pieces the system part, and the last message, end
    void add(std::string_view text);
    void add(int32_t token) { pieces.push_back({token, {}}); }
};
// effort: what the template knows: off, low, high, xhigh. Throws bad_request
prompt render_chat(const json & messages, const json & tools, const std::string & effort);
// Ids, and the bounds as numbers of ids
std::vector<int32_t> encode_prompt(const tokenizer &, const prompt &, std::vector<int> & bounds);

json parse_json(std::string_view text);   // throws bad_request, also when it is nested too deep to handle
std::string python_json(const json &);    // as Python's json.dumps(ensure_ascii=False) writes it, which the model was trained on

struct tool_call { std::string name; json arguments = json::object(); std::vector<std::string> errors; };
// The text between <tool_call> and </tool_call>. Values are typed by the tool's schema; one that does not fit stays a string and is
// reported. An empty name: not a call at all.
tool_call parse_tool_call(std::string_view text, const json & tools);
