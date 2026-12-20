#include "chat.h"
#include <algorithm>

constexpr int MAX_DEPTH = 64;

json parse_json(std::string_view text) {
    try {
        return json::parse(text, [](int depth, json::parse_event_t, json &) { if (depth > MAX_DEPTH) throw bad_request("nested too deep"); return true; });
    } catch (const json::exception & e) { throw bad_request(std::string("invalid JSON: ") + e.what()); }
}

static void write_json(const json & j, std::string & out) {
    if (j.is_object()) {
        out += '{';
        for (bool first = true; const auto & [k, v] : j.items()) out += first ? "" : ", ", out += json(k).dump(), out += ": ", write_json(v, out), first = false;
        out += '}';
    } else if (j.is_array()) {
        out += '[';
        for (bool first = true; const auto & v : j) out += first ? "" : ", ", write_json(v, out), first = false;
        out += ']';
    } else {
        out += j.dump();
    }
}
std::string python_json(const json & j) { std::string s; write_json(j, s); return s; }

static std::string_view trim(std::string_view s) {
    const char * space = " \t\n\v\f\r\x1c\x1d\x1e\x1f";
    const size_t a = s.find_first_not_of(space);
    return a == s.npos ? std::string_view() : s.substr(a, s.find_last_not_of(space) - a + 1);
}

void prompt::add(std::string_view text) {
    if (text.empty()) return;
    if (pieces.empty() || pieces.back().token >= 0 || (!bounds.empty() && bounds.back() == pieces.size())) pieces.push_back({-1, {}});
    pieces.back().text += text;
}

static const json & get(const json & o, const char * key) {
    static const json none;
    const auto i = o.find(key);
    return i == o.end() ? none : *i;
}

static std::string text_of(const json & content) {
    if (content.is_string()) return content;
    if (content.is_null()) return "";
    if (!content.is_array()) return python_json(content);
    std::string s;
    for (const json & part : content) {
        if (part.is_string()) { s += part.get_ref<const std::string &>(); continue; }
        if (!part.is_object() || get(part, "type") != "text") throw bad_request("this model is text only: a content part must have the type text");
        if (const json & t = get(part, "text"); t.is_string()) s += t.get_ref<const std::string &>();
    }
    return s;
}

static void add_tools(prompt & p, const json & tools) {
    p.add("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const json & tool : tools) {
        if (!tool.is_object()) throw bad_request("a tool must be an object");
        const bool wrapped = tool.contains("function");
        if (!get(wrapped ? tool["function"] : tool, "name").is_string()) throw bad_request("a tool needs a function with a name");
        p.add(python_json(wrapped && get(tool, "type") == "function" ? tool : json{{"type", "function"}, {"function", wrapped ? tool["function"] : tool}}));
        p.add("\n");
    }
    p.add("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    p.add(TOKEN_TOOL_CALL);
    p.add("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    p.add(TOKEN_TOOL_CALL_END);
}

static void add_call(prompt & p, const json & call) {
    if (!call.is_object()) throw bad_request("a tool call must be an object");
    const json & f = get(call, "function").is_object() ? call["function"] : call;
    if (!get(f, "name").is_string()) throw bad_request("a tool call needs a name");
    json args = get(f, "arguments");
    if (args.is_string()) {  // as the API has it; the template wants the object
        const std::string s = args;
        try { args = trim(s).empty() ? json() : parse_json(s); }
        catch (const bad_request & e) { throw bad_request("arguments of the call of " + f["name"].get<std::string>() + ": " + e.what()); }
    }
    if (!args.is_null() && !args.is_object()) throw bad_request("arguments of a tool call must be a JSON object");
    p.add(TOKEN_TOOL_CALL);
    p.add("\n<function=" + f["name"].get<std::string>() + ">\n");
    if (args.is_object()) for (const auto & [k, v] : args.items()) p.add("<parameter=" + k + ">\n" + (v.is_string() ? v.get<std::string>() : python_json(v)) + "\n</parameter>\n");
    p.add("</function>\n");
    p.add(TOKEN_TOOL_CALL_END);
}

// Results of one round of calls go in the order of the calls, if every one names its call.
static std::vector<const json *> in_order(const json & messages) {
    std::vector<const json *> out;
    std::vector<std::string> calls;
    std::vector<std::pair<int, const json *>> run;
    const auto flush = [&] {
        if (std::all_of(run.begin(), run.end(), [](const auto & r) { return r.first >= 0; })) std::stable_sort(run.begin(), run.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        for (const auto & r : run) out.push_back(r.second);
        run.clear();
    };
    for (const json & m : messages) {
        if (!m.is_object() || !get(m, "role").is_string()) throw bad_request("a message must be an object with a role");
        if (get(m, "role") == "tool") {
            const json & id = get(m, "tool_call_id");
            const auto i = id.is_string() ? std::find(calls.begin(), calls.end(), id.get<std::string>()) : calls.end();
            run.push_back({i == calls.end() ? -1 : (int) (i - calls.begin()), &m});
            continue;
        }
        flush();
        if (get(m, "role") == "assistant") {
            calls.clear();
            if (get(m, "tool_calls").is_array()) for (const json & c : m["tool_calls"]) if (c.is_object() && get(c, "id").is_string()) calls.push_back(c["id"]);
        }
        out.push_back(&m);
    }
    flush();
    return out;
}

prompt render_chat(const json & messages, const json & tools, const std::string & effort) {
    if (!messages.is_array() || messages.empty()) throw bad_request("messages must be a list with at least one message");
    if (!tools.is_null() && !tools.is_array()) throw bad_request("tools must be a list");
    prompt p;
    p.add(TOKEN_IM_START);
    p.add("system\nReasoning effort is set to " + effort + ".");
    if (!tools.empty()) p.add("\n\n"), add_tools(p, tools);
    p.add(TOKEN_IM_END);
    p.add("\n");
    bool head = true;  // still in the part that other conversations of the same client share
    for (const json * m : in_order(messages)) {
        std::string role = (*m)["role"];
        if (role == "developer") role = "system";
        if (head && role != "system") p.bounds.push_back(p.pieces.size()), head = false;
        p.add(TOKEN_IM_START);
        if (role == "system" || role == "user") {
            p.add(role + "\n" + text_of(get(*m, "content")));
            p.add(TOKEN_IM_END);
        } else if (role == "assistant") {
            p.add("assistant\n");
            p.add(TOKEN_THINK);
            p.add(trim(text_of(get(*m, m->contains("reasoning_content") ? "reasoning_content" : "reasoning"))));
            p.add(TOKEN_THINK_END);
            p.add(trim(text_of(get(*m, "content"))));
            if (const json & calls = get(*m, "tool_calls"); calls.is_array()) for (const json & c : calls) add_call(p, c);
            p.add(TOKEN_IM_END);
        } else if (role == "tool") {
            p.add("tool\n" + text_of(get(*m, "content")) + "\n");
            p.add(TOKEN_IM_END);
        } else {
            throw bad_request("unknown role " + role + ": it must be system, developer, user, assistant or tool");
        }
        p.add("\n");
    }
    p.bounds.push_back(p.pieces.size());
    p.add(TOKEN_IM_START);
    p.add("assistant\n");
    p.add(TOKEN_THINK);
    if (effort == "off") p.add(TOKEN_THINK_END);
    return p;
}

std::vector<int32_t> encode_prompt(const tokenizer & tk, const prompt & p, std::vector<int> & bounds) {
    std::vector<int32_t> out;
    bounds.clear();
    for (size_t i = 0; i <= p.pieces.size(); i++) {
        if (std::find(p.bounds.begin(), p.bounds.end(), i) != p.bounds.end()) bounds.push_back((int) out.size());
        if (i == p.pieces.size()) break;
        if (p.pieces[i].token >= 0) out.push_back(p.pieces[i].token);
        else tk.encode(p.pieces[i].text, out);
    }
    return out;
}

// Whether the schema allows a type, and whether it says anything about types at all
static bool allows(const json & schema, const char * type, bool & says) {
    const json & t = get(schema, "type");
    says = t.is_string() || t.is_array();
    return t.is_string() ? t == type : t.is_array() && std::find(t.begin(), t.end(), type) != t.end();
}

tool_call parse_tool_call(std::string_view s, const json & tools) {
    tool_call c;
    constexpr std::string_view F = "<function=", P = "<parameter=", END = "\n</parameter>";
    const size_t f = s.find(F), g = f == s.npos ? f : s.find('>', f);
    if (g == s.npos) { c.errors.push_back("a tool call without <function=...>"); return c; }
    c.name = trim(s.substr(f + F.size(), g - f - F.size()));
    const json * props = nullptr, * required = nullptr;
    bool known = false;
    for (const json & t : tools) {
        const json & fn = t.contains("function") ? t["function"] : t;
        if (get(fn, "name") != c.name) continue;
        known = true;
        const json & params = get(fn, "parameters");
        if (params.is_object() && get(params, "properties").is_object()) props = &params["properties"];
        if (params.is_object() && get(params, "required").is_array()) required = &params["required"];
    }
    if (!known) c.errors.push_back("there is no tool " + c.name);

    s.remove_prefix(g + 1);
    for (size_t at; (at = s.find(P)) != s.npos;) {
        const size_t k = s.find('>', at);
        if (k == s.npos) { c.errors.push_back(c.name + ": a parameter without an end"); break; }
        const std::string key(s.substr(at + P.size(), k - at - P.size()));
        s.remove_prefix(k + 1);
        if (s.starts_with("\n")) s.remove_prefix(1);
        // the value ends where another parameter or the end of the function follows, so it may hold </parameter> itself
        const bool none = s.starts_with(END.substr(1));
        size_t end = none ? 0 : s.find(END), skip = END.size() - none;
        while (end != s.npos) {
            const std::string_view rest = trim(s.substr(end + skip));
            if (rest.empty() || rest.starts_with(P) || rest.starts_with("</function>")) break;
            end = s.find(END, end + 1), skip = END.size();
        }
        if (end == s.npos) c.errors.push_back(c.name + ": parameter " + key + " has no end"), end = s.size(), skip = 0;
        const std::string value(s.substr(0, end));
        s.remove_prefix(end + skip);

        const json & schema = props ? get(*props, key.c_str()) : json();
        bool says = false;
        const bool text = schema.is_object() && allows(schema, "string", says);
        if (props && schema.is_null()) c.errors.push_back(c.name + ": there is no parameter " + key);
        c.arguments[key] = value;
        if (text && !(value == "null" && allows(schema, "null", says))) continue;
        try {
            const std::string_view v = trim(value);
            c.arguments[key] = v == "True" ? json(true) : v == "False" ? json(false) : v == "None" ? json() : parse_json(v);  // Python's words happen
        } catch (const bad_request & e) {
            if (says) c.errors.push_back(c.name + ": parameter " + key + ": " + e.what());
        }
    }
    if (required) for (const json & r : *required) if (r.is_string() && !c.arguments.contains(r.get<std::string>())) c.errors.push_back(c.name + ": parameter " + r.get<std::string>() + " is missing");
    return c;
}
