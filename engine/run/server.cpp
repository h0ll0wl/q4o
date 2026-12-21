// OpenAI-style chat completions over HTTP. One generation at a time, a short queue. For a LAN: no authentication.
#include "server.h"
#include "chat.h"
#include "httplib.h"
#include "state.h"
#include "watchdog.h"
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <mutex>
#include <random>
#include <thread>

constexpr const char * MODEL = "qwen4-35b-a3b";
constexpr int MAX_WAITING = 4;
constexpr int MIN_SNAPSHOT = 64;  // tokens: fewer are computed again faster than they are worth a file
using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

struct turnstile {  // in the order they came
    std::mutex m;
    std::condition_variable cv;
    uint64_t next = 0, serving = 0;
    bool enter() {
        std::unique_lock l(m);
        if (next - serving > MAX_WAITING) return false;
        const uint64_t mine = next++;
        cv.wait(l, [&] { return serving == mine; });
        return true;
    }
    void leave() { { std::lock_guard l(m); serving++; } cv.notify_all(); }
    int inside() { std::lock_guard l(m); return (int) (next - serving); }
};

struct job {
    std::vector<int32_t> tok;
    std::vector<int> bounds;       // where to keep the state
    json tools;
    sample_cfg sampling;
    int n_max = 0, think_max = 0;
    bool think = false, calls = false, one_call = false, stream = false, usage = false;
    std::vector<int32_t> must;     // what the answer has to start with: a call, if tool_choice asks for one
    std::string id, effort;
    int64_t created = 0;
};
struct outcome { std::string finish = "stop"; int n_out = 0, n_think = 0, n_cached = 0; double t_prompt = 0, t_out = 0; };

struct server {
    q4o_ctx * c = nullptr;
    float default_temp = 1.0f;
    std::string default_effort = "medium";
    tokenizer tk;
    prefix_store prefixes;
    bool keep = false;
    std::string hot;
    turnstile gate;
    std::atomic<bool> stopping{false};
    // for /metrics; written by whoever holds the gate
    std::atomic<int64_t> n_done{0}, n_failed{0}, n_refused{0}, n_prompt{0}, n_cached{0}, n_out{0}, n_calls{0}, n_bad_calls{0}, used{0}, missed{0}, bytes{0};
    std::atomic<int64_t> far_mem{0}, far_low{0}, far_used{0}, far_missed{0}, far_bytes{0};  // the other board, when the last request began
    std::atomic<double> prompt_s{0}, out_s{0}, last_prompt{0}, last_out{0};
    std::atomic<bool> broken{false};
};

static std::string random_id(const char * prefix) {
    static std::atomic<uint64_t> n{std::random_device{}()};
    char s[48];
    snprintf(s, sizeof s, "%s%08lx%08x", prefix, (unsigned long) ++n, std::random_device{}());
    return s;
}

// ---------------------------------------------------------------- the request

static double number(const json & r, const char * key, double otherwise, double lo, double hi, bool whole = false) {
    const auto i = r.find(key);
    if (i == r.end() || i->is_null()) return otherwise;
    const double d = i->is_number() ? i->get<double>() : NAN;
    if (!(d >= lo && d <= hi) || (whole && d != std::floor(d))) throw bad_request(std::string(key) + " must be " + (whole ? "a whole number" : "a number") + " from " + json(lo).dump() + " to " + json(hi).dump());
    return d;
}
static bool flag(const json & r, const char * key, bool otherwise) {
    const auto i = r.find(key);
    if (i == r.end() || i->is_null()) return otherwise;
    if (!i->is_boolean()) throw bad_request(std::string(key) + " must be true or false");
    return *i;
}

static job parse_request(const server & s, const std::string & body) {
    const json r = parse_json(body);
    if (!r.is_object()) throw bad_request("the body must be a JSON object");
    job j;
    // what would change the answer and is not there is refused, not ignored
    for (const char * k : {"stop", "logprobs", "logit_bias", "functions"}) if (const json v = r.value(k, json()); !v.is_null() && v != false && !(v.is_structured() && v.empty())) throw bad_request(std::string(k) + " is not supported");
    for (const char * k : {"frequency_penalty", "presence_penalty"}) if (number(r, k, 0, -2, 2) != 0) throw bad_request(std::string(k) + " is not supported");
    if (number(r, "n", 1, 1, 128, true) != 1) throw bad_request("n must be 1");
    if (const json f = r.value("response_format", json()); !f.is_null() && !(f.is_object() && f.value("type", json()) == "text")) throw bad_request("response_format can only be text");

    std::string effort = s.default_effort;
    if (const json e = r.value("reasoning_effort", json()); e.is_string()) effort = e;
    else if (!e.is_null()) throw bad_request("reasoning_effort must be none, low, medium or high");
    const struct { const char * name, * model; int budget; } EFFORTS[] = {{"none", "off", 0}, {"low", "low", 512}, {"medium", "high", 2048}, {"high", "high", 8192}};
    const auto e = std::find_if(std::begin(EFFORTS), std::end(EFFORTS), [&](const auto & x) { return effort == x.name; });
    if (e == std::end(EFFORTS)) throw bad_request("reasoning_effort must be none, low, medium or high");
    j.think = e->budget > 0, j.effort = effort;
    j.think_max = (int) number(r, "thinking_budget", e->budget, 0, 1 << 20, true);

    j.tools = r.value("tools", json());
    const json messages = r.value("messages", json());
    j.tok = encode_prompt(s.tk, render_chat(messages, j.tools, e->model), j.bounds);

    const json choice = r.value("tool_choice", json());
    const bool named = choice.is_object();
    j.calls = !j.tools.empty() && choice != "none";
    j.one_call = !flag(r, "parallel_tool_calls", true);
    if (named || choice == "required") {
        if (!j.calls) throw bad_request("tool_choice asks for a call, but there are no tools");
        std::string start = "\n<function=";
        if (named) {
            const json name = choice.value("function", json::object()).value("name", json());
            const auto known = [&](const json & t) { return t.value("function", t).value("name", json()) == name; };
            if (!name.is_string() || std::none_of(j.tools.begin(), j.tools.end(), known)) throw bad_request("tool_choice names no tool of this request");
            start += name.get<std::string>() + ">\n";
            j.one_call = true;
        }
        j.must.push_back(TOKEN_TOOL_CALL);
        s.tk.encode(start, j.must);
    } else if (!choice.is_null() && choice != "auto" && choice != "none") {
        throw bad_request("tool_choice must be none, auto, required or a function");
    }

    // the defaults are the model's own, from the GGUF
    j.sampling = {(float) number(r, "temperature", s.default_temp, 0, 2), (int) number(r, "top_k", 20, 0, N_VOCAB, true), (float) number(r, "top_p", 0.95, 0, 1), (uint64_t) number(r, "seed", -1, -0x1p53, 0x1p53, true)};
    if (!r.contains("seed") || r["seed"].is_null() || r["seed"].get<double>() == -1) j.sampling.seed = (uint64_t) std::random_device{}() << 32 | std::random_device{}();
    const int room = s.c->n_ctx - (int) j.tok.size();
    if (room < 1) throw bad_request("the prompt has " + std::to_string(j.tok.size()) + " tokens, the context is " + std::to_string(s.c->n_ctx));
    j.n_max = std::min(room, (int) number(r, r.contains("max_completion_tokens") ? "max_completion_tokens" : "max_tokens", room, 1, 1 << 30, true));
    j.stream = flag(r, "stream", false);
    if (const json o = r.value("stream_options", json()); o.is_object()) j.usage = flag(o, "include_usage", false);
    j.id = random_id("chatcmpl-");
    j.created = time(nullptr);
    return j;
}

// ---------------------------------------------------------------- the answer

using emit_fn = std::function<bool(const json &)>;  // a delta; null: nothing new, is the client still there? False: it is gone

// The prompt: go on from the longest prefix whose state is there, keep the state where the next request may want it.
static bool read_prompt(server & s, const job & j, std::vector<float> & logits, outcome & o, const emit_fn & emit, std::string & err) {
    q4o_ctx * c = s.c;
    const int n = (int) j.tok.size();
    if (c->far) {  // is the other board there, and where this one is? It may have been started again
        far_health h;
        if (c->far->call(M_HEALTH, 0, nullptr, 0, M_HEALTH, &h, sizeof h)) s.far_mem = h.mem_mib, s.far_low = h.low_mib, s.far_used = h.st.used, s.far_missed = h.st.missed, s.far_bytes = (int64_t) h.st.bytes;
        if (c->far->w.fd < 0 || h.n_past != c->n_past) q4o_reset(c);
    }
    const auto fits = [&] { return (int) c->hist.size() < n && std::equal(c->hist.begin(), c->hist.end(), j.tok.begin()); };
    const auto hashes = s.prefixes.hashes(j.tok);
    int below = n - 1;  // the last token must run: it gives the logits
    for (const prefix_store::entry * e; s.keep && (e = s.prefixes.longest(hashes, below)) && e->n > (fits() ? c->n_past : 0);) {
        below = e->n - 1;
        std::string why;
        if (s.prefixes.load(c, *e, j.tok, why)) break;
        fprintf(stderr, "q4o: %s\n", why.c_str());
    }
    if (!fits()) q4o_reset(c);
    o.n_cached = c->n_past;
    c->on_chunk = [&] { return emit(nullptr) && !s.stopping; };
    const auto off = std::shared_ptr<void>(nullptr, [c](void *) { c->on_chunk = nullptr; });
    while (c->n_past < n) {
        int to = n;
        for (const int b : j.bounds) if (b > c->n_past && b < to && b >= MIN_SNAPSHOT) to = b;
        if (!q4o_prefill(c, j.tok.data() + c->n_past, to - c->n_past, to == n ? logits.data() : nullptr)) { err = c->err; return false; }
        if (s.keep && c->n_past == to && to < n && to >= MIN_SNAPSHOT && std::find(j.bounds.begin(), j.bounds.end(), to) != j.bounds.end()) {
            if (std::string e; !s.prefixes.save(c, e)) fprintf(stderr, "q4o: %s\n", e.c_str());  // only the next request is slower
        }
        if (!emit(nullptr) || s.stopping) { o.finish = "gone"; return true; }
    }
    return true;
}

static bool generate(server & s, const job & j, const emit_fn & emit, outcome & o, std::string & err) {
    std::vector<float> logits(N_VOCAB);
    auto t0 = clk::now();
    if (!read_prompt(s, j, logits, o, emit, err)) return false;
    o.t_prompt = since(t0);
    if (o.finish == "gone") return true;
    t0 = clk::now();

    enum { THINK, ANSWER, CALL } in = j.think ? THINK : ANSWER;
    sample_cfg sampling = j.sampling;
    std::vector<int32_t> must = j.think ? std::vector<int32_t>() : j.must;  // tokens that come next whatever the logits say
    size_t forced = 0;
    std::string text;  // not sent yet: half a character, or a call that is not complete
    int n_calls = 0;
    const auto send = [&](bool all) {
        const size_t n = all ? text.size() : utf8_whole(text);
        if (!n) return true;
        const json d{{in == THINK ? "reasoning_content" : "content", text.substr(0, n)}};
        text.erase(0, n);
        return emit(d);
    };
    const auto finish_call = [&] {
        tool_call t = parse_tool_call(text, j.tools);
        json d = json::object();
        if (t.name.empty()) {
            d["content"] = "<tool_call>" + text + "</tool_call>";
        } else {
            d["tool_calls"] = json::array({{{"index", n_calls++}, {"id", random_id("call_")}, {"type", "function"}, {"function", {{"name", t.name}, {"arguments", t.arguments.dump(-1, ' ', false, json::error_handler_t::replace)}}}}});
            s.n_calls++;
        }
        if (!t.errors.empty()) d["tool_call_errors"] = t.errors, s.n_bad_calls++;
        text.clear();
        return emit(d);
    };

    bool there = true;
    o.finish = "length";
    while (o.n_out < j.n_max && there && !s.stopping) {
        int32_t t;
        if (forced < must.size()) t = must[forced++];
        else if (in == THINK && o.n_think >= j.think_max) t = TOKEN_THINK_END;
        else {
            if (in == THINK || (in == ANSWER && !j.calls)) logits[TOKEN_TOOL_CALL] = -INFINITY;
            if ((t = sample(logits.data(), N_VOCAB, sampling, err)) < 0) return false;
        }
        o.n_out++;
        if (t == TOKEN_IM_END || t == TOKEN_END_OF_TEXT) { o.finish = "stop"; break; }
        if (in == THINK && t == TOKEN_THINK_END) {
            there = send(true);
            in = ANSWER, must = j.must, forced = 0;
        } else if (in == ANSWER && t == TOKEN_TOOL_CALL) {
            there = send(true);
            in = CALL;
        } else if (in == CALL && t == TOKEN_TOOL_CALL_END) {
            there = finish_call();
            in = ANSWER;
            if (j.one_call) { o.finish = "stop"; break; }
        } else {
            o.n_think += in == THINK;
            text += s.tk.text[t];
            there = in == CALL ? emit(nullptr) : send(false);
        }
        s.c->how = sampling;
        if (o.n_out < j.n_max && !q4o_step(s.c, t, logits.data())) { err = s.c->err; return false; }
    }
    if (there && !text.empty()) there = in == CALL ? finish_call() : send(true);  // cut off in the middle
    if (!there || s.stopping) o.finish = "gone";
    else if (n_calls && o.finish == "stop") o.finish = "tool_calls";
    o.t_out = since(t0);
    return true;
}

static double short_double(float f) {  // the shortest decimal that reads back as this float, so the JSON says 0.3, not 0.30000001192092896
    char b[32];
    for (int p = 1; p <= 9; p++) { snprintf(b, sizeof b, "%.*g", p, f); if (strtof(b, nullptr) == f) return strtod(b, nullptr); }
    return f;
}
static json usage(const job & j, const outcome & o) {
    const int n = (int) j.tok.size();
    return {{"prompt_tokens", n}, {"completion_tokens", o.n_out}, {"total_tokens", n + o.n_out},
            {"prompt_tokens_details", {{"cached_tokens", o.n_cached}}}, {"completion_tokens_details", {{"reasoning_tokens", o.n_think}}},
            {"q4o_sampling", {{"temperature", short_double(j.sampling.temp)}, {"top_k", j.sampling.top_k}, {"top_p", short_double(j.sampling.top_p)}, {"reasoning_effort", j.effort}}}};  // what this request ran with, defaults included
}
static std::string dump(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }
static json error_json(const std::string & what, const char * type) { return {{"error", {{"message", what}, {"type", type}, {"param", nullptr}, {"code", nullptr}}}}; }
static void fail(httplib::Response & res, int status, const std::string & what, const char * type) { res.status = status; res.set_content(dump(error_json(what, type)), "application/json"); }

// With the gate held. `done` sends the last of the answer: the state is kept after it, so nobody waits for that.
static void run(server & s, const job & j, const emit_fn & emit, const std::function<void(const outcome &, const std::string & err)> & done) {
    outcome o;
    std::string err;
    const q4o_stats before = s.c->st;
    const bool ok = generate(s, j, emit, o, err);
    const q4o_stats & after = s.c->st;
    if (!ok) q4o_reset(s.c);
    s.broken = !ok;
    done(o, err);
    const int n_read = (int) j.tok.size() - o.n_cached;
    (ok ? s.n_done : s.n_failed)++;
    s.n_prompt += (int64_t) j.tok.size(), s.n_cached += o.n_cached, s.n_out += o.n_out;
    s.used += after.used - before.used, s.missed += after.missed - before.missed, s.bytes += (int64_t) (after.bytes - before.bytes);
    s.prompt_s = s.prompt_s + o.t_prompt, s.out_s = s.out_s + o.t_out;
    const bool whole = ok && o.finish != "gone";  // else the counts are of work not done
    if (whole && o.t_prompt > 0) s.last_prompt = n_read / o.t_prompt;
    if (whole && o.t_out > 0) s.last_out = o.n_out / o.t_out;
    fprintf(stderr, "%s: %zu prompt tokens, %d from a kept state, %.2f s (%.1f tok/s) | %d out, %d thinking, %.2f s (%.2f tok/s) | %s%s | lowest MemAvailable %d MiB\n", j.id.c_str(), j.tok.size(), o.n_cached, o.t_prompt,
            whole ? n_read / std::max(1e-9, o.t_prompt) : 0, o.n_out, o.n_think, o.t_out, whole ? o.n_out / std::max(1e-9, o.t_out) : 0, ok ? o.finish.c_str() : "FAILED: ", err.c_str(), watchdog_low_mib());
    if (ok && s.keep && s.c->n_past >= MIN_SNAPSHOT && !s.prefixes.save(s.c, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
    if (ok && !s.hot.empty() && !hot_save(s.c, s.hot, err)) fprintf(stderr, "q4o: %s\n", err.c_str());
}

static void chat(server & s, const httplib::Request & req, httplib::Response & res) {
    std::shared_ptr<job> j;
    try { j = std::make_shared<job>(parse_request(s, req.body)); }
    catch (const bad_request & e) { s.n_refused++; fprintf(stderr, "q4o: refused 400: %s\n", e.what()); return fail(res, 400, e.what(), "invalid_request_error"); }
    catch (const json::exception & e) { s.n_refused++; fprintf(stderr, "q4o: refused 400: %s\n", e.what()); return fail(res, 400, e.what(), "invalid_request_error"); }  // a field of the wrong kind
    if (!s.gate.enter()) { s.n_refused++; fprintf(stderr, "q4o: refused 503: busy: %d requests are waiting already\n", MAX_WAITING); res.set_header("Retry-After", "30"); return fail(res, 503, "busy: " + std::to_string(MAX_WAITING) + " requests are waiting already", "overloaded_error"); }
    const auto held = std::shared_ptr<void>(nullptr, [&s](void *) { s.gate.leave(); });

    if (!j->stream) {
        std::string content, reasoning;
        json calls = json::array(), errors = json::array();
        const auto emit = [&](const json & d) {
            if (d.contains("content")) content += d["content"].get<std::string>();
            if (d.contains("reasoning_content")) reasoning += d["reasoning_content"].get<std::string>();
            if (d.contains("tool_calls")) { json c = d["tool_calls"][0]; c.erase("index"); calls.push_back(c); }
            if (d.contains("tool_call_errors")) for (const json & e : d["tool_call_errors"]) errors.push_back(e);
            return !req.is_connection_closed();
        };
        // ponytail: here the client does wait for the state to be written, ~0.1 s; stream if it matters
        return run(s, *j, emit, [&](const outcome & o, const std::string & err) {
            if (!err.empty()) return fail(res, 500, err, "server_error");
            json m{{"role", "assistant"}, {"content", content.empty() && !calls.empty() ? json() : json(content)}};
            if (!reasoning.empty()) m["reasoning_content"] = reasoning;
            if (!calls.empty()) m["tool_calls"] = calls;
            if (!errors.empty()) m["tool_call_errors"] = errors;
            res.set_content(dump({{"id", j->id}, {"object", "chat.completion"}, {"created", j->created}, {"model", MODEL},
                                  {"choices", json::array({{{"index", 0}, {"message", m}, {"finish_reason", o.finish}}})}, {"usage", usage(*j, o)}}), "application/json");
        });
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider("text/event-stream", [&s, j, held](size_t, httplib::DataSink & sink) {
        const auto event = [&](const json & d) { const std::string t = "data: " + dump(d) + "\n\n"; return sink.write(t.data(), t.size()); };
        const auto part = [&](const json & choices) { return json{{"id", j->id}, {"object", "chat.completion.chunk"}, {"created", j->created}, {"model", MODEL}, {"choices", choices}}; };
        const auto delta = [&](const json & d, const json & finish) { return event(part(json::array({{{"index", 0}, {"delta", d}, {"finish_reason", finish}}}))); };
        auto last = clk::now();
        delta({{"role", "assistant"}, {"content", ""}}, nullptr);
        run(s, *j, [&](const json & d) {
            if (!d.is_null()) { last = clk::now(); return delta(d, nullptr); }
            if (since(last) < 5) return sink.is_writable();
            last = clk::now();
            return sink.write(": working\n\n", 11);  // a comment: clients and proxies give up on a silent connection
        }, [&](const outcome & o, const std::string & err) {
            if (!err.empty()) event(error_json(err, "server_error"));
            else {
                delta(json::object(), o.finish);
                if (j->usage) { json u = part(json::array()); u["usage"] = usage(*j, o); event(u); }
            }
            sink.write("data: [DONE]\n\n", 14);
            sink.done();
        });
        return true;
    });
}

static std::string metrics(server & s) {
    std::string out;
    const auto add = [&](const char * name, const char * type, double v, const char * help) {
        char b[320];
        snprintf(b, sizeof b, "# HELP q4o_%s %s\n# TYPE q4o_%s %s\nq4o_%s %.10g\n", name, help, name, type, name, v);
        out += b;
    };
    add("requests_total", "counter", s.n_done, "Finished generations.");
    add("requests_failed_total", "counter", s.n_failed, "Generations that ended in an error.");
    add("requests_refused_total", "counter", s.n_refused, "Bad requests, and those that found the queue full.");
    add("requests_active", "gauge", s.gate.inside(), "Running and waiting.");
    add("prompt_tokens_total", "counter", s.n_prompt, "Prompt tokens.");
    add("prompt_tokens_cached_total", "counter", s.n_cached, "Of those, taken from a kept state.");
    add("prompt_seconds_total", "counter", s.prompt_s, "Time spent on prompts.");
    add("output_tokens_total", "counter", s.n_out, "Generated tokens.");
    add("output_seconds_total", "counter", s.out_s, "Time spent generating.");
    add("last_prompt_tokens_per_second", "gauge", s.last_prompt, "Speed of the last prompt, without its kept part.");
    add("last_output_tokens_per_second", "gauge", s.last_out, "Speed of the last answer.");
    add("tool_calls_total", "counter", s.n_calls, "Tool calls written by the model.");
    add("tool_calls_invalid_total", "counter", s.n_bad_calls, "Those that did not fit their tool.");
    add("experts_used_total", "counter", s.used, "Experts needed, per layer.");
    add("experts_missed_total", "counter", s.missed, "Of those, read from the drive.");
    add("drive_read_bytes_total", "counter", s.bytes, "Expert bytes read.");
    add("mem_available_bytes", "gauge", 1048576.0 * mem_available_mib(), "MemAvailable now.");
    add("mem_available_lowest_bytes", "gauge", 1048576.0 * watchdog_low_mib(), "The lowest MemAvailable since the start.");
    if (!s.c->far) return out;
    add("worker_experts_used_total", "counter", s.far_used, "The other board, when the last request began: experts needed.");
    add("worker_experts_missed_total", "counter", s.far_missed, "The other board: of those, read from the drive.");
    add("worker_drive_read_bytes_total", "counter", s.far_bytes, "The other board: expert bytes read.");
    add("worker_mem_available_bytes", "gauge", 1048576.0 * s.far_mem, "The other board: MemAvailable.");
    add("worker_mem_available_lowest_bytes", "gauge", 1048576.0 * s.far_low, "The other board: the lowest MemAvailable since its start.");
    return out;
}

int serve(q4o_ctx * c, const request & r) {
    sigset_t sig;
    sigemptyset(&sig), sigaddset(&sig, SIGTERM), sigaddset(&sig, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sig, nullptr);  // before the server's threads exist: they inherit it
    server s;
    s.c = c;
    s.default_temp = r.default_temp, s.default_effort = r.default_effort;
    std::string err;
    {
        std::vector<std::string> vocab;
        if (!q4o_vocab(c->f, vocab)) { fprintf(stderr, "q4o: cannot read the vocabulary\n"); return 1; }
        s.tk.init(vocab);
    }
    if (r.hot) s.hot = r.hot;
    if (r.prefixes) {
        if (!s.prefixes.open(c, r.prefixes, (uint64_t) r.prefix_gib << 30, err)) { fprintf(stderr, "q4o: %s\n", err.c_str()); return 1; }
        s.keep = true;
    }

    httplib::Server http;
    http.set_payload_max_length(16 << 20);
    http.Post("/v1/chat/completions", [&](const httplib::Request & q, httplib::Response & a) { chat(s, q, a); });
    http.Get("/v1/models", [&](const httplib::Request &, httplib::Response & a) {
        a.set_content(dump({{"object", "list"}, {"data", json::array({{{"id", MODEL}, {"object", "model"}, {"created", 0}, {"owned_by", "local"}, {"context_length", c->n_ctx}}})}}), "application/json");
    });
    http.Get("/health", [&](const httplib::Request &, httplib::Response & a) {
        if (s.broken) a.status = 503;  // the last generation failed: a read or a NaN, see the log
        a.set_content(dump({{"status", s.broken ? "error" : "ok"}, {"active", s.gate.inside()}}), "application/json");
    });
    http.Get("/metrics", [&](const httplib::Request &, httplib::Response & a) { a.set_content(metrics(s), "text/plain; version=0.0.4"); });
    http.set_exception_handler([](const httplib::Request &, httplib::Response & a, std::exception_ptr e) {
        try { std::rethrow_exception(e); } catch (const std::exception & x) { fail(a, 500, x.what(), "server_error"); } catch (...) { fail(a, 500, "unknown error", "server_error"); }
    });
    http.set_error_handler([](const httplib::Request & q, httplib::Response & a) { if (a.body.empty()) fail(a, a.status, q.method + " " + q.path + ": " + httplib::status_message(a.status), "invalid_request_error"); });

    std::thread quit([&] { int n; sigwait(&sig, &n); s.stopping = true; http.stop(); });
    fprintf(stderr, "q4o: %s on port %d, context %d, slots %d %d %d, %zu kept states, of any weights\n", MODEL, r.port, c->n_ctx, c->n_slots[0], c->n_slots[1], c->n_slots[2], s.prefixes.all.size());
    const bool ok = http.listen("0.0.0.0", r.port);
    if (!ok && !s.stopping) fprintf(stderr, "q4o: cannot listen on port %d: %s\n", r.port, strerror(errno));
    if (!s.stopping) kill(getpid(), SIGTERM);  // lets the thread end
    quit.join();
    return ok ? 0 : 1;
}
