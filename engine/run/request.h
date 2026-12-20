// What the CLI is asked to do (commands.h has the commands), and picking the next token.
#pragma once
#include "qwen4.h"
#include <cstdint>
#include <string>
#include <vector>

struct sample_cfg { float temp = 0; int top_k = 0; float top_p = 1; uint64_t seed = 1; bool operator==(const sample_cfg &) const = default; };  // temp 0: greedy; top_k 0: all
constexpr sample_cfg next_pick(sample_cfg c) { if (c.temp > 0) c.seed += 0x9e3779b97f4a7c15; return c; }  // what sample() leaves behind
struct request {
    const char * pack = nullptr, * tokens = nullptr, * text = nullptr, * prompt = nullptr, * hot = nullptr, * prefixes = nullptr, * peer = nullptr, * draft = nullptr;
    const char * trace_blocks = nullptr;  // for a study: the attention blocks each generated token picks, per layer, into this file
    const char * miss_trace = nullptr;  // for a study: each expert's uses and misses in single tokens, appended to this file per run or head
    int port = 0, worker = 0, prefix_gib = 8;  // both ports 0: run the tokens or the text
    int first = 0;                             // only so many tokens of it; 0: all
    layer_range layers;
    int chunk = 0;
    float default_temp = 1.0f; const char * default_effort = "medium";  // the server's, for requests that do not say
    int n_predict = 128, n_ctx = 4096, cache_mib = 0, free_mib = 600, n_ahead = -1; float margin = 0.05f; bool graphs = true; sample_cfg sampling;
};

bool parse_args(int argc, char ** argv, request &, std::string & err);
bool check_request(int n_prompt, int n_predict, int n_ctx, std::string & err);  // before any token runs
int32_t sample(const float * logits, int n, sample_cfg &, std::string & err);    // -1 + err on a NaN logit; moves the seed on
std::string token_text(const std::string & token);                              // GPT-2's printable characters back to bytes
