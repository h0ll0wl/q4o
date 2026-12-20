#include "request.h"
#include "q4o_file.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

bool parse_args(int argc, char ** argv, request & r, std::string & err) {
    if (argc < 2 || argv[1][0] == '-') { err = "no model file"; return false; }
    r.pack = argv[1];
    for (int i = 2; i < argc; i += 2) {
        const std::string a = argv[i];
        if (i + 1 == argc) { err = a + " needs a value"; return false; }
        const char * v = argv[i + 1];
        if (a == "--tokens") { r.tokens = v; continue; }
        if (a == "--text") { r.text = v; continue; }
        if (a == "--prompt") { r.prompt = v; continue; }
        if (a == "--hot") { r.hot = v; continue; }
        if (a == "--trace-blocks") { r.trace_blocks = v; continue; }
        if (a == "--miss-trace") { r.miss_trace = v; continue; }
        if (a == "--prefixes") { r.prefixes = v; continue; }
        if (a == "--draft") { r.draft = v; continue; }
        if (a == "--peer") { r.peer = v; continue; }
        if (a == "--default-effort") { r.default_effort = v; if (std::string_view e = v; e == "none" || e == "low" || e == "medium" || e == "high") continue; err = a + ": none, low, medium or high, not " + v; return false; }
        if (a == "--layers") { if (parse_layers(v, r.layers)) continue; err = a + ": bad value " + v; return false; }
        char * end;
        const double d = strtod(v, &end);
        bool ok = end != v && *end == 0 && std::isfinite(d);
        const auto whole = [&](double lo, double hi) { ok = ok && d >= lo && d <= hi && d == std::floor(d); return ok ? d : 0; };
        if (a == "-n" || a == "--max-tokens") r.n_predict = (int) whole(1, 1 << 20);
        else if (a == "--first") r.first = (int) whole(1, 1 << 20);
        else if (a == "-c" || a == "--context") r.n_ctx = (int) whole(1, 1 << 20);
        else if (a == "--serve") r.port = (int) whole(1, 65535);
        else if (a == "--worker") r.worker = (int) whole(1, 65535);
        else if (a == "--chunk") r.chunk = (int) whole(128, 2048);
        else if (a == "--prefix-gib") r.prefix_gib = (int) whole(1, 1 << 12);
        else if (a == "--cache") r.cache_mib = (int) whole(0, 1 << 20);
        else if (a == "--free") r.free_mib = (int) whole(300, 1 << 20);
        else if (a == "--default-temp") ok = ok && d >= 0 && d <= 2, r.default_temp = (float) d;
        else if (a == "--ahead") r.n_ahead = (int) whole(0, 8);
        else if (a == "--margin") r.margin = (float) d;
        else if (a == "--graphs") r.graphs = whole(0, 1) != 0;
        else if (a == "--top-k") r.sampling.top_k = (int) whole(0, 1 << 30);
        else if (a == "--seed") r.sampling.seed = (uint64_t) whole(0, 9007199254740992.0);
        else if (a == "--temp") ok = ok && d >= 0, r.sampling.temp = (float) d;
        else if (a == "--top-p") ok = ok && d > 0 && d <= 1, r.sampling.top_p = (float) d;
        else { err = "unknown option " + a; return false; }
        if (!ok) { err = a + ": bad value " + v; return false; }
    }
    if (!!r.tokens + !!r.text + !!r.prompt + !!r.port + !!r.worker != 1) { err = "one of --tokens, --text, --prompt, --serve and --worker"; return false; }
    if (r.draft && !r.worker) { err = "--draft is for a worker"; return false; }
    if (r.worker && r.peer) { err = "a worker has no --peer"; return false; }
    return true;
}

bool check_request(int n_prompt, int n_predict, int n_ctx, std::string & err) {
    if (n_prompt < 1) { err = "the prompt is empty"; return false; }
    if (n_predict < 0 || (int64_t) n_prompt + n_predict > n_ctx) {
        err = std::to_string(n_prompt) + " prompt tokens and " + std::to_string(n_predict) + " to predict do not fit a context of " + std::to_string(n_ctx);
        return false;
    }
    return true;
}

int32_t sample(const float * logits, int n, sample_cfg & c, std::string & err) {
    // The two scans over the logits are all the host does between two steps (on a board, 248320 logits scalar: 0.4 ms greedy, 0.6 sampled).
    // Four vectors of four lanes, 16 bytes each (wider ones are split badly), whose compares do not wait for each other: each lane keeps its
    // best and the first place of it
    constexpr int V = 4, L = 4 * V;
    typedef float f4 __attribute__((vector_size(16)));
    typedef int32_t i4 __attribute__((vector_size(16)));
    const int whole = n / L * L;
    f4 best4[V], x[V];
    i4 at4[V], place[V], bad4[V];
#pragma GCC unroll 4
    for (int k = 0; k < V; k++) best4[k] = f4{} - INFINITY, place[k] = at4[k] = i4{0, 1, 2, 3} + 4 * k, bad4[k] = i4{};
    for (int i = 0; i < whole; i += L) {
        memcpy(x, logits + i, sizeof x);
#pragma GCC unroll 4
        for (int k = 0; k < V; k++) {
            const i4 more = x[k] > best4[k];
            bad4[k] |= x[k] != x[k];
            best4[k] = more ? x[k] : best4[k], at4[k] = more ? place[k] : at4[k], place[k] += L;
        }
    }
    float lane[L];
    int at[L], bad[L];
    memcpy(lane, best4, sizeof lane), memcpy(at, at4, sizeof at), memcpy(bad, bad4, sizeof bad);
    float peak = -INFINITY;
    int top = 0;
    bool nan = false;
    for (int j = 0; j < L && whole; j++) if (lane[j] > peak || (lane[j] == peak && at[j] < top) || j == 0) peak = lane[j], top = at[j];
    for (int j = 0; j < L; j++) nan |= bad[j];
    for (int i = whole; i < n; i++) {
        nan |= logits[i] != logits[i];
        if (logits[i] > peak || (i == 0 && !whole)) peak = logits[i], top = i;  // after the lanes' places: the lowest id on a tie stays
    }
    if (nan) { err = "logit " + std::to_string(std::find_if(logits, logits + n, [](float x) { return x != x; }) - logits) + " is not a number"; return -1; }
    if (c.temp <= 0) return top;
    const auto better = [&](int a, int b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; };
    std::vector<int32_t> o(c.top_k > 0 && c.top_k < n ? c.top_k : n);
    std::iota(o.begin(), o.end(), 0);
    if ((int) o.size() < n) {  // a heap with the worst of the best so far on top: nearly every token fails the first comparison
        std::make_heap(o.begin(), o.end(), better);
        float worst = logits[o[0]];
        const auto take = [&](int i) {
            if (!(logits[i] > worst)) return;
            std::pop_heap(o.begin(), o.end(), better), o.back() = i, std::push_heap(o.begin(), o.end(), better);
            worst = logits[o[0]];
        };
        int i = (int) o.size();
        for (; i + L <= n; i += L) {
            memcpy(x, logits + i, sizeof x);
            const i4 more = (x[0] > worst) | (x[1] > worst) | (x[2] > worst) | (x[3] > worst);  // nearly every block has none
            int64_t two[2];
            memcpy(two, &more, sizeof two);
            if (two[0] | two[1]) for (int j = 0; j < L; j++) take(i + j);
        }
        for (; i < n; i++) take(i);
    }
    std::sort(o.begin(), o.end(), better);
    std::vector<double> p(o.size());
    double sum = 0, kept = 0;
    for (size_t i = 0; i < o.size(); i++) sum += p[i] = std::exp(((double) logits[o[i]] - logits[top]) / c.temp);
    size_t m = 0;
    while (m < p.size() && (m == 0 || kept < c.top_p * sum)) kept += p[m++];
    c = next_pick(c);
    // Each token has its own noise (the Gumbel trick: the same distribution as one draw over all). So the guess, from other logits but the same
    // seed, nearly always picks the same token when the two distributions are close
    int best = 0;
    double most = -INFINITY;
    for (size_t i = 0; i < m; i++) {
        uint64_t z = c.seed + 0xd1342543de82ef95 * (uint64_t) (1 + (n == N_DRAFT ? draft_token(o[i]) : o[i]));  // splitmix64
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9, z = (z ^ z >> 27) * 0x94d049bb133111eb, z ^= z >> 31;
        const double u = ((double) (z >> 11) + 0.5) * 0x1p-53, score = std::log(p[i]) - std::log(-std::log(u));
        if (score > most) most = score, best = o[i];
    }
    return best;
}

std::string token_text(const std::string & t) {
    // printable bytes stand for themselves; the other 68 are the characters from U+0100 on, in order
    const auto plain = [](int b) { return (b >= 33 && b < 127) || (b >= 161 && b < 173) || b >= 174; };
    std::string out;
    for (size_t i = 0; i < t.size(); i++) {
        const uint8_t a = (uint8_t) t[i];
        int cp = a;
        if ((a & 0xe0) == 0xc0 && i + 1 < t.size()) cp = (a & 31) << 6 | (t[++i] & 63);
        if (cp >= 256) {
            int k = cp - 256, b = 0;
            for (; b < 256; b++) if (!plain(b) && k-- == 0) break;
            cp = b;
        }
        out += (char) cp;
    }
    return out;
}
