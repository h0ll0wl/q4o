#undef NDEBUG
#include "request.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

static bool parse(std::vector<const char *> a, request & r, std::string & err) {
    a.insert(a.begin(), "q4o");
    return parse_args((int) a.size(), (char **) a.data(), r, err);
}

// sample() before its scans went wide (39aa013): the new one must pick the same, to the token and the seed
static int32_t sample_was(const float * logits, int n, sample_cfg & c, std::string & err) {
    float peak = -INFINITY;  // two plain loops: the compiler makes the first one wide
    bool nan = false;
    for (int i = 0; i < n; i++) peak = std::max(peak, logits[i]), nan |= logits[i] != logits[i];
    if (nan) { err = "logit " + std::to_string(std::find_if(logits, logits + n, [](float x) { return x != x; }) - logits) + " is not a number"; return -1; }
    int top = 0;
    while (logits[top] != peak) top++;  // the lowest id on a tie
    if (c.temp <= 0) return top;
    const auto better = [&](int a, int b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; };
    std::vector<int32_t> o(c.top_k > 0 && c.top_k < n ? c.top_k : n);
    std::iota(o.begin(), o.end(), 0);
    if ((int) o.size() < n) {  // a heap with the worst of the best so far on top: nearly every token fails the first comparison
        std::make_heap(o.begin(), o.end(), better);
        for (int i = (int) o.size(); i < n; i++) {
            if (!(logits[i] > logits[o[0]])) continue;
            std::pop_heap(o.begin(), o.end(), better), o.back() = i, std::push_heap(o.begin(), o.end(), better);
        }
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

int main() {
    std::string err;
    // greedy: the largest, the lowest id on a tie
    const float tie[5] = {1, 3, 2, 3, 0};
    sample_cfg g;
    assert(sample(tie, 5, g, err) == 1);
    sample_cfg k1{1.0f, 1, 1.0f, 7};
    for (int i = 0; i < 50; i++) assert(sample(tie, 5, k1, err) == 1);
    const float p[3] = {std::log(0.6f), std::log(0.3f), std::log(0.1f)};
    sample_cfg half{1.0f, 0, 0.5f, 7};
    for (int i = 0; i < 200; i++) assert(sample(p, 3, half, err) == 0);
    sample_cfg a{1.0f, 0, 1.0f, 42}, b = a;
    int count[3] = {};
    for (int i = 0; i < 100; i++) assert(sample(p, 3, a, err) == sample(p, 3, b, err));
    for (int i = 0; i < 20000; i++) count[sample(p, 3, a, err)]++;
    assert(std::abs(count[0] - 12000) < 400 && std::abs(count[2] - 2000) < 250);
    // the best k of many, with ties: the first ids win, best first
    std::vector<float> many(5000);
    for (size_t i = 0; i < many.size(); i++) many[i] = (float) (i * 7919 % 613) / 100;
    std::vector<int> order(many.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int) i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return many[x] > many[y]; });
    sample_cfg k20{1.0f, 20, 1.0f, 5};
    std::vector<int> seen(many.size());
    for (int i = 0; i < 5000; i++) seen[sample(many.data(), (int) many.size(), k20, err)]++;
    for (size_t i = 0; i < order.size(); i++) assert((seen[order[i]] > 0) == (i < 20));
    const float bad[3] = {1, NAN, 2};
    assert(sample(bad, 3, g, err) == -1 && !err.empty() && sample(bad, 3, a, err) == -1);

    // test_refuses_long_prompt
    assert(!check_request(4000, 200, 4096, err) && err.find("4096") != std::string::npos);
    assert(check_request(4000, 96, 4096, err) && !check_request(0, 10, 4096, err) && !check_request(10, -1, 4096, err));

    request r;
    assert(parse({"m.q4o", "--tokens", "t", "-n", "5", "-c", "512", "--temp", "0.7", "--top-k", "20", "--top-p", "0.9", "--seed", "3"}, r, err));
    assert(r.n_predict == 5 && r.n_ctx == 512 && r.sampling.top_k == 20 && std::fabs(r.sampling.temp - 0.7f) < 1e-6 && r.sampling.seed == 3);
    request q;
    assert(!parse({"m.q4o"}, q, err) && !parse({"m.q4o", "--tokens"}, q, err) && !parse({"m.q4o", "--tokens", "t", "-n", "5x"}, q, err));
    assert(!parse({"m.q4o", "--tokens", "t", "--nope", "1"}, q, err) && !parse({"m.q4o", "--tokens", "t", "--top-p", "1.5"}, q, err));
    assert(!parse({"m.q4o", "--tokens", "t", "--temp", "-1"}, q, err) && !parse({"m.q4o", "--tokens", "t", "--temp", "nan"}, q, err));

    request w, h;
    assert(parse({"m.q4o", "--layers", "0-19", "--worker", "8090"}, w, err) && w.layers.last == 19 && parse({"m.q4o", "--peer", "worker:8090", "--serve", "8080"}, h, err));
    assert(!parse({"m.q4o", "--worker", "8090", "--serve", "8080"}, q, err) && !parse({"m.q4o", "--worker", "8090", "--peer", "x:1"}, q, err) && !parse({"m.q4o", "--tokens", "t", "--layers", "9"}, q, err));

    assert(token_text("\u0120to") == " to" && token_text("\u010a") == "\n" && token_text("caf\u00c3\u00a9") == "caf\u00e9");
    assert(token_text("<|im_end|>") == "<|im_end|>");
    std::mt19937 rng(9);
    for (int t = 0; t < 4000; t++) {
        const int n = t % 3 ? 1 + (int) (rng() % 40) : 248320;
        std::vector<float> l(n);
        const int kind = t % 7;
        for (float & x : l) x = kind == 0 ? (float) (rng() % 4) : kind == 1 ? -INFINITY : std::normal_distribution<float>(0, 3)(rng);  // ties, all -inf
        if (kind == 2) l[rng() % n] = NAN;
        if (kind == 3) l[n - 1] = 1e9f;  // the peak in the tail
        const sample_cfg cs[] = {{}, {1.0f, 20, 0.95f, rng()}, {0.3f, 1, 1.0f, rng()}, {1.0f, 0, 0.9f, rng()}, {0.7f, (int) (rng() % 50), 1.0f, rng()}};
        for (sample_cfg a : cs) {
            if (n == 248320 && a.top_k == 0 && a.temp > 0) continue;  // the whole vocabulary sorted: slow, and the scans are the same
            sample_cfg b = a;
            std::string e1, e2;
            assert(sample(l.data(), n, a, e1) == sample_was(l.data(), n, b, e2) && a == b && e1 == e2);
        }
    }
    puts("test_request OK");
}
