#undef NDEBUG
#include "logits.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unistd.h>

// A base file as llama-perplexity writes it: log p = scale * q + min, for the second half of each chunk.
int main() {
    char path[] = "/tmp/q4o-logits-XXXXXX";
    FILE * f = fdopen(mkstemp(path), "wb");
    const uint32_t n_ctx = 8;
    const int nv = 5, n_chunk = 2;
    const float lp[2][5] = {{std::log(0.5f), std::log(0.25f), std::log(0.125f), std::log(0.0625f), std::log(0.0625f)},
                            {std::log(0.1f), std::log(0.6f), std::log(0.1f), std::log(0.1f), std::log(0.1f)}};
    fwrite("_logits_", 8, 1, f), fwrite(&n_ctx, 4, 1, f), fwrite(&nv, 4, 1, f), fwrite(&n_chunk, 4, 1, f);
    for (int32_t t = 0; t < 16; ++t) fwrite(&t, 4, 1, f);
    for (int c = 0; c < n_chunk; ++c) {
        for (int i = 0; i < 3; ++i) {  // positions 4, 5, 6
            const float * p = lp[(c + i) % 2];
            const float mn = p[0] < p[4] ? p[0] : p[4], mx = p[0] > p[1] ? p[0] : p[1];
            const float head[2] = {(mx - mn) / 65535.f, mn};
            uint16_t q[6] = {};
            for (int v = 0; v < nv; ++v) q[v] = (uint16_t) std::lround((p[v] - mn) / head[0]);
            fwrite(head, 4, 2, f), fwrite(q, 2, 6, f);
        }
    }
    fclose(f);

    kld_base b;
    std::string err;
    assert(kld_open(path, b, err) && b.n_ctx == 8 && b.n_vocab == 5 && b.n_chunk == 2 && b.tokens[9] == 9 && b.first() == 4 && b.n_rows() == 3);
    std::vector<uint16_t> row;
    float same[5], off[5];
    kld_sum s;
    for (int c = 0; c < 2; ++c) for (int i = 0; i < 3; ++i) {
        for (int v = 0; v < 5; ++v) same[v] = lp[(c + i) % 2][v] + 3.0f;  // logits: any constant may be added
        assert(kld_row(b, c, i, row, err));
        kld_add(s, 5, row.data(), same);
    }
    assert(s.v.size() == 6 && s.same_top == 6 && std::fabs(s.mean()) < 1e-4);
    // uniform logits against p = {1/2, 1/4, 1/8, 1/16, 1/16}: KL = ln 5 - H(p), H = 1.875 ln 2
    kld_sum u;
    memset(off, 0, sizeof off);
    off[1] = 1e-6f;  // another top token
    assert(kld_row(b, 0, 0, row, err));
    kld_add(u, 5, row.data(), off);
    assert(std::fabs(u.mean() - (std::log(5.0) - 1.875 * std::log(2.0))) < 1e-4 && u.same_top == 0);
    off[2] = NAN;
    kld_add(u, 5, row.data(), off);
    assert(std::isinf(u.mean()));  // NaN must never look good

    assert(!kld_row(b, 2, 0, row, err) && !kld_row(b, 0, 3, row, err));
    assert(truncate(path, 100) == 0);
    kld_base cut;
    assert(!kld_open(path, cut, err) && err.find("size") != std::string::npos);
    unlink(path);
    printf("test_logits OK\n");
}
