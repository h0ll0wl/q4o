// usage: test_quant_ref FIXTURE_DIR   our dequantizers against gguf-py's
#undef NDEBUG
#include "quant_ref.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int, char ** argv) {
    FILE * f = fopen((std::string(argv[1]) + "/quant.bin").c_str(), "rb");
    assert(f);
    uint32_t h[3];
    int n_types = 0;
    while (fread(h, 4, 3, f) == 3) {
        const uint32_t type = h[0], n = h[1], bytes = h[2];
        std::vector<uint8_t> raw(bytes);
        std::vector<float> want(n), got(n, NAN);
        assert(fread(raw.data(), 1, bytes, f) == bytes && fread(want.data(), 4, n, f) == n);
        assert(q_row_bytes(type, n) == bytes);
        q_dequant_row(type, raw.data(), got.data(), n);
        float max_diff = 0, max_abs = 0;
        for (uint32_t i = 0; i < n; i++) {
            assert(std::isfinite(got[i]));
            max_diff = std::max(max_diff, std::fabs(got[i] - want[i]));
            max_abs  = std::max(max_abs, std::fabs(want[i]));
        }
        if (memcmp(got.data(), want.data(), n * 4) != 0) {
            printf("  type %u: max diff / max value = %g\n", type, max_diff / max_abs);
            assert(max_diff / max_abs < 1e-6f);
        }
        n_types++;
    }
    fclose(f);
    assert(n_types == 11);
    assert(q_row_bytes(999, 256) == 0);
    puts("test_quant_ref OK");
}
