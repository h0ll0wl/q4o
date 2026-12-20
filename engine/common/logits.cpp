#include "logits.h"
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

kld_base::~kld_base() { if (fd >= 0) close(fd); }

static uint64_t rows_at(const kld_base & b) { return 20 + 4 * b.tokens.size(); }

bool kld_open(const char * path, kld_base & b, std::string & err) {
    err = path;
    b.fd = open(path, O_RDONLY | O_CLOEXEC);
    char magic[8];
    if (b.fd < 0 || pread(b.fd, magic, 8, 0) != 8 || memcmp(magic, "_logits_", 8) != 0) { err += ": not a saved-logits file"; return false; }
    if (pread(b.fd, &b.n_ctx, 4, 8) != 4 || pread(b.fd, &b.n_vocab, 4, 12) != 4 || pread(b.fd, &b.n_chunk, 4, 16) != 4 ||
        b.n_ctx < 4 || b.n_ctx > 1 << 20 || b.n_vocab < 1 || b.n_vocab > 1 << 24 || b.n_chunk < 1 || b.n_chunk > 1 << 16) {
        err += ": bad header";
        return false;
    }
    b.tokens.resize((size_t) b.n_ctx * (size_t) b.n_chunk);
    struct stat st;
    const uint64_t want = rows_at(b) + (uint64_t) b.n_chunk * (uint64_t) b.n_rows() * b.row_u16() * 2;
    if (fstat(b.fd, &st) != 0 || (uint64_t) st.st_size != want) { err += ": size is not " + std::to_string(want); return false; }
    if (pread(b.fd, b.tokens.data(), 4 * b.tokens.size(), 20) != (ssize_t) (4 * b.tokens.size())) { err += ": cannot read the tokens"; return false; }
    err.clear();
    return true;
}

bool kld_row(const kld_base & b, int chunk, int i, std::vector<uint16_t> & row, std::string & err) {
    row.resize(b.row_u16());
    const ssize_t n = (ssize_t) (2 * row.size());
    if (chunk < 0 || chunk >= b.n_chunk || i < 0 || i >= b.n_rows() ||
        pread(b.fd, row.data(), (size_t) n, (off_t) (rows_at(b) + (uint64_t) (chunk * b.n_rows() + i) * (uint64_t) n)) != n) {
        err = "no saved logits for chunk " + std::to_string(chunk) + " row " + std::to_string(i);
        return false;
    }
    return true;
}

double kld_sum::mean() const {
    double s = 0;
    for (const double d : v) s += d / (double) v.size();
    return s;
}

void kld_add(kld_sum & s, int n_vocab, const uint16_t * row, const float * logits) {
    float head[2];
    memcpy(head, row, 8);
    row += 4;
    int top = 0, top_base = 0;
    bool finite = true;
    for (int i = 0; i < n_vocab; ++i) {
        finite = finite && std::isfinite(logits[i]);
        if (logits[i] > logits[top]) top = i;
        if (row[i] > row[top_base]) top_base = i;
    }
    if (!finite) { s.v.push_back(INFINITY); return; }
    double z = 0, kl = 0;
    for (int i = 0; i < n_vocab; ++i) z += std::exp((double) logits[i] - logits[top]);
    const double log_z = std::log(z) + logits[top];
    for (int i = 0; i < n_vocab; ++i) {
        const double lp = (double) head[0] * row[i] + head[1];
        if (lp > -16) kl += std::exp(lp) * (lp - (logits[i] - log_z));
    }
    s.v.push_back(kl);
    s.same_top += top == top_base;
}
