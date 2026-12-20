#include "state.h"
#include "directio.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <set>
#include <sys/stat.h>
#include <unistd.h>

#define CU(x) do { if (const cudaError_t e_ = (x); e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(1); } } while (0)
namespace fs = std::filesystem;
constexpr size_t BUF = expert_reader::N_BUF * SLOT_BYTES;  // the read buffers, free between two steps
static_assert(BUF % DIO_ALIGN == 0);

// File: this header in 4096 bytes | the tokens, not in a segment | every part of the state, all back to back, padded to 4096
constexpr int SEGMENT = prefix_store::SEGMENT, MAX_SEGMENTS = MAX_CTX / SEGMENT;
struct snap_header { char magic[8]; uint64_t hash, bytes; int32_t n; uint32_t crc; int32_t mtp_from, mtp_to; uint64_t segments[MAX_SEGMENTS]; };
static_assert(sizeof(snap_header) <= DIO_ALIGN && SEGMENT % QSA_BLOCK == 0);
constexpr char MAGIC[8] = {'Q', '4', 'O', 'S', 'N', 'A', 'P', '4'};
using part = std::pair<void *, size_t>;

static void rows(q4o_ctx * c, int from, int to, std::vector<part> & p) {  // keys, values and index keys of these positions
    for (int il = c->layers.first; il <= c->layers.last; il++) {
        if (!is_full_attn(il)) continue;
        p.push_back({c->kv[il] + (size_t) from * KV_ROW, (size_t) (to - from) * KV_ROW});
        p.push_back({c->pooled[il] + (size_t) (from / QSA_BLOCK) * IX_ROW, (size_t) (to / QSA_BLOCK - from / QSA_BLOCK) * IX_ROW});
    }
}
static std::vector<part> parts(q4o_ctx * c, int n) {  // memory that n tokens leave behind, without the whole segments
    std::vector<part> p;
    rows(c, n / SEGMENT * SEGMENT, n, p);
    for (int il = c->layers.first; il <= c->layers.last; il++) {
        if (is_full_attn(il)) {
            p.push_back({c->raw[il], QSA_BLOCK * 512});
        } else {
            p.push_back({c->gdn_s[c->side][il], 32 * 128 * 128 * 4});
            p.push_back({c->conv[c->side][il], 3 * 8192 * 4});
        }
    }
    if (c->layers.has(PLE_LAYER)) p.push_back({c->ple_hist, 9 * N_HC * N_EMBD * 4});
    if (c->mtp) p.push_back({c->mtp->kv, (size_t) MTP_WINDOW * KV_ROW});     // the guesses go on as if the tokens had just been read:
    if (c->h_past) p.push_back({c->h_last, N_HC * N_EMBD * 2});              // host memory; of the last token
    return p;
}

static bool read_header(const std::string & path, snap_header & h) {
    uint8_t * page = (uint8_t *) dio_alloc(DIO_ALIGN);
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    const bool ok = fd >= 0 && dio_read(fd, page, DIO_ALIGN, 0);
    if (ok) memcpy(&h, page, sizeof h);
    if (fd >= 0) ::close(fd);
    free(page);
    return ok && !memcmp(h.magic, MAGIC, 8);
}

// Through the read buffers. h: hash, n and segments are set; returns the file's bytes, 0 + err if it cannot be written
static uint64_t write_file(q4o_ctx * c, const std::string & path, snap_header h, const int32_t * tok, size_t n_tok, const std::vector<part> & state, std::string & err) {
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) { err = tmp + ": " + strerror(errno); return 0; }
    memcpy(h.magic, MAGIC, 8);
    h.crc = 0;
    uint8_t * buf = c->staging;
    size_t fill = 0;
    uint64_t off = DIO_ALIGN;
    bool ok = true;
    const auto flush = [&] {
        CU(cudaStreamSynchronize(c->s));
        const size_t whole = align_up(fill, DIO_ALIGN);
        memset(buf + fill, 0, whole - fill);
        h.crc = crc32c(h.crc, buf, whole);
        ok = ok && dio_write(fd, buf, whole, off);
        off += whole, fill = 0;
    };
    const auto put = [&](const void * from, size_t n, bool host) {
        for (size_t at = 0; at < n;) {
            const size_t m = std::min(n - at, BUF - fill);
            if (host) memcpy(buf + fill, (const uint8_t *) from + at, m);
            else CU(cudaMemcpyAsync(buf + fill, (const uint8_t *) from + at, m, cudaMemcpyDefault, c->s));
            at += m, fill += m;
            if (fill == BUF) flush();
        }
    };
    put(tok, n_tok * 4, true);
    for (const auto & [p, n] : state) put(p, n, false);
    if (fill) flush();
    h.bytes = off;
    memset(buf, 0, DIO_ALIGN), memcpy(buf, &h, sizeof h);
    ok = ok && dio_write(fd, buf, DIO_ALIGN, 0);
    ok = !::close(fd) && ok && !rename(tmp.c_str(), path.c_str());
    if (!ok) { err = tmp + ": cannot write"; unlink(tmp.c_str()); return 0; }
    return off;
}

static bool read_file(q4o_ctx * c, const std::string & path, uint64_t hash, int n, const int32_t * tok, size_t n_tok, const std::vector<part> & state, snap_header & h) {
    uint8_t * buf = c->staging;
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    h = {};
    uint32_t crc = 0;
    uint64_t off = DIO_ALIGN;
    size_t at = 0, have = 0, need = n_tok * 4;
    bool ok = fd >= 0 && dio_read(fd, buf, DIO_ALIGN, 0);
    if (ok) memcpy(&h, buf, sizeof h);
    for (const part & p : state) need += p.second;
    ok = ok && !memcmp(h.magic, MAGIC, 8) && h.hash == hash && h.n == n && h.bytes == DIO_ALIGN + align_up(need, DIO_ALIGN);
    const auto next = [&] {  // the following part of the file into buf
        CU(cudaStreamSynchronize(c->s));
        have = std::min<uint64_t>(BUF, h.bytes - off), at = 0;
        ok = ok && have && dio_read(fd, buf, have, off);
        if (ok) crc = crc32c(crc, buf, have);
        off += have;
    };
    const auto take = [&](auto && copy, size_t n) {
        for (size_t done = 0; done < n && ok;) {
            if (at == have) { next(); continue; }
            const size_t m = std::min(n - done, have - at);
            copy(done, buf + at, m);
            at += m, done += m;
        }
    };
    if (ok) take([&](size_t done, const uint8_t * from, size_t n) { ok = ok && !memcmp((const uint8_t *) tok + done, from, n); }, n_tok * 4);
    for (const auto & [p, n] : state) take([&, to = (uint8_t *) p](size_t done, const uint8_t * from, size_t m) { CU(cudaMemcpyAsync(to + done, from, m, cudaMemcpyDefault, c->s)); }, n);
    CU(cudaStreamSynchronize(c->s));
    if (fd >= 0) ::close(fd);
    return ok && crc == h.crc;
}

bool prefix_store::open(const q4o_ctx * c, const std::string & d, uint64_t max_bytes, std::string & err) {
    dir = d, cap = max_bytes;
    seed = (uint64_t) c->f.id << 32 | (uint32_t) (c->layers.first << 8 | c->layers.last);
    std::error_code e;
    fs::create_directories(dir, e);
    std::vector<fs::path> files;
    for (const auto & f : fs::directory_iterator(dir, e)) files.push_back(f.path());
    if (e) { err = dir + ": " + e.message(); return false; }
    for (const fs::path & f : files) {
        unsigned long hash;
        int n, end = 0;
        struct stat st;
        const std::string name = f.filename();
        snap_header h{};
        if (name.ends_with(".tmp")) { fs::remove(f, e); continue; }  // a write that was cut short
        if (stat(f.c_str(), &st)) continue;
        if (sscanf(name.c_str(), "%16lx.rows%n", &hash, &end) == 1 && end == (int) name.size()) { segments[hash] = (uint64_t) st.st_size; continue; }
        end = 0;
        if (sscanf(name.c_str(), "%16lx-%d.snap%n", &hash, &n, &end) != 2 || end != (int) name.size()) continue;
        if (!read_header(f, h) || n < 1 || n > MAX_CTX) { fs::remove(f, e); continue; }  // of an older version
        all.push_back({hash, n, (uint64_t) st.st_size, st.st_mtime, {h.segments, h.segments + n / SEGMENT}});
    }
    trim();
    return true;
}

std::string prefix_store::path(const entry & e) const {
    char name[64];
    snprintf(name, sizeof name, "/%016lx-%d.snap", (unsigned long) e.hash, e.n);
    return dir + name;
}

std::string prefix_store::segment_path(uint64_t hash) const {
    char name[64];
    snprintf(name, sizeof name, "/%016lx.rows", (unsigned long) hash);
    return dir + name;
}

void prefix_store::remove(const entry & e) {
    unlink(path(e).c_str());
    std::erase_if(all, [h = e.hash, n = e.n](const entry & x) { return x.hash == h && x.n == n; });
}

// The two boards' parts of one state differ in size, so each trimming to its own cap would keep different states: the head decides
static void drop_far(q4o_ctx * c, const std::string & path, int n) {
    if (!c || !c->far || c->far->w.fd < 0) return;  // the worker's cap catches it
    const size_t bytes = align_up((size_t) n * 4, DIO_ALIGN);
    int32_t * tok = (int32_t *) dio_alloc(bytes);
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0 && dio_read(fd, tok, bytes, DIO_ALIGN)) c->far->call(M_DROP, 0, tok, (size_t) n * 4, M_OK, nullptr, 0);
    if (fd >= 0) ::close(fd);
    free(tok);
}

void prefix_store::trim(q4o_ctx * c) {
    for (;;) {
        std::set<uint64_t> used;
        uint64_t sum = 0;
        for (const entry & x : all) used.insert(x.segments.begin(), x.segments.end()), sum += x.bytes;
        std::erase_if(segments, [&](const auto & s) { return !used.count(s.first) && (unlink(segment_path(s.first).c_str()), true); });
        for (const auto & s : segments) sum += s.second;
        if (sum <= cap || all.size() < 2) return;
        const entry e = *std::min_element(all.begin(), all.end(), [](const entry & a, const entry & b) { return a.used < b.used; });
        drop_far(c, path(e), e.n);
        remove(e);
    }
}

std::vector<uint64_t> prefix_store::hashes(const std::vector<int32_t> & tok) const {
    std::vector<uint64_t> h{seed};
    for (const int32_t t : tok) {  // splitmix64 over the last hash and the token
        uint64_t z = (h.back() ^ (uint32_t) t) + 0x9e3779b97f4a7c15;
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9, z = (z ^ z >> 27) * 0x94d049bb133111eb;
        h.push_back(z ^ z >> 31);
    }
    return h;
}

const prefix_store::entry * prefix_store::longest(const std::vector<uint64_t> & h, int n_max) const {
    const entry * best = nullptr;
    for (const entry & e : all) if (e.n <= n_max && e.n < (int) h.size() && h[e.n] == e.hash && (!best || e.n > best->n)) best = &e;
    return best;
}

bool prefix_store::save(q4o_ctx * c, std::string & err) {
    if (c->far && !c->far->call(M_SAVE, c->n_past, nullptr, 0, M_OK, nullptr, 0)) { err = c->far->err; return false; }
    const auto hash = hashes(c->hist);
    entry e{hash.back(), c->n_past, 0, time(nullptr), {}};
    for (entry & x : all) if (x.hash == e.hash && x.n == e.n) { x.used = e.used; return true; }
    if (!c->reader.drain(err)) return false;
    c->held.clear();
    CU(cudaStreamSynchronize(c->s));
    snap_header h{};
    for (int to = SEGMENT; to <= e.n; to += SEGMENT) {
        e.segments.push_back(h.segments[to / SEGMENT - 1] = hash[to]);
        if (segments.count(hash[to])) continue;
        std::vector<part> p;
        rows(c, to - SEGMENT, to, p);
        snap_header s{};
        s.hash = hash[to], s.n = to;
        const uint64_t bytes = write_file(c, segment_path(hash[to]), s, nullptr, 0, p, err);
        if (!bytes) { trim(c); return false; }
        segments[hash[to]] = bytes;
    }
    h.hash = e.hash, h.n = e.n;
    if (c->mtp) h.mtp_to = std::min(c->mtp->to, e.n), h.mtp_from = std::min(c->mtp->from, h.mtp_to);  // without the rows of guesses
    if (!(e.bytes = write_file(c, path(e), h, c->hist.data(), c->hist.size(), parts(c, e.n), err))) { trim(c); return false; }
    all.push_back(e);
    trim(c);
    return true;
}

bool prefix_store::load(q4o_ctx * c, entry e, const std::vector<int32_t> & tok, std::string & err) {
    q4o_reset(c);
    c->held.clear();
    if (int32_t n = 0; c->far && (!c->far->call(M_LOAD, 0, tok.data(), (size_t) e.n * 4, M_OK, nullptr, 0, &n) || n != e.n)) {
        err = c->far->w.fd < 0 ? c->far->err : path(e) + ": the other board does not have its part";
        if (c->far->w.fd >= 0) remove(e), trim(c);
        return false;
    }
    bool ok = e.n <= c->n_ctx && e.n <= (int) tok.size();
    snap_header h;
    if (ok) {
        // rows of the same tokens may still be in memory
        const int same = (int) (std::mismatch(c->rows.begin(), c->rows.end(), tok.begin(), tok.begin() + e.n).first - c->rows.begin()) / SEGMENT * SEGMENT;
        c->rows.resize(same);
        for (int to = same + SEGMENT; to <= e.n && ok; to += SEGMENT) {
            std::vector<part> p;
            rows(c, to - SEGMENT, to, p);
            const uint64_t hash = e.segments[to / SEGMENT - 1];
            ok = read_file(c, segment_path(hash), hash, to, nullptr, 0, p, h);
            if (!ok) unlink(segment_path(hash).c_str()), segments.erase(hash);
        }
        ok = ok && read_file(c, path(e), e.hash, e.n, tok.data(), (size_t) e.n, parts(c, e.n), h);
    }
    if (!ok) {
        err = path(e) + ": damaged or not the same tokens, removed";
        remove(e), trim(c);
        q4o_reset(c);
        return false;
    }
    c->n_past = e.n;
    c->hist.assign(tok.begin(), tok.begin() + e.n);
    c->rows = c->hist;
    if (c->mtp) mtp_rows(c, h.mtp_from, h.mtp_to);
    if (c->h_past) c->last_at = e.n - 1;
    for (entry & x : all) if (x.hash == e.hash && x.n == e.n) x.used = time(nullptr);
    utimensat(AT_FDCWD, path(e).c_str(), nullptr, 0);
    return true;
}

bool hot_save(const q4o_ctx * c, const std::string & path, std::string & err) {
    std::vector<float> s(N_LAYER * N_EXPERT);
    for (size_t k = 0; k < s.size(); k++) s[k] = c->cache.score_now((int) k);
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    const bool ok = f && fwrite(s.data(), 4, s.size(), f) == s.size();
    if ((f && fclose(f)) || !ok || rename(tmp.c_str(), path.c_str())) { err = path + ": cannot write"; return false; }
    return true;
}

bool hot_load(q4o_ctx * c, const std::string & path, std::string & err) {
    err.clear();
    std::vector<float> s(N_LAYER * N_EXPERT);
    FILE * f = fopen(path.c_str(), "r");
    if (!f) return false;
    const bool whole = fread(s.data(), 4, s.size(), f) == s.size();
    fclose(f);
    std::vector<int> keys;
    for (int k = 0; k < (int) s.size() && whole; k++) {
        if (!(s[k] >= 0 && s[k] < 1e6f)) { err = path + ": not a profile"; return false; }
        if (c->layers.has(k / N_EXPERT)) keys.push_back(k);
    }
    if (!whole) { err = path + ": not a profile"; return false; }
    if (!c->reader.drain(err)) return false;
    c->cache.init(c->n_slots);
    c->cache.score = s;
    std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return s[a] > s[b]; });
    std::vector<std::pair<int, int>> todo;  // key and slot
    for (const int k : keys) if (const int slot = s[k] > 0 ? c->cache.admit(k / N_EXPERT, k % N_EXPERT) : -1; slot >= 0) todo.push_back({k, slot});
    expert_reader & r = c->reader;
    for (size_t i = 0; i < todo.size(); i += r.N_BUF) {
        const size_t n = std::min<size_t>(r.N_BUF, todo.size() - i);
        int buf[r.N_BUF];
        for (size_t j = 0; j < n; j++) buf[j] = r.start(todo[i + j].first);
        r.submit();
        for (size_t j = 0; j < n; j++) if (r.wait(err) == -2) { r.drain(err); c->cache.init(c->n_slots); return false; }
        for (size_t j = 0; j < n; j++) {
            const auto [k, slot] = todo[i + j];
            const int xc = xclass_of(k / N_EXPERT);
            const size_t size = EXPERT_REC[xc].size;
            CU(cudaMemcpyAsync(c->pool[xc] + slot * size, r.mem[buf[j]], size, cudaMemcpyHostToDevice, c->s));
            r.b[buf[j]].st = r.HELD;
        }
        CU(cudaStreamSynchronize(c->s));
        r.release();
    }
    return true;
}
