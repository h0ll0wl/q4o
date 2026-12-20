#include "gguf.h"
#include "quant_ref.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

enum { GV_BOOL = 7, GV_F32 = 6, GV_STRING = 8, GV_ARRAY = 9 };
static const int GV_SIZE[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // by value type id; 0 = variable

struct value { uint32_t type; uint64_t n, at; };  // type of the elements; payload at header[at]
struct gguf_file {
    std::vector<uint8_t> header;                  // first shard, up to the end of its tensor directory
    std::map<std::string, value> kv;
    std::vector<gguf_tensor> tensors;
    std::vector<int> fds;
};

// Reads values off a buffer; past its end everything is 0 and `ok` is false.
struct cursor {
    const std::vector<uint8_t> & b;
    uint64_t at = 0;
    bool ok = true;
    bool skip(uint64_t n) {
        if (!ok || n > b.size() - at) return ok = false;
        at += n;
        return true;
    }
    template <class T> T get() {
        T v{};
        if (skip(sizeof(T))) memcpy(&v, &b[at - sizeof(T)], sizeof(T));
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        return skip(n) ? std::string((const char *) b.data() + at - n, n) : std::string();
    }
};

// Parses one shard's header. Returns "" or what is wrong; `more` = the buffer ended first.
static std::string parse(const std::vector<uint8_t> & b, std::map<std::string, value> & kv, std::vector<gguf_tensor> & ts, bool & more) {
    cursor c{b};
    more = false;
    const uint32_t magic = c.get<uint32_t>(), version = c.get<uint32_t>();
    if (c.ok && magic != 0x46554747) return "not a GGUF file";
    if (c.ok && version != 3) return "GGUF version " + std::to_string(version) + ", expected 3";
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv && c.ok; i++) {
        const std::string key = c.str();
        value v{c.get<uint32_t>(), 1, 0};
        if (v.type == GV_ARRAY) {
            v.type = c.get<uint32_t>();
            v.n = c.get<uint64_t>();
        }
        if (c.ok && (v.type >= std::size(GV_SIZE) || v.type == GV_ARRAY)) return key + ": unsupported value type";
        v.at = c.at;
        if (v.type == GV_STRING) for (uint64_t j = 0; j < v.n && c.ok; j++) c.str();
        else if (c.ok) v.n > b.size() ? c.ok = false : c.skip(v.n * GV_SIZE[v.type]);
        kv[key] = v;
    }
    for (uint64_t i = 0; i < n_tensors && c.ok; i++) {
        gguf_tensor t{};
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        if (nd > 4) return t.name + ": more than 4 dimensions";
        unsigned __int128 n = 1;
        for (uint32_t d = 0; d < 4; d++) {
            t.ne[d] = d < nd ? c.get<uint64_t>() : 1;
            if (t.ne[d] >> 32) return t.name + ": bad shape";
            if (d) n *= t.ne[d];
        }
        t.type = c.get<uint32_t>();
        t.file_off = c.get<uint64_t>();
        if (!c.ok) break;
        n *= q_row_bytes(t.type, t.ne[0]);
        if (n == 0 || n >> 62 || t.file_off >> 62) return t.name + ": unsupported type " + std::to_string(t.type) + " or shape";
        t.bytes = (uint64_t) n;
        ts.push_back(t);
    }
    if (!c.ok) { more = true; return "truncated header"; }
    uint64_t align = 32;
    if (auto a = kv.find("general.alignment"); a != kv.end() && a->second.type == 4) {
        uint32_t v;
        memcpy(&v, &b[a->second.at], 4);
        align = v ? v : 32;
    }
    const uint64_t data = (c.at + align - 1) / align * align;
    for (gguf_tensor & t : ts) t.file_off += data;
    return "";
}

static std::string open_shard(gguf_file * f, const std::string & path, int shard, std::vector<uint8_t> & b, std::map<std::string, value> & kv) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return strerror(errno);
    struct stat st;
    std::string err = fstat(fd, &st) ? strerror(errno) : "";
    std::vector<gguf_tensor> ts;
    // the header's length is not stored: read 1 MiB, and twice as much until it parses
    for (uint64_t n = 1 << 20; err.empty(); n *= 2) {
        const size_t want = std::min<uint64_t>(n, st.st_size), have = b.size();
        b.resize(want);
        for (size_t at = have; at < want;) {
            const ssize_t r = pread(fd, &b[at], want - at, at);
            if (r <= 0) { err = r ? strerror(errno) : "truncated"; break; }
            at += r;
        }
        if (!err.empty()) break;
        bool more;
        kv.clear();
        ts.clear();
        err = parse(b, kv, ts, more);
        if (!more || want == (uint64_t) st.st_size) break;
        err.clear();
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    for (gguf_tensor & t : ts) {
        if (!err.empty()) break;
        if (t.file_off + t.bytes > (uint64_t) st.st_size) err = "truncated: " + t.name + " ends past the end of the file";
        t.shard = shard;
        f->tensors.push_back(t);
    }
    if (!err.empty()) return err;
    const int direct = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (direct < 0) return std::string("O_DIRECT: ") + strerror(errno);
    f->fds.push_back(direct);
    return "";
}

gguf_file * gguf_open(const char * first_shard, std::string & err) {
    gguf_file * f = new gguf_file;
    std::string path = first_shard;
    err = open_shard(f, path, 0, f->header, f->kv);
    std::vector<uint64_t> count;
    if (err.empty() && gguf_u64s(f, "split.count", count) && count[0] > 1) {
        char mine[32], other[32];
        snprintf(mine, sizeof mine, "-00001-of-%05u.gguf", (unsigned) count[0]);
        const size_t at = path.size() - std::min(path.size(), strlen(mine));
        if (path.substr(at) != mine) err = std::string("expected the first shard, named *") + mine;
        for (unsigned i = 1; i < count[0] && err.empty(); i++) {
            snprintf(other, sizeof other, "-%05u-of-%05u.gguf", i + 1, (unsigned) count[0]);
            path.replace(at, std::string::npos, other);
            std::vector<uint8_t> b;
            std::map<std::string, value> kv;
            err = open_shard(f, path, i, b, kv);
        }
        std::vector<uint64_t> total;
        if (err.empty() && gguf_u64s(f, "split.tensors.count", total) && total[0] != f->tensors.size()) {
            err = "the shards hold " + std::to_string(f->tensors.size()) + " tensors, expected " + std::to_string(total[0]);
        }
    }
    if (err.empty()) return f;
    err = path + ": " + err;
    gguf_close(f);
    return nullptr;
}

void gguf_close(gguf_file * f) {
    for (int fd : f->fds) close(fd);
    delete f;
}

const std::vector<gguf_tensor> & gguf_tensors(const gguf_file * f) { return f->tensors; }
int gguf_shard_fd(const gguf_file * f, int shard) { return f->fds[shard]; }

const gguf_tensor * gguf_find(const gguf_file * f, const char * name) {
    for (const gguf_tensor & t : f->tensors) if (t.name == name) return &t;
    return nullptr;
}

static const value * find_kv(const gguf_file * f, const char * key) {
    auto it = f->kv.find(key);
    return it == f->kv.end() ? nullptr : &it->second;
}

bool gguf_u64s(const gguf_file * f, const char * key, std::vector<uint64_t> & out) {
    const value * v = find_kv(f, key);
    if (!v || v->type == GV_F32 || v->type == GV_STRING || v->type == GV_BOOL || v->type == 12) return false;
    const int size = GV_SIZE[v->type];
    out.assign(v->n, 0);
    for (uint64_t i = 0; i < v->n; i++) memcpy(&out[i], &f->header[v->at + i * size], size);  // negatives are not extended
    return true;
}

bool gguf_f32(const gguf_file * f, const char * key, float & out) {
    const value * v = find_kv(f, key);
    if (!v || v->type != GV_F32 || v->n != 1) return false;
    memcpy(&out, &f->header[v->at], 4);
    return true;
}

bool gguf_strs(const gguf_file * f, const char * key, std::vector<std::string> & out) {
    const value * v = find_kv(f, key);
    if (!v || v->type != GV_STRING) return false;
    cursor c{f->header, v->at};
    out.clear();
    for (uint64_t i = 0; i < v->n; i++) out.push_back(c.str());
    return true;
}
