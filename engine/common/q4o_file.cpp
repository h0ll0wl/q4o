#include "q4o_file.h"
#include "directio.h"
#include "quant_ref.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

const char * q4o_section_name(uint32_t id) {
    static const char * const NAMES[] = {"?", "SEC_DENSE", "SEC_EXPERT", "SEC_EMBD", "SEC_PLE", "SEC_VOCAB"};
    return id < std::size(NAMES) ? NAMES[id] : "?";
}

std::string q4o_data(const char * name) {
    const char * d = getenv("Q4O_DATA");
    return d && *d ? std::string(d) + "/" + name : name;
}

// Reads and checks the header and the toc's checksum.
static bool read_header(int fd, q4o_header & h, std::string & err) {
    struct stat st;
    if (fstat(fd, &st)) { err = strerror(errno); return false; }
    const uint64_t size = st.st_size;
    if (size < Q4O_HEADER_BYTES || !dio_read_range(fd, &h, sizeof h, 0)) { err = "size: no header"; return false; }
    if (memcmp(h.magic, Q4O_MAGIC, 8)) { err = "magic: not a q4o file"; return false; }
    if (h.version != Q4O_VERSION) { err = "version " + std::to_string(h.version) + ", this build reads " + std::to_string(Q4O_VERSION); return false; }
    const uint64_t toc_need = sizeof(uint64_t) * N_LAYER * N_EXPERT + sizeof(q4o_ple) + (uint64_t) h.n_dense * sizeof(q4o_tensor);
    if (h.toc_bytes != toc_need || h.n_sections > std::size(h.sec)) { err = "toc: inconsistent header"; return false; }
    if (h.toc_off > size || h.toc_bytes > size - h.toc_off) { err = "size: the toc ends past the end of the file"; return false; }
    for (uint32_t i = 0; i < h.n_sections; i++) {
        if (h.sec[i].off > size || h.sec[i].bytes > size - h.sec[i].off) {
            err = std::string("size: ") + q4o_section_name(h.sec[i].id) + " ends past the end of the file";
            return false;
        }
    }
    return true;
}

static bool crc_of(int fd, uint64_t off, uint64_t bytes, uint8_t * buf, size_t cap, uint32_t & crc) {
    crc = 0;
    for (uint64_t at = 0; at < bytes;) {
        const size_t n = std::min<uint64_t>(cap, bytes - at);
        if (!dio_read_range(fd, buf, n, off + at)) return false;
        crc = crc32c(crc, buf, n);
        at += n;
    }
    return true;
}

bool q4o_verify(const char * path, std::string & err) {
    const int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) { err = std::string(path) + ": " + strerror(errno); return false; }
    constexpr size_t CAP = 4 << 20;
    uint8_t * buf = (uint8_t *) dio_alloc(CAP);
    q4o_header h;
    uint32_t crc;
    bool ok = read_header(fd, h, err);
    if (ok && (!crc_of(fd, h.toc_off, h.toc_bytes, buf, CAP, crc) || crc != h.toc_crc)) { err = "toc: wrong checksum"; ok = false; }
    for (uint32_t i = 0; ok && i < h.n_sections; i++) {
        const q4o_section & s = h.sec[i];
        ok = crc_of(fd, s.off, s.bytes, buf, CAP, crc) && crc == s.crc32c;
        printf("%s %lu bytes %s\n", q4o_section_name(s.id), (unsigned long) s.bytes, ok ? "OK" : "BAD");
        if (!ok) err = std::string(q4o_section_name(s.id)) + ": wrong checksum or unreadable";
    }
    free(buf);
    close(fd);
    return ok;
}

q4o_file::~q4o_file() {
    if (dense_fd >= 0 && dense_fd != fd) close(dense_fd);
    if (fd >= 0) close(fd);
}

const q4o_section * q4o_sec(const q4o_file & f, uint32_t id) {
    for (uint32_t i = 0; i < f.h.n_sections; i++) if (f.h.sec[i].id == id) return &f.h.sec[i];
    return nullptr;
}

static bool open_toc(const std::string & path, int & fd, q4o_header & h, std::vector<uint8_t> & toc, std::string & err) {
    fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) { err = path + ": " + strerror(errno); return false; }
    if (!read_header(fd, h, err)) return false;
    toc.resize(h.toc_bytes);
    if (dio_read_range(fd, toc.data(), toc.size(), h.toc_off) && crc32c(0, toc.data(), toc.size()) == h.toc_crc) return true;
    err = "toc: wrong checksum";
    return false;
}

bool q4o_info(const char * path, std::string & err) {
    int fd = -1;
    q4o_header h;
    std::vector<uint8_t> toc;
    const bool ok = open_toc(path, fd, h, toc, err);
    if (fd >= 0) close(fd);
    if (!ok) return false;
    bool dense = false, experts = false;
    uint64_t total = 0;
    for (uint32_t i = 0; i < h.n_sections; i++) dense |= h.sec[i].id == SEC_DENSE, experts |= h.sec[i].id == SEC_EXPERT, total += h.sec[i].bytes;
    const std::string layers = "layers " + std::to_string(h.layer_first) + "-" + std::to_string(h.layer_first + h.layer_count - 1);
    const bool all = h.layer_first == 0 && h.layer_count == N_LAYER;
    printf("%s: %s, %.2f GB\n", path, h.layer_first == MTP_LAYER ? "the MTP layer, for a worker's --draft" : ((all ? "the whole model, " : "a part of the model, ") + layers + (experts && dense ? "" : dense ? ", only the dense weights: use it as PACK,DENSE" : ", only the experts")).c_str(), total / 1e9);
    static constexpr std::pair<uint32_t, const char *> TYPES[] = {{Q_F32, "F32"}, {Q_F16, "F16"}, {Q_BF16, "BF16"}, {Q_Q8_0, "Q8_0"}, {Q_Q6_K, "Q6_K"}, {Q_Q4_K, "Q4_K"}, {Q_Q3_K, "Q3_K"},
                                                                   {Q_IQ4_XS, "IQ4_XS"}, {Q_IQ3_S, "IQ3_S"}, {Q_IQ3_XXS, "IQ3_XXS"}, {Q_IQ4_NL, "IQ4_NL"}};
    const q4o_tensor * t = (const q4o_tensor *) (toc.data() + sizeof(q4o_file::expert_off) + sizeof(q4o_ple));
    printf("%u dense tensors:", h.n_dense);
    for (const auto & [type, name] : TYPES) {
        int n = 0;
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < h.n_dense; i++) if (t[i].type == type) n++, bytes += t[i].bytes;
        if (n) printf(" %d %s (%.1f MB)", n, name, bytes / 1e6);
    }
    const uint64_t * off = (const uint64_t *) toc.data();
    printf("\n%ld experts\n", (long) std::count_if(off, off + N_LAYER * N_EXPERT, [](uint64_t o) { return o != 0; }));
    return q4o_verify(path, err);
}

static bool check_dense(q4o_file & f, const q4o_section & sec, std::string & err) {
    f.dense_off = sec.off;
    for (const q4o_tensor & t : f.dense) {
        if (t.off > sec.bytes || t.bytes > sec.bytes - t.off || t.bytes != q_row_bytes(t.type, t.ne0) * t.ne1 || !memchr(t.name, 0, sizeof t.name)) {
            err = "toc: bad entry for a dense tensor";
            return false;
        }
    }
    return true;
}

bool q4o_open(const char * path, q4o_file & f, std::string & err) {
    const std::string both = path;
    const size_t comma = both.find(',');
    std::vector<uint8_t> toc;
    if (!open_toc(both.substr(0, comma), f.fd, f.h, toc, err)) return false;
    memcpy(f.expert_off, toc.data(), sizeof f.expert_off);
    memcpy(&f.ple, toc.data() + sizeof f.expert_off, sizeof f.ple);
    f.id = crc32c(0, &f.h, sizeof f.h);
    const q4o_section * sec = q4o_sec(f, SEC_DENSE);
    f.dense_fd = f.fd;
    q4o_header other;
    if (comma != std::string::npos) {
        if (!open_toc(both.substr(comma + 1), f.dense_fd, other, toc, err)) { err = "the dense file: " + err; return false; }
        sec = std::find_if(other.sec, other.sec + other.n_sections, [](const q4o_section & s) { return s.id == SEC_DENSE; });
        if (sec == other.sec + other.n_sections) { err = "the dense file: no dense tensors in it"; return false; }
        f.id = crc32c(f.id, &other, sizeof other);
    }
    f.dense.resize((toc.size() - sizeof f.expert_off - sizeof f.ple) / sizeof(q4o_tensor));
    if (!f.dense.empty()) memcpy(f.dense.data(), toc.data() + sizeof f.expert_off + sizeof f.ple, f.dense.size() * sizeof(q4o_tensor));
    const layer_range r = q4o_layers(f);
    if (!r.valid()) { err = "toc: bad layer range"; return false; }
    for (const uint32_t id : {SEC_DENSE, SEC_EXPERT, SEC_EMBD, SEC_PLE, SEC_VOCAB}) {
        if ((id == SEC_EMBD && !r.has(0)) || (id == SEC_PLE && !r.has(PLE_LAYER))) continue;
        if (!q4o_sec(f, id)) { err = std::string(q4o_section_name(id)) + ": missing, the file was packed with --experts-only"; return false; }
    }
    return check_dense(f, *sec, err);
}

bool q4o_open_mtp(const char * path, q4o_file & f, std::string & err) {
    std::vector<uint8_t> toc;
    if (!open_toc(path, f.fd, f.h, toc, err)) return false;
    f.dense_fd = f.fd;
    f.dense.resize(f.h.n_dense);
    memcpy(f.dense.data(), toc.data() + sizeof f.expert_off + sizeof f.ple, f.dense.size() * sizeof(q4o_tensor));
    const q4o_section * sec = q4o_sec(f, SEC_DENSE);
    if (f.h.layer_first != MTP_LAYER || !sec || f.dense.empty()) { err = "not a file made with --mtp"; return false; }
    return check_dense(f, *sec, err);
}

layer_range q4o_layers(const q4o_file & f) { return {(int) f.h.layer_first, (int) (f.h.layer_first + f.h.layer_count) - 1}; }

bool parse_layers(const char * text, layer_range & r) {
    char extra;
    return sscanf(text, "%d-%d%c", &r.first, &r.last, &extra) == 2 && r.valid();
}

const q4o_tensor * q4o_dense(const q4o_file & f, int il, const char * suffix) {
    const std::string name = (il < 0 ? "" : "blk." + std::to_string(il) + ".") + suffix;
    for (const q4o_tensor & t : f.dense) if (name == t.name) return &t;
    return nullptr;
}

static bool table_row(const q4o_file & f, uint32_t id, uint64_t row, int n, float * out) {
    uint8_t buf[N_EMBD];
    const size_t bytes = q_row_bytes(Q_IQ4_NL, n);
    const q4o_section * s = q4o_sec(f, id);
    if (!s || (row + 1) * bytes > s->bytes || !dio_read_range(f.fd, buf, bytes, s->off + row * bytes)) return false;
    q_dequant_row(Q_IQ4_NL, buf, out, n);
    return true;
}
bool q4o_embd_row(const q4o_file & f, int32_t token, float * out) { return token >= 0 && table_row(f, SEC_EMBD, token, N_EMBD, out); }
bool q4o_ple_row(const q4o_file & f, uint32_t row, float * out) { return table_row(f, SEC_PLE, row, 128, out); }

bool q4o_vocab(const q4o_file & f, std::vector<std::string> & out) {
    const q4o_section * s = q4o_sec(f, SEC_VOCAB);
    std::vector<uint8_t> b(s->bytes);
    if (b.size() < 4 || !dio_read_range(f.fd, b.data(), b.size(), s->off)) return false;
    const uint32_t * u = (const uint32_t *) b.data();
    const uint64_t n = u[0], text = 4 + 4 * n;
    if (text > b.size()) return false;
    out.clear();
    uint32_t at = 0;
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t end = u[1 + i];
        if (end < at || end > b.size() - text) return false;
        out.emplace_back((const char *) b.data() + text + at, end - at);
        at = end;
    }
    return true;
}
