// The packed model file: header (4096 B) | toc | sections, each starting on 4096.
// SEC_VOCAB = u32 n | u32 end[n] | the strings, back to back
// toc = expert_off[40][256] (u64, absolute file offsets) | q4o_ple | q4o_tensor[n_dense]
#pragma once
#include "qwen4.h"
#include <cstdint>
#include <string>
#include <vector>

enum { SEC_DENSE = 1, SEC_EXPERT = 2, SEC_EMBD = 3, SEC_PLE = 4, SEC_VOCAB = 5 };
constexpr char     Q4O_MAGIC[8] = {'Q', '4', 'O', 'P', 'A', 'C', 'K', 0};
constexpr uint32_t Q4O_VERSION  = 1;
constexpr uint64_t Q4O_HEADER_BYTES = 4096;

struct q4o_section { uint32_t id, crc32c; uint64_t off, bytes; };
struct q4o_header {
    char        magic[8];
    uint32_t    version, n_sections;
    uint32_t    layer_first, layer_count;
    uint64_t    toc_off, toc_bytes;
    uint32_t    toc_crc, n_dense;
    q4o_section sec[8];
};
struct q4o_ple    { uint64_t mult[3]; uint32_t head_off[16], head_vocab[16]; uint32_t eos, pad; };
struct q4o_tensor { char name[48]; uint32_t type, ne0, ne1, crc32c; uint64_t off, bytes; };  // off is relative to SEC_DENSE
static_assert(sizeof(q4o_header) == 240 && sizeof(q4o_ple) == 160 && sizeof(q4o_tensor) == 80);

const char * q4o_section_name(uint32_t id);
std::string q4o_data(const char * name);  // NAME in the directory $Q4O_DATA; without it, in the current one

// Checks header, toc and the checksum of every section, printing one line per section.
bool q4o_verify(const char * path, std::string & err);

// Prints what a file of any kind holds, then does q4o_verify.
bool q4o_info(const char * path, std::string & err);

struct q4o_file {
    int fd = -1;                          // O_DIRECT
    int dense_fd = -1;                    // where the dense tensors are: fd, or a file with nothing else
    uint64_t dense_off = 0;               // of that section in it
    uint32_t id = 0;                      // tells files with other contents apart
    q4o_header h;
    uint64_t expert_off[N_LAYER][N_EXPERT];
    q4o_ple ple;
    std::vector<q4o_tensor> dense;
    q4o_file() = default;
    q4o_file(const q4o_file &) = delete;
    ~q4o_file();
};
// Checks header, sizes and toc, and that everything the file's own layers need is there. A file may hold a range of layers: the
// token embedding comes with layer 0, the PLE table with layer 1, the output head with layer 39.
// "PACK,DENSE" takes the dense tensors from DENSE, a file made with --dense-only, and everything else from PACK.
bool q4o_open(const char * path, q4o_file &, std::string & err);
bool q4o_open_mtp(const char * path, q4o_file &, std::string & err);          // a file made with --mtp: only dense tensors, of block 40
layer_range q4o_layers(const q4o_file &);
bool parse_layers(const char * text, layer_range &);                         // "A-B"
const q4o_section * q4o_sec(const q4o_file &, uint32_t id);
const q4o_tensor * q4o_dense(const q4o_file &, int il, const char * suffix); // il -1: a global tensor, by its whole name
// One row each, read from the file; false if the row does not exist or the read failed.
bool q4o_embd_row(const q4o_file &, int32_t token, float out[N_EMBD]);       // 1152-byte IQ4_NL row
bool q4o_ple_row(const q4o_file &, uint32_t row, float out[128]);            // 72-byte IQ4_NL row
bool q4o_vocab(const q4o_file &, std::vector<std::string> & out);            // the tokens as stored in the GGUF
