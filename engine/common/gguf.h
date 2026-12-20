// Minimal GGUF v3 reader: tensor directory and metadata of one model, all its shards.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct gguf_tensor {
    std::string name;
    uint32_t type;            // ggml's numeric id
    uint64_t ne[4];
    uint64_t file_off, bytes; // within its shard
    int shard;
};
struct gguf_file;

gguf_file * gguf_open(const char * first_shard, std::string & err);  // nullptr + err on failure
void gguf_close(gguf_file *);
const std::vector<gguf_tensor> & gguf_tensors(const gguf_file *);
const gguf_tensor * gguf_find(const gguf_file *, const char * name);
int gguf_shard_fd(const gguf_file *, int shard);                     // O_DIRECT

// metadata of the first shard; false if the key is missing or of another kind
bool gguf_u64s(const gguf_file *, const char * key, std::vector<uint64_t> & out);     // any integer scalar or array
bool gguf_f32(const gguf_file *, const char * key, float & out);
bool gguf_strs(const gguf_file *, const char * key, std::vector<std::string> & out);  // string or array of strings
