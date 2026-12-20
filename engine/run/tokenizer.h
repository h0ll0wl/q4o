// Text to token ids and back. Qwen4's merges are in the order of the ids they make, so an id is its own rank and the vocabulary is all it needs.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct tokenizer {
    std::vector<std::string> text;  // the bytes of each token; those from TOKEN_END_OF_TEXT on are control tokens, with their names
    std::vector<int32_t> sorted;    // the others, by text
    int32_t byte_id[256];

    void init(const std::vector<std::string> & vocab);               // as stored in the GGUF
    int32_t find(std::string_view bytes) const;                      // -1; never a control token
    void encode(std::string_view utf8, std::vector<int32_t> & out) const;  // appends; nothing in the text becomes a control token
private:
    void word(std::string_view w, std::vector<int32_t> & out) const;
};
size_t utf8_whole(std::string_view s);  // how much of s is whole characters: the rest may be completed by the next token
