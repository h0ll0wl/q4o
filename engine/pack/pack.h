// GGUF -> packed file.
#pragma once
#include "qwen4.h"
#include <string>
#include <vector>

// Other types for the dense tensors. plan: a JSON file, {"types": {GROUP: TYPE, ...}}, the groups are in pack.cpp; a tensor of a group
// that is not named keeps its type. files: GGUFs that have the same tensors requantized (requant.sh); each is taken from the first that
// has it in the planned type.
struct dense_plan { std::string plan; std::vector<std::string> files; };
enum pack_what { PACK_ALL, PACK_EXPERTS, PACK_DENSE, PACK_MTP };  // PACK_DENSE: a file to open as "PACK,DENSE". PACK_MTP: block 40, for q4o_open_mtp

// Writes OUT.tmp and renames it at the end. 0 = done, else err says why.
int pack_run(const char * gguf, const char * out, pack_what what, std::string & err, layer_range layers = {}, const dense_plan & = {});
