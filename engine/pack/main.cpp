// q4o-pack [--layers A-B] [--plan PLAN.json --requant FILE.gguf ...] [--experts-only | --dense-only | --mtp] IN.gguf OUT.q4o
//   --mtp: the layer that guesses the token after the next, with all its experts and the part of the output matrix it needs (--draft)
//   --plan: other types for the dense tensors, see pack.h. --dense-only: a file to use as "PACK,DENSE" wherever a pack is opened
// q4o-pack --verify FILE
#include "pack.h"
#include "q4o_file.h"
#include "watchdog.h"
#include <cstdio>
#include <cstring>

int main(int argc, char ** argv) {
    std::string err;
    if (!watchdog_start(300)) { fprintf(stderr, "q4o-pack: cannot read MemAvailable\n"); return 1; }
    bool ok;
    pack_what what = PACK_ALL;
    dense_plan plan;
    layer_range layers;
    if (argc == 3 && !strcmp(argv[1], "--verify")) {
        ok = q4o_verify(argv[2], err);
    } else {
        int i = 1;
        for (bool good = true; good && i < argc && argv[i][0] == '-'; i++) {
            if (!strcmp(argv[i], "--experts-only")) what = PACK_EXPERTS;
            else if (!strcmp(argv[i], "--dense-only")) what = PACK_DENSE;
            else if (!strcmp(argv[i], "--mtp")) what = PACK_MTP;
            else if (!strcmp(argv[i], "--plan") && i + 1 < argc) plan.plan = argv[++i];
            else if (!strcmp(argv[i], "--requant") && i + 1 < argc) plan.files.push_back(argv[++i]);
            else if (!strcmp(argv[i], "--layers") && i + 1 < argc && parse_layers(argv[i + 1], layers)) i++;
            else good = false, argc = 0;
        }
        if (argc != i + 2) {
            fprintf(stderr, "usage: q4o-pack [--layers A-B] [--plan PLAN.json --requant FILE.gguf ...] [--experts-only | --dense-only | --mtp] IN.gguf OUT.q4o | q4o-pack --verify FILE\n");
            return 2;
        }
        ok = pack_run(argv[i], argv[i + 1], what, err, layers, plan) == 0;
    }
    if (!ok) fprintf(stderr, "q4o-pack: %s\n", err.c_str());
    return !ok;
}
