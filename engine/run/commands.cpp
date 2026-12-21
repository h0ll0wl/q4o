#include "commands.h"
#include "link.h"
#include "q4o_file.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unistd.h>

namespace {
enum : unsigned { SERVE = 1, WORKER = 2, RUN = 4, ALL = 7 };
struct option { const char * name, * also, * value; unsigned in; bool study; const char * help; };
constexpr option OPTIONS[] = {
    {"--prompt", nullptr, "TEXT", RUN, false, "the prompt, as it is: no chat template"},
    {"--text", nullptr, "FILE", RUN, false, "the prompt, from a file"},
    {"--tokens", nullptr, "FILE", RUN, false, "the prompt as token ids, one per line"},
    {"--max-tokens", "-n", "N", RUN, false, "tokens to generate (128)"},
    {"--temp", nullptr, "X", RUN, false, "temperature; 0 always takes the likeliest token (0)"},
    {"--top-k", nullptr, "N", RUN, false, "sample from the N likeliest tokens; 0: from all (0)"},
    {"--top-p", nullptr, "X", RUN, false, "sample from the likeliest tokens that add up to X (1)"},
    {"--seed", nullptr, "N", RUN, false, "of the sampling (1)"},
    {"--port", nullptr, "PORT", SERVE, false, "where the HTTP server listens (8080); no authentication, for your own network only"},
    {"--port", nullptr, "PORT", WORKER, false, "where the other board connects (8090); no authentication, for your own network only"},
    {"--context", "-c", "N", ALL, false, "context in tokens, prompt and answer together (4096); 131072 is what the model was made for"},
    {"--layers", nullptr, "A-B", ALL, false, "only these of the layers 0-39: the worker has the first ones, the head the rest (all)"},
    {"--peer", nullptr, "HOST:PORT", SERVE | RUN, false, "the worker, which has the layers that are not here"},
    {"--draft", nullptr, "MTP", WORKER, false, "the MTP pack: guess the next token while the head works"},
    {"--default-temp", nullptr, "X", SERVE, false, "temperature of requests that set none, 0 to 2 (1.0)"},
    {"--default-effort", nullptr, "E", SERVE, false, "reasoning effort of requests that set none: none, low, medium or high (medium)"},
    {"--prefixes", nullptr, "DIR", ALL, false, "keep the state after prompts and answers here, and start later ones from it (off)"},
    {"--prefix-gib", nullptr, "N", ALL, false, "the most that DIR may hold; a worker allows itself twice as much (8)"},
    {"--hot", nullptr, "FILE", ALL, false, "fill the expert cache from this profile, and keep the profile up to date (off)"},
    {"--cache", nullptr, "MIB", ALL, false, "memory for cached experts; 0: all that is free but --free (0)"},
    {"--free", nullptr, "MIB", ALL, false, "memory left to the system, at least 300 (600)"},
    {"--ahead", nullptr, "N", ALL, false, "experts of the next layer to read on a guess, 0 to 8 (4; with a part of the layers 0)"},
    {"--margin", nullptr, "X", ALL, false, "read ahead only experts this far above the 8th (0.05)"},
    {"--chunk", nullptr, "N", ALL, false, "prompt tokens that go through a layer together, 128 to 2048 (2048; with a part of the layers 512)"},
    {"--graphs", nullptr, "0|1", ALL, true, "launch the GPU work between two expert reads as one graph (1)"},
    {"--first", nullptr, "N", RUN, true, "only the first N tokens of the prompt (all)"},
    {"--trace-blocks", nullptr, "FILE", RUN, true, "write the attention blocks each generated token picks; slower"},
    {"--miss-trace", nullptr, "FILE", WORKER | RUN, true, "append each expert's uses and misses"},
};
struct command { const char * name; unsigned bit; const char * usage, * help; };
constexpr command COMMANDS[] = {
    {"serve", SERVE, "q4o serve PACK[,DENSE] [options]", "the HTTP server, OpenAI's chat format; alone, or the head of two boards"},
    {"worker", WORKER, "q4o worker PACK[,DENSE] --layers 0-B [options]", "the first layers, for a head on the other board"},
    {"run", RUN, "q4o run PACK[,DENSE] --prompt TEXT | --text FILE | --tokens FILE [options]", "one generation to stdout; speed and statistics to stderr"},
    {"convert", 0, "q4o convert MODEL.gguf OUT_DIR [options]", "make the packs for one board or two from the original model"},
    {"model", 0, "q4o model [status|NAME] [--force]", "which packs the boards' services run, or change them; from the repository, not on a board"},
    {"info", 0, "q4o info PACK...", "what a pack holds: layers, tensors, sizes, and whether its checksums are right"},
    {"check", 0, "q4o check PACK MODE TOKENS [-n N] [-d MTP]", "compare the engine on this board with the CPU reference"},
};

void print_help(FILE * f) {
    fprintf(f, "q4o: Qwen4-35B-A3B on one or two Jetson Orin Nano boards\n\n");
    for (const command & c : COMMANDS) fprintf(f, "  q4o %-8s %s\n", c.name, c.help);
    fprintf(f, "\nq4o COMMAND --help lists its options. q4o --version.\nWithout a command, as the systemd units have it: q4o PACK --serve PORT | --worker PORT | --text FILE | --tokens FILE [options]\n");
}

void print_help(const command & c) {
    printf("usage: %s\n%s\n", c.usage, c.help);
    if (c.bit) printf("DENSE: dense weights from a second file. In brackets: the default\n");
    for (const bool study : {false, true}) {
        bool any = false;
        for (const option & o : OPTIONS) {
            if (!(o.in & c.bit) || o.study != study) continue;
            if (!any) puts(study ? "\nstudy options:" : "\noptions:");
            any = true;
            const std::string left = std::string(o.name) + (o.also ? std::string(", ") + o.also : "") + " " + o.value;
            printf("  %-25s %s\n", left.c_str(), o.help);
        }
    }
    if (!strcmp(c.name, "check")) puts("\nmodes: blocks qsa long chain split few prefill state time undo mtp kld kld-prefill kld-save; what each compares is in docs/features.md\n"
                                       "TOKENS: token ids, one per line; for kld and its kin saved logits. -d MTP: the MTP pack, for undo and mtp. This runs q4o-check.");
}

int become(const char * name, const std::string & program, char ** args) {  // args[0] is replaced
    std::error_code e;
    const std::string path = std::filesystem::read_symlink("/proc/self/exe", e).parent_path() / program;
    args[0] = (char *) path.c_str();
    execv(path.c_str(), args);
    fprintf(stderr, "q4o %s: %s: %s; run q4o from the folder it was built in, engine/build%s\n", name, path.c_str(), strerror(errno), strcmp(name, "model") ? "" : ", in the repository and not on a board");
    return 1;
}

int bad(const char * name, const std::string & err) {
    fprintf(stderr, "q4o %s: %s\n", name, err.c_str());
    return 2;
}

// serve, worker, run: into the form without a command, which parse_args reads
int options(const command & c, int argc, char ** argv, request & r) {
    if (argc < 3 || argv[2][0] == '-') return bad(c.name, "no model file");
    std::vector<char *> a{argv[0], argv[2]};
    const char * port = c.bit == WORKER ? "8090" : "8080";
    bool prompt = false, layers = false;
    for (int i = 3; i < argc; i += 2) {
        const std::string_view name = argv[i];
        const option * o = nullptr;
        for (const option & x : OPTIONS) if ((x.in & c.bit) && (name == x.name || (x.also && name == x.also))) o = &x;
        if (!o) return bad(c.name, "unknown option " + std::string(name));
        if (i + 1 == argc) return bad(c.name, std::string(name) + " needs a value");
        if (name == "--port") { port = argv[i + 1]; continue; }
        prompt |= name == "--prompt" || name == "--text" || name == "--tokens", layers |= name == "--layers";
        a.push_back(argv[i]), a.push_back(argv[i + 1]);
    }
    if (c.bit == RUN && !prompt) return bad(c.name, "one of --prompt, --text and --tokens is needed");
    if (c.bit == WORKER && !layers) return bad(c.name, "--layers is needed");
    const char * mode = c.bit == SERVE ? "--serve" : "--worker";
    if (c.bit != RUN) a.push_back((char *) mode), a.push_back((char *) port);
    std::string err;
    if (parse_args((int) a.size(), a.data(), r, err)) return -1;
    if (c.bit != RUN && err.starts_with(mode)) err.replace(0, strlen(mode), "--port");
    return bad(c.name, c.bit == RUN && err.starts_with("one of") ? "only one of --prompt, --text and --tokens" : err);
}
}

int start(int argc, char ** argv, request & r) {
    const std::string_view first = argc > 1 ? argv[1] : "";
    if (first == "--help" || first == "-h" || first == "help") { print_help(stdout); return 0; }
    if (first == "--version") { printf("q4o %s (pack format %u, link %u)\n", Q4O_RELEASE, Q4O_VERSION, LINK_VERSION); return 0; }
    for (const command & c : COMMANDS) {
        if (first != c.name) continue;
        bool help = argc > 2 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"));
        for (int i = 3; c.bit && i < argc; i += 2) help |= !strcmp(argv[i], "--help") || !strcmp(argv[i], "-h");
        if (first == "convert") return become(c.name, "../pack/convert.sh", argv + 1);
        if (first == "model") return become(c.name, "../../tools/q4o-model.sh", argv + 1);
        if (help) { print_help(c); return 0; }
        if (first == "check") return become(c.name, "q4o-check", argv + 1);
        if (c.bit) return options(c, argc, argv, r);
        if (argc < 3) return bad(c.name, "no model file");
        int rc = 0;
        for (int i = 2; i < argc; i++) {
            std::string err;
            if (!q4o_info(argv[i], err)) fprintf(stderr, "q4o info: %s: %s\n", argv[i], err.c_str()), rc = 1;
        }
        return rc;
    }
    if (argc > 2 && first[0] != '-' && argv[2][0] != '-') { fprintf(stderr, "q4o: no command %s; q4o --help lists them\n", argv[1]); return 2; }
    std::string err;
    if (parse_args(argc, argv, r, err)) return -1;
    if (argc < 2) print_help(stderr);
    fprintf(stderr, "q4o: %s\n", err.c_str());
    return 2;
}
