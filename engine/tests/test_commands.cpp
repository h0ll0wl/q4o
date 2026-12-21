// usage: test_commands FIXTURE_DIR | test_commands print ARGS...: the options q4o ARGS gives (tools/test/tools.sh compares the units' with the commands')
#undef NDEBUG
#include "commands.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <unistd.h>

static int run(const std::string & line, request & r, std::string & said) {  // said: both stdout and stderr
    static std::vector<std::vector<std::string>> kept;  // the request points into them
    std::vector<std::string> words{"q4o"};
    std::istringstream in(line);
    for (std::string w; in >> w;) words.push_back(w);
    kept.push_back(std::move(words));
    std::vector<char *> argv;
    for (std::string & w : kept.back()) argv.push_back(w.data());
    fflush(stdout), fflush(stderr);
    FILE * f = tmpfile();
    const int out = dup(1), err = dup(2);
    dup2(fileno(f), 1), dup2(fileno(f), 2);
    argv.push_back(nullptr);
    const int rc = start((int) argv.size() - 1, argv.data(), r);
    fflush(stdout), fflush(stderr);
    dup2(out, 1), dup2(err, 2), close(out), close(err);
    rewind(f), said.clear();
    for (int c; (c = fgetc(f)) != EOF;) said += (char) c;
    fclose(f);
    return rc;
}

static std::string show(const request & r) {  // every field
    std::ostringstream o;
    const auto s = [&](const char * name, const char * v) { o << name << "=" << (v ? v : "(none)") << "\n"; };
    s("pack", r.pack), s("tokens", r.tokens), s("text", r.text), s("prompt", r.prompt), s("hot", r.hot), s("prefixes", r.prefixes), s("peer", r.peer), s("draft", r.draft);
    s("trace_blocks", r.trace_blocks), s("miss_trace", r.miss_trace), s("default_effort", r.default_effort);
    o << "port=" << r.port << "\nworker=" << r.worker << "\nprefix_gib=" << r.prefix_gib << "\nfirst=" << r.first << "\nlayers=" << r.layers.first << "-" << r.layers.last
      << "\nchunk=" << r.chunk << "\ndefault_temp=" << r.default_temp << "\nn_predict=" << r.n_predict << "\nn_ctx=" << r.n_ctx << "\ncache=" << r.cache_mib << "\nfree=" << r.free_mib
      << "\nahead=" << r.n_ahead << "\nmargin=" << r.margin << "\ngraphs=" << r.graphs << "\ntemp=" << r.sampling.temp << "\ntop_k=" << r.sampling.top_k << "\ntop_p=" << r.sampling.top_p
      << "\nseed=" << r.sampling.seed << "\n";
    return o.str();
}

int main(int argc, char ** argv) {
    request r;
    if (argc > 1 && !strcmp(argv[1], "print")) {
        const int rc = start(argc - 1, argv + 1, r);
        if (rc < 0) fputs(show(r).c_str(), stdout);
        return rc < 0 ? 0 : rc;
    }
    std::string said;
    // the lines of the units and the scripts, and the same as commands. tools.sh does the installed units, from their text
    const char * const SAME[][2] = {
        {"Q.q4o --default-temp 0.3 --default-effort medium --serve 8080 -c 131072 --hot h --prefixes p --prefix-gib 8", "serve Q.q4o --context 131072 --default-temp 0.3 --default-effort medium --hot h --prefixes p --prefix-gib 8"},
        {"Q.q4o,P.dense --layers 21-39 --peer w:8090 --serve 8081 -c 131072", "serve Q.q4o,P.dense --port 8081 --layers 21-39 --peer w:8090 -c 131072"},
        {"L.q4o,P.dense --layers 0-20 --draft m --worker 8090 -c 131072 --miss-trace t", "worker L.q4o,P.dense --layers 0-20 --draft m --context 131072 --miss-trace t"},                                             // bench-two.sh
        {"Q.q4o --tokens t.tok -n 256 --hot b --layers 21-39 --peer w:8090 --temp 0.3 --top-k 20 --top-p 0.95 --seed 7", "run Q.q4o --tokens t.tok --max-tokens 256 --hot b --layers 21-39 --peer w:8090 --temp 0.3 --top-k 20 --top-p 0.95 --seed 7"},  // bench.sh
        {"Q.q4o --text l.txt --first 130000 --prefixes p -n 256 --hot b -c 131072", "run Q.q4o --text l.txt --first 130000 --prefixes p -n 256 --hot b -c 131072"},
        {"Q.q4o --tokens t.tok -n 256", "run Q.q4o --tokens t.tok -n 256"},                                                                                                                                                                   // gate.sh
        {"Q.q4o --tokens t --cache 900 --free 700 --ahead 2 --margin 0.1 --graphs 0 --chunk 1024 --trace-blocks b", "run Q.q4o --tokens t --cache 900 --free 700 --ahead 2 --margin 0.1 --graphs 0 --chunk 1024 --trace-blocks b"},
    };
    for (const auto & [old, now] : SAME) {
        request a, b;
        assert(run(old, a, said) == -1 && said.empty());
        const int rc = run(now, b, said);
        if (rc != -1 || show(a) != show(b)) { fprintf(stderr, "%s\n%s%s\n%s%s", old, show(a).c_str(), now, show(b).c_str(), said.c_str()); return 1; }
    }
    request p;
    assert(run("run Q.q4o --prompt hello", p, said) == -1 && std::string(p.prompt) == "hello" && p.n_predict == 128);

    // one line that names the option and the command, and exit 2
    const char * const BAD[][2] = {
        {"serve", "q4o serve: no model file\n"}, {"serve --port 1", "q4o serve: no model file\n"}, {"serve Q --nope 1", "q4o serve: unknown option --nope\n"},
        {"serve Q --draft m", "q4o serve: unknown option --draft\n"}, {"serve Q --port", "q4o serve: --port needs a value\n"}, {"serve Q --port 99999", "q4o serve: --port: bad value 99999\n"},
        {"serve Q --context 5x", "q4o serve: --context: bad value 5x\n"}, {"serve Q --default-effort lots", "q4o serve: --default-effort: none, low, medium or high, not lots\n"},
        {"worker Q", "q4o worker: --layers is needed\n"}, {"worker Q --layers 9", "q4o worker: --layers: bad value 9\n"}, {"worker Q --peer x:1", "q4o worker: unknown option --peer\n"},
        {"run Q", "q4o run: one of --prompt, --text and --tokens is needed\n"}, {"run Q --text a --tokens b", "q4o run: only one of --prompt, --text and --tokens\n"},
        {"run Q --serve 1", "q4o run: unknown option --serve\n"}, {"info", "q4o info: no model file\n"}, {"sevre Q", "q4o: no command sevre; q4o --help lists them\n"},
        {"Q --serve", "q4o: --serve needs a value\n"}, {"Q --serve 1 --nope 2", "q4o: unknown option --nope\n"}, {"-n 4", "q4o: no model file\n"},
    };
    for (const auto & [line, want] : BAD) {
        const int rc = run(line, r, said);
        if (rc != 2 || said != want) { fprintf(stderr, "%s: exit %d, %s", line, rc, said.c_str()); return 1; }
    }
    assert(run("", r, said) == 2);

    assert(run("--help", r, said) == 0 && said.find("q4o convert") != std::string::npos && said.find("q4o model") != std::string::npos && run("--version", r, said) == 0 && said.starts_with("q4o 0."));
    for (const char * c : {"serve", "worker", "run", "info", "check"}) assert(run(std::string(c) + " --help", r, said) == 0 && said.starts_with(std::string("usage: q4o ") + c));
    assert(run("serve Q --port 1 --help", r, said) == 0 && said.find("--default-temp X") != std::string::npos && said.find("--draft") == std::string::npos);
    assert(run("run --help", r, said) == 0 && said.find("--max-tokens, -n N") != std::string::npos && said.find("--trace-blocks") > said.find("study options:"));
    assert(run("info /nonexistent", r, said) == 1 && said.find("No such file") != std::string::npos);
    puts("test_commands OK");
}
