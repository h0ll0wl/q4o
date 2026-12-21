// q4o where there is no CUDA: the commands that need no GPU (convert, model, info). The engine itself is cli.cpp.
#include "commands.h"
#include <cstdio>

int main(int argc, char ** argv) {
    request r;
    if (const int rc = start(argc, argv, r); rc >= 0) return rc;
    fprintf(stderr, "q4o: this one was built without CUDA and cannot run a model: do that on a board\n");
    return 1;
}
