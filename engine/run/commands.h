// The command line: q4o COMMAND ..., and the form without a command (q4o PACK --serve PORT ...), which units and scripts use.
#pragma once
#include "request.h"
constexpr char Q4O_RELEASE[] = "0.1.0";

// Fills r and returns -1: run it. Otherwise the exit code, and all is said and done: help, info, a bad option (2). check, convert
// and model become another program.
int start(int argc, char ** argv, request & r);
