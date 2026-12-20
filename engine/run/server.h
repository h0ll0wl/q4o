#pragma once
#include "forward.h"
#include "request.h"
int serve(q4o_ctx *, const request &);  // until SIGTERM or SIGINT; the exit code
