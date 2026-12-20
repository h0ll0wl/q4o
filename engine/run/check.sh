#!/bin/bash
# [P=PACK] check.sh   (on the board, as root, in the engine directory) every correctness check, a few minutes. Non-zero if one fails; KLD is for a person
. "$(dirname "$0")/../site.sh"
P=${P:-$Q4O_DATA/qwen4.q4o}; T=oracle/prompts; bad=0
step() { echo "##### $*"; "$@" 2>&1 | tr '\r' '\n' | grep -v -E "^position|  OK$|drift$"; [ "${PIPESTATUS[0]}" = 0 ] || { echo "STEP FAILED"; bad=1; }; }
step build/q4o-check $P blocks $T/long.tok -n 160  # with 24 a single rounding jump decides the p95
step build/q4o-check $P qsa $T/long.tok
step build/q4o-check $P long $T/long.tok
step build/q4o-check $P split $T/long.tok -n 8
step build/q4o-check $P kld $Q4O_DATA/oracle/kld-base-dense.bin
step build/q4o-check $P prefill $T/long.tok -n 24
step build/q4o-check $P state $T/long.tok
step build/q4o-check $P kld-prefill $Q4O_DATA/oracle/kld-base-dense.bin
exit $bad
