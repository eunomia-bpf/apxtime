#!/usr/bin/env bash
# SDE acceptance suite for the APX pipeline (design: 2026-12-10 spec)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
SDE=$ROOT/sde-external-9.58.0-2025-06-16-lin/sde64
TESTS=$(find $ROOT/build/vm/compat/apx-jit -maxdepth 2 \( -name apx_lifter_test \
    -o -name apx_patch_test -o -name apx_ebpf_jit_test -o -name apx_feature_test \))
FAIL=0
echo "== unit tests under SDE -future =="
for t in $TESTS; do
    echo "-- $(basename $t)"
    if ! $SDE -future -- $t > /tmp/sde_$(basename $t).log 2>&1; then
        echo "   FAIL (see /tmp/sde_$(basename $t).log)"; FAIL=1
    else
        grep -hE "PASSED|OK \(" /tmp/sde_$(basename $t).log | tail -2
    fi
done
echo "== native-vs-SDE SIGILL probe (APX encoding evidence) =="
LIFT=$(find $ROOT/build/vm/compat/apx-jit -name apx_lifter_test | head -1)
if [ -n "$LIFT" ]; then
    if "$LIFT" >/dev/null 2>&1; then
        echo "NOTE: native run passed (APX features may be inactive)"
    else
        echo "OK: native failure => JIT emitted APX encodings (expected on non-APX host)"
    fi
fi
exit $FAIL
