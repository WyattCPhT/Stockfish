#!/bin/bash
# build and run the play-style preference tests (unit + UCI level).
# Run from the repository root after `make -C src build ARCH=...`:
#   tests/style_test.sh [path-to-engine]
# The engine binary is only needed for the UCI-level tests.

set -euo pipefail

SRC=src
EXE=${1:-src/stockfish}

echo "== building unit tests against $SRC objects"
if ! ls "$SRC"/*.o >/dev/null 2>&1; then
    echo "no engine object files found in $SRC; build the engine first (make -C src build)"
    exit 1
fi

OBJS=$(ls "$SRC"/*.o | grep -v "main\.o$" | sed "s|^$SRC/||" | tr '\n' ' ')
# The link runs inside $SRC because the embedded NNUE net is included by relative path.
# shellcheck disable=SC2086
(cd "$SRC" && g++ -std=c++17 -O1 -m64 -msse3 -mpopcnt -DUSE_POPCNT -DUSE_AVX2 -mavx2 -mbmi \
    -DUSE_SSE41 -msse4.1 -DUSE_SSSE3 -mssse3 -DUSE_SSE2 -msse2 -DIS_64BIT \
    -DARCH=x86-64-avx2 -DNDEBUG -I. ../tests/style_test.cpp $OBJS \
    -o ../tests/style_test.exe -lpthread -Wl,--no-as-needed -static)

echo "== running unit tests"
tests/style_test.exe

echo "== running UCI-level tests against $EXE"
python3 tests/style_preferences.py --stockfish-path "$EXE"
