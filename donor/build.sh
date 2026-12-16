#!/bin/sh
set -eu
# Build llama.cpp aa16847d7c49c1094d076dc8e1cdd2413b485a98 with shared libraries.
: "${LLAMA_SRC:?point to the pinned llama.cpp tree}"
: "${LLAMA_LIB:?point to its shared library directory}"
mkdir -p work
c++ -std=c++17 -O2 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" donor/logits.cpp \
    -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -lggml -lggml-base -o work/logits
