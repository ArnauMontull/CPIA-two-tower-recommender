#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p build

SO_EXT="so"
if [ "$(uname -s)" = "Darwin" ]; then
    SO_EXT="dylib"
fi

gcc -O2 -fopenmp -Wall -Wextra -std=c99 -fPIC -shared topk.c topk_modelo.c -o "build/libtopk.${SO_EXT}" -lm
gcc -O2 -fopenmp -Wall -Wextra -std=c99 topk_cli.c topk.c topk_modelo.c -o build/topk -lm
gcc -O3 -fopenmp -Wall -Wextra -std=c99 topk_omp.c -o build/topk_omp -lm

echo "Compilacion completada: c/build/libtopk.${SO_EXT}, c/build/topk y c/build/topk_omp"
