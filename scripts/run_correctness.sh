#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ ! -x correctness_test/test_sampling_correctness ]]; then
  g++ -std=c++17 -O3 correctness_test/test_sampling_correctness.cpp \
    -o correctness_test/test_sampling_correctness
fi

./correctness_test/test_sampling_correctness
