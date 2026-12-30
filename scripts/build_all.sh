#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

g++ -std=c++17 -O3 correctness_test/test_sampling_correctness.cpp \
  -o correctness_test/test_sampling_correctness

g++ -std=c++17 -O3 correctness_test/test_weighted_firas.cpp \
  -o correctness_test/test_weighted_firas

g++ -std=c++17 -O3 -DNDEBUG performance/benchmark_ioas.cpp \
  -o performance/benchmark_ioas

echo "Build complete."
