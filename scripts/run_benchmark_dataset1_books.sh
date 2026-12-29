#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../performance"

if [[ ! -x benchmark_ioas ]]; then
  g++ -std=c++17 -O3 -DNDEBUG benchmark_ioas.cpp -o benchmark_ioas
fi

./benchmark_ioas --dataset=1 --queries=1000 --warmup=1 --repeat=1 \
  --sizes=10,100,500,1000,5000,10000
