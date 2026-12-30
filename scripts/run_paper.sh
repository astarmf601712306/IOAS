#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/run_paper.sh PRESET --dataset=NAME [--smoke] [--fare-file=PATH]
  fig5             Uniform nonempty placement and large sample sizes
  fig6             Weighted IRS, varying sample size and extent
  table3-weighted  Weighted IRS construction time and retained index size
  fig7a            Synthetic weight scaling
  fig7b            Real Taxis fares (default fare file: dataset/taxi.fare.csv)
Datasets: Books, Renfe, Taxis. Figure 7(b) requires Taxis.
--smoke keeps the dataset and parameter grid, but runs just two queries
per point, without warmup, and one measured round or build.
EOF
}

if [[ $# == 0 || $1 == --help ]]; then usage; exit 0; fi
preset=$1
shift
dataset=
smoke=0
fare=
for arg in "$@"; do
  case "$arg" in
    --dataset=*) dataset=${arg#*=} ;;
    --fare-file=?*) fare=${arg#*=} ;;
    --smoke) smoke=1 ;;
    *) usage >&2; exit 2 ;;
  esac
done

root=$(cd "$(dirname "$0")/.." && pwd)
case "$dataset" in
  Books) id=1; input=books.csv ;;
  Renfe) id=3; input=renfe.csv ;;
  Taxis) id=4; input=taxi.csv ;;
  *) usage >&2; exit 2 ;;
esac
ioas=Ours-IOAS,IT-Direct
weighted=Ours-WIRS,Weighted-FIRAS
theta=(1)
queries=1000
warmup=3
repeat=5
extra=()
case "$preset" in
  fig5)
    methods=$ioas
    extra=(--query-placement=uniform-nonempty --sizes=1000,10000,30000,100000,200000,300000)
    ;;
  fig6)
    methods=$weighted
    extra=(--run-extent-sweep)
    ;;
  table3-weighted)
    methods=$weighted
    extra=(--build-only)
    repeat=2
    warmup=0
    ;;
  fig7a)
    methods=$ioas
    theta=(0.01 0.1 1 10 100)
    extra=(--sizes=1000)
    ;;
  fig7b)
    if [[ $id != 4 ]]; then echo "Figure 7(b) requires --dataset=Taxis." >&2; exit 2; fi
    methods=$ioas,$weighted
    fare=${fare:-"$root/dataset/taxi.fare.csv"}
    if [[ $fare != /* ]]; then fare=$PWD/$fare; fi
    if [[ ! -r $fare ]]; then echo "Missing fare file. See dataset/README.md." >&2; exit 1; fi
    extra=("--fare-file=$fare")
    ;;
  *) usage >&2; exit 2 ;;
esac
if [[ -n $fare && $preset != fig7b ]]; then
  echo "--fare-file is only valid for fig7b." >&2; exit 2
fi
if [[ ! -r "$root/dataset/$input" ]]; then
  echo "Missing dataset/$input. See dataset/README.md." >&2; exit 1
fi
if ((smoke)); then queries=2; warmup=0; repeat=1; fi

cd "$root/performance"
if [[ ! -x benchmark_ioas ]]; then
  g++ -std=c++17 -O3 -DNDEBUG benchmark_ioas.cpp -o benchmark_ioas
fi
mkdir -p "$root/results"
out=$(mktemp -d "$root/results/$preset-$dataset.XXXXXXXX")
echo "Results: $out"
echo "Included methods: $methods"
echo "External baselines (HINT-Report and AWIT) are not run by this script."
{
  printf 'preset=%s\ndataset=%s\nsmoke=%s\nmethods=%s\n' "$preset" "$dataset" "$smoke" "$methods"
  printf 'queries=%s\nwarmup=%s\nrepeat=%s\n' "$queries" "$warmup" "$repeat"
  printf 'scales=%s\n' "${theta[*]}"
  if command -v git >/dev/null; then git rev-parse HEAD 2>/dev/null || true; fi
  if command -v sha256sum >/dev/null; then
    sha256sum benchmark_ioas "../dataset/$input"
    if [[ -n $fare ]]; then sha256sum < "$fare" | sed 's/  -$/  fare-input/'; fi
  fi
} > "$out/run.txt"

for scale in "${theta[@]}"; do
  ./benchmark_ioas --dataset="$id" --methods="$methods" --queries="$queries" \
    --warmup="$warmup" --repeat="$repeat" --extent=0.01 --alpha-scale="$scale" \
    "${extra[@]}" --csv="$out/rounds-$scale.csv" | tee -a "$out/run.txt"
done
