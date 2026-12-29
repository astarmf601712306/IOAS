# Independent Overlap-Aware Sampling on Interval Data

**Kaijie Zhang, Junhao Gan, and Shangqi Lu**

*Proceedings of the ACM on Management of Data*, Vol. 5, No. 1 (SIGMOD), Article 33, February 2027.

[Quick start](#quick-start) · [Correctness tests](#correctness-tests) · [Benchmarks](#benchmarks) · [Datasets](dataset/README.md) · [Citation](#citation)

This repository provides C++17 implementations of static and fully dynamic
independent overlap-aware sampling (IOAS) on intervals. Given a query interval
$q$, the sampler draws intervals independently with replacement from the set
of intervals that overlap $q$. Each interval $I$ in that set has weight

$$
w(I,q) = \alpha(I) + \beta(I)\, |I \cap q|.
$$

The probability of drawing $I$ is its weight divided by the sum of the
overlapping intervals' weights. The sampler returns an empty result if that
sum is zero. The parameters $\alpha(I)$ and $\beta(I)$ are nonnegative.

## Quick start

Use a 64-bit C++17 compiler with support for `unsigned __int128` and
floating-point `std::from_chars`. The shell scripts use Bash and `g++`.
We tested the code with GCC 11.4 on Ubuntu 22.04. The indexes are header-only
and require no external C++ libraries.

```bash
git clone https://github.com/astarmf601712306/IOAS.git
cd IOAS
bash scripts/build_all.sh
bash scripts/run_correctness.sh
```

A successful test ends with `Overall: PASS`. To try ten queries on the
included WebKit data, run this command from the repository root.

```bash
(cd performance && ./benchmark_ioas --dataset=0 --queries=10 --warmup=0 --repeat=1 --sizes=10,1000)
```

To compile manually, use the following commands from the repository root.
You can substitute `clang++` with a compatible standard library for `g++`.

```bash
g++ -std=c++17 -O3 correctness_test/test_sampling_correctness.cpp -o correctness_test/test_sampling_correctness
g++ -std=c++17 -O3 -DNDEBUG performance/benchmark_ioas.cpp -o performance/benchmark_ioas
```

The run scripts compile a missing executable. After changing a header or
source file, run `bash scripts/build_all.sh` again to rebuild both programs.

## Repository structure

| Path | Contents |
| --- | --- |
| [include/irs/indexes](include/irs/indexes) | Public index classes and their implementations |
| [include/irs/sampling](include/irs/sampling) | Alias, block, prefix and top-level samplers |
| [include/irs/common](include/irs/common) and [include/irs/random](include/irs/random) | Interval and query types, utilities and random number generation |
| [correctness_test](correctness_test) | Distribution and update tests |
| [performance](performance) | Command-line benchmark driver |
| [dataset](dataset/README.md) | Data files, provenance, input format and preprocessing |
| [scripts](scripts) | Build and run commands |

See the [manifest](MANIFEST.md) for a mapping from method names to headers.

## Correctness tests

```bash
bash scripts/run_correctness.sh
```

The tests compare empirical frequencies against probabilities computed
directly from small interval sets. For a query with positive total weight,
the suite checks the output size and support, then uses 50,000 draws to
measure total variation distance (TVD). Each reported `worst_tvd` is the
maximum across the queries in that test. The test threshold is 0.055.

The six static methods are `Ours-UIRS`, `Ours-WIRS`, `Ours-IOAS-Pure`,
`Ours-IOAS`, `Ours-Scan` and `IT-Direct`. The dynamic suite tests
`Ours-IOAS-Dyn` after bulk loading and after each of six deletions and six
insertions. It checks the number of active intervals and tree invariants,
then runs 14 queries in each of the 13 states. Cases include endpoint
contact, zero weights, empty overlaps and previously deleted intervals.

## Benchmarks

The default scripts run a sample-size sweep on WebKit or Books. Both use
1,000 queries, one warmup round and one timed round. Each script can take
several minutes on the full dataset.

```bash
bash scripts/run_benchmark_dataset0.sh
bash scripts/run_benchmark_dataset1_books.sh
```

For custom runs, start in the repository root and use the `performance`
directory as the working directory so the executable can find `../dataset/`.

```bash
cd performance
./benchmark_ioas --help

# Sample-size sweep on Books
./benchmark_ioas --dataset=1 --queries=1000 --sizes=10,100,500,1000,5000,10000

# Add an extent sweep at a fixed sample size
./benchmark_ioas --dataset=0 --run-extent-sweep --extent-sample-size=1000

# Add the dynamic workload and check the index after each phase
./benchmark_ioas --dataset=1 --run-dynamic --validate-dynamic

# Run all three workloads on WebKit
./benchmark_ioas --dataset=0 --full
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--dataset` | `0` | Dataset ID from the [data guide](dataset/README.md) |
| `--queries` | `1000` | Queries per round |
| `--warmup`, `--repeat` | `1`, `1` | Warmup and timed rounds |
| `--sizes` | `10,100,500,1000,5000,10000` | Sample sizes for the first sweep |
| `--extent` | `0.01` | Query width as a fraction of the domain span |
| `--run-extent-sweep` | Off | Also vary the query width |
| `--extent-values` | `0.001,0.003,0.01,0.03,0.1` | Fractions for the extent sweep |
| `--extent-sample-size` | `1000` | Draws per query in the extent sweep |
| `--run-dynamic` | Off | Also run the five-round replacement workload |
| `--dynamic-sample-size` | `1000` | Draws per dynamic query |
| `--dynamic-seed` | Based on dataset ID | Unsigned 64-bit seed for the dynamic workload |
| `--validate-dynamic` | Off | Check invariants with `--run-dynamic` or `--full` |
| `--full` | Off | Enable both the extent sweep and dynamic workload |
| `--show-uniform`, `--show-pure` | Off | Include `Ours-UIRS` and `Ours-IOAS-Pure` |

Pass values as `--name=value`. Query counts, sample sizes and timed rounds
must be positive. A warmup count of zero is valid. Extents must be finite
fractions in $(0,1]$. Invalid options and malformed data produce an error and
a nonzero exit status.

### Workload and output

The driver draws a data interval uniformly at random and uses its left
endpoint as the start of the query. It sets the query width to
`floor(extent * domain_size)`. The default weights use a uniform random
$\alpha(I)$ and $\beta(I)=1/|I|$. Weighted IRS uses the fixed weight
$\alpha(I)$. The generator for query positions and the generator for
$\alpha$ each start from seed 5489.

The static tables report construction time in milliseconds, index size in
MiB and mean query time in microseconds. The checksum consumes the sampled
IDs during a run. Some static samplers initialize their random number
generators with `std::random_device`, so checksums can vary across runs.
Use the distribution tests to check correctness.

For methods with multinomial batching enabled, the top-level sampler uses
multinomial counts when the sample size is at least 32 times the number of
positive-weight candidates. Otherwise it draws from an alias table. Batched
static sampling randomly permutes the grouped draws before returning them.

The dynamic benchmark uses the segment-vector backend. It shuffles the
interval IDs, starts with half of them active (rounded down) and holds
the rest in reserve. `R0` corresponds to the initial state. In each of
`R1` through `R5`, it replaces a disjoint fifth of the initial set with
the same number of reserve intervals, allowing for rounding. The active
count is unchanged at the end of each round. The output includes update
latency per operation, query latency, retained memory, rebuild counts and
tree height. Optional validation runs outside the timed operations.

The repository includes the IOAS and weighted IRS implementations and the
direct and scan baselines. Third-party implementations, including HINT,
HINTm and AWIT, are distributed separately by their authors.

## Datasets

WebKit (ID 0) and Books (ID 1) are included. The [data guide](dataset/README.md)
describes how to prepare BTC (ID 2), Renfe (ID 3) and Taxis (ID 4).
The driver reads headerless CSV rows of the form `start,end`, skips
`start >= end` and shifts the smallest retained start to zero.

Two closed intervals $[l,r]$ and $[a,b]$ overlap if $l \le b$ and $r \ge a$.
Their overlap length is $\max(0,\min(r,b)-\max(l,a))$. Touching at an
endpoint counts as overlap but contributes zero length.

## Citation

```bibtex
@article{zhang2027ioas,
  author  = {Zhang, Kaijie and Gan, Junhao and Lu, Shangqi},
  title   = {Independent Overlap-Aware Sampling on Interval Data},
  journal = {Proceedings of the ACM on Management of Data},
  year    = {2027},
  volume  = {5},
  number  = {1 (SIGMOD)},
  articleno = {33},
  month   = feb
}
```

## License and acknowledgments

The code is available under the [MIT License](LICENSE). The datasets have
their own sources and terms, described in the [data guide](dataset/README.md).
The random number generator uses [xoroshiro128+](https://prng.di.unimi.it/xoroshiro128plus.c)
by David Blackman and Sebastiano Vigna.
