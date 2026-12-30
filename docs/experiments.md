# Paper experiments

The [paper runner](../scripts/run_paper.sh) selects the methods shipped in
this repository. Each command below starts at the repository root and writes
a new directory under `results/`. Start with Books, which is included.
See the [data guide](../dataset/README.md) for Renfe and Taxis.

```bash
bash scripts/build_all.sh
bash scripts/run_correctness.sh
bash scripts/run_paper.sh fig5 --dataset=Books --smoke
```

Remove `--smoke` for a measured run. Smoke mode keeps all input intervals
and all parameter values, but runs just two queries per point, no warmup
and one timed round. Construction uses one build in this mode. Large
datasets still require enough memory for the full index.

## Coverage

| Paper result | Preset | Datasets | Included methods | External methods |
| --- | --- | --- | --- | --- |
| Figure 5 | `fig5` | Books, Renfe, Taxis | Ours-IOAS, IT-Direct | HINT-Report |
| Figure 6 | `fig6` | Books, Renfe, Taxis | Ours-WIRS, Weighted-FIRAS | AWIT |
| Table 3, right | `table3-weighted` | Books, Renfe, Taxis | Ours-WIRS, Weighted-FIRAS | AWIT |
| Figure 7(a) | `fig7a` | Books, Renfe, Taxis | Ours-IOAS, IT-Direct | HINT-Report |
| Figure 7(b) | `fig7b` | Taxis | Ours-IOAS, IT-Direct, Ours-WIRS, Weighted-FIRAS | HINT-Report, AWIT |

The [baseline notes](../README.md#baselines) give the upstream revisions
and benchmark adaptations. The scripts run only included methods. They
do not download data, fetch baseline code or fill in missing curves.

## Workloads

Each measured query configuration uses 1,000 queries, three warmup rounds
and five timed rounds. The same query batch is reused across methods and
sample sizes. The input generators use separate `std::mt19937` engines
initialized with 5489. By default we choose the left endpoint of a random
data interval and add a width of floor(eU), where U is the domain span.
The resulting right endpoint can exceed U. The default extent e is 0.01.

### Figure 5 — Uniformly placed queries

```bash
bash scripts/run_paper.sh fig5 --dataset=Books
```

The left endpoint is uniform over the integers from 0 to U − floor(eU),
inclusive. Empty overlap sets are rejected. A shared endpoint counts as
an overlap. Query generation and overlap counting take place before timing.
The sample sizes are 1,000, 10,000, 30,000, 100,000, 200,000 and 300,000.
The driver flag is `--query-placement=uniform-nonempty`. The separate
`--show-uniform` flag selects the Ours-UIRS sampler.

The following checks use the experimental input snapshots and GCC 11.4
with libstdc++. These counts are for 1,000 accepted queries at e = 0.01.

| Dataset | Proposals | Mean number of overlapping intervals |
| --- | ---: | ---: |
| Books | 1,000 | 183,115.942 |
| Renfe | 1,029 | 396,904.977 |
| Taxis | 1,000 | 1,702,665.584 |

### Figure 6 and Table 3 — Weighted IRS

```bash
bash scripts/run_paper.sh fig6 --dataset=Books
bash scripts/run_paper.sh table3-weighted --dataset=Books
```

Weighted IRS uses only the query-independent α weights. The first sweep
uses t = 10, 100, 500, 1,000, 5,000 and 10,000 at e = 0.01. The second uses
e = 0.001, 0.003, 0.01, 0.03 and 0.1 at t = 1,000. The two sweeps have
separate builds and separate measurements at their common point.

The table preset measures two independent builds per method and records
the retained index size immediately after construction. Convert milliseconds
to seconds by dividing by 1,000 and bytes to GiB by dividing by 2³⁰.
Retained index size excludes the shared input and peak construction workspace.

The released Ours-WIRS searches sorted arrays at each node by binary search.
The implementation measured in Table 3 also stored endpoint search arrays,
rank mappings and compressed rank information. On Books, this accounts for
about 43.84 MiB of additional storage in that implementation. The runner
measures the code in this repository, so construction, memory and query
costs can differ from those reported in the paper.

### Figure 7(a) — Scaling synthetic weights

```bash
bash scripts/run_paper.sh fig7a --dataset=Books
```

For θ = 0.01, 0.1, 1, 10 and 100, the driver regenerates the same base
weights and queries from their original seeds. It multiplies each base α
by θ once and leaves β = 1/|I| unchanged. The sample size is 1,000.
To run just one factor from the repository root, use the following command.

```bash
(cd performance && ./benchmark_ioas --dataset=1 --methods=Ours-IOAS,IT-Direct \
    --alpha-scale=0.1 --sizes=1000 --warmup=3 --repeat=5)
```

### Figure 7(b) — Real trip fares

Follow the [Taxis preparation steps](../dataset/README.md#taxis) first.
The converter streams the monthly Parquet files and writes both the
intervals and their raw fares. Then run

```bash
bash scripts/run_paper.sh fig7b --dataset=Taxis
```

The default fare file is `dataset/taxi.fare.csv`. A custom
`--fare-file=PATH` is relative to the directory where the script starts.
The driver checks endpoints before shifting coordinates and divides each
fare by twice the mean of all retained fares. The resulting α values have
mean 0.5. The IOAS methods retain β = 1/|I|. The weighted IRS methods use
only α. Both groups use the six sample sizes from Figure 6 at e = 0.01.

## Reading and combining results

The runner prints its output directory and writes `run.txt` and one
`rounds-*.csv` per scale. The log includes the preset settings,
the Git revision when available, and binary and input checksums when
`sha256sum` is installed. Static query time in μs covers sampling, restoring
draw order where applicable and consuming the output IDs. Each row holds
one timed round, with `query_us` averaged over that round's queries.
A single build is shared by the rows of each query sweep. Use the dedicated
table preset for independent measurements of construction.

To summarize one output directory, replace the example path below with
the directory printed by the runner. The summary uses only Python's standard
library.

```bash
run=results/fig5-Books.XXXXXXXX
python3 scripts/summarize_paper.py "$run"/rounds-*.csv > "$run/summary.csv"
```

For independently run baselines, export the same column names, units,
method labels and round numbering and pass their CSVs as additional
arguments. Use identical data, weights, queries and timing protocol.
The [summary tool](../scripts/summarize_paper.py) groups by method and
workload, checks round completeness and input metadata, and reports mean
times and the sample standard deviation across timed rounds. A single
round has no sample standard deviation. The query hash covers ordered
endpoint pairs and is independent of the sampling RNG.

These commands produce fresh measurements. The historical experiments
used a mix of one warmup with two timed rounds and three warmups with
five timed rounds. The presets apply the same protocol to all methods
in a query experiment. Machine load, compiler, implementation details and
sampler randomness can change timings and sample checksums.
