# IOAS repository manifest

The release contains 48 tracked files. The two CSV files are the input
snapshots for the WebKit and Books benchmarks.

| Location | Files | Purpose |
| --- | ---: | --- |
| Repository root | 5 | README, manifest, MIT license, Git attributes and ignore rules |
| `include/irs/` | 34 | Header-only indexes, common types, random generators and sampling utilities |
| `correctness_test/` | 1 | Static and dynamic sampling tests |
| `performance/` | 1 | Benchmark executable source |
| `dataset/` | 3 | Two datasets and the [data guide](dataset/README.md) |
| `scripts/` | 4 | Build, correctness and two benchmark scripts |

## Method names

| Benchmark row | Index header | Selection |
| --- | --- | --- |
| Ours-WIRS | [interval_tree_weighted.hpp](include/irs/indexes/interval_tree_weighted.hpp) | Default |
| Ours-IOAS | [ours_ioas.hpp](include/irs/indexes/ours_ioas.hpp) | Default |
| Ours-Scan | [ours_scan.hpp](include/irs/indexes/ours_scan.hpp) | Default |
| IT-Direct | [it_direct.hpp](include/irs/indexes/it_direct.hpp) | Default |
| Ours-UIRS | [interval_tree_uniform.hpp](include/irs/indexes/interval_tree_uniform.hpp) | `--show-uniform` |
| Ours-IOAS-Pure | [ours_ioas_pure.hpp](include/irs/indexes/ours_ioas_pure.hpp) | `--show-pure` |
| Ours-IOAS-Dyn | [ours_ioas_dynamic.hpp](include/irs/indexes/ours_ioas_dynamic.hpp) | `--run-dynamic` or `--full` |

The driver always runs the sample-size sweep. Add `--run-extent-sweep`
to vary the query width or `--full` to include both the extent sweep and
the dynamic workload. See the [benchmark instructions](README.md#benchmarks)
for complete commands.
