# IOAS repository manifest

The two tracked CSV files are the input snapshots for WebKit and Books.

| Location | Files | Purpose |
| --- | ---: | --- |
| Repository root | 5 | README, manifest, MIT license, Git attributes and ignore rules |
| `include/irs/` | 37 | Header-only indexes, Weighted-FIRAS, common types, random generators and sampling utilities |
| `correctness_test/` | 4 | Static and dynamic sampling tests, workload and converter tests |
| `performance/` | 1 | Benchmark executable source |
| `dataset/` | 3 | Two datasets and the [data guide](dataset/README.md) |
| `scripts/` | 7 | Build and run scripts, paper presets, summary and taxi preprocessing |
| `docs/` | 1 | [Paper experiment guide](docs/experiments.md) |

## Method names

| Benchmark row | Index header | Selection |
| --- | --- | --- |
| Ours-WIRS | [interval_tree_weighted.hpp](include/irs/indexes/interval_tree_weighted.hpp) | Default |
| Weighted-FIRAS | [weighted_firas.hpp](include/irs/baselines/weighted_firas.hpp) | `--methods=Ours-WIRS,Weighted-FIRAS` |
| Ours-IOAS | [ours_ioas.hpp](include/irs/indexes/ours_ioas.hpp) | Default |
| Ours-Scan | [ours_scan.hpp](include/irs/indexes/ours_scan.hpp) | Default |
| IT-Direct | [it_direct.hpp](include/irs/indexes/it_direct.hpp) | Default |
| Ours-UIRS | [interval_tree_uniform.hpp](include/irs/indexes/interval_tree_uniform.hpp) | `--show-uniform` |
| Ours-IOAS-Pure | [ours_ioas_pure.hpp](include/irs/indexes/ours_ioas_pure.hpp) | `--show-pure` |
| Ours-IOAS-Dyn | [ours_ioas_dynamic.hpp](include/irs/indexes/ours_ioas_dynamic.hpp) | `--run-dynamic` or `--full` |

Use `--methods=NAME,...` to select static methods by their benchmark row
names. Without `--build-only`, the driver runs the sample-size sweep.
Add `--run-extent-sweep` to vary the query width or `--full` to include both the extent sweep and
the dynamic workload. See the [benchmark instructions](README.md#benchmarks)
for complete commands.
