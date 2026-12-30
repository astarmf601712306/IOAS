"""Combine complete static benchmark rounds for one paper preset."""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


POINT = ["dataset", "sweep", "t", "extent", "placement", "alpha_source", "alpha_scale"]
SETTINGS = ["queries", "query_hash", "alpha_mean", "warmup", "repeat"]


def summarize(files):
    settings = {}
    groups = defaultdict(list)
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                point = tuple(row[k] for k in POINT)
                inputs = tuple(row[k] for k in SETTINGS)
                if settings.setdefault(point, inputs) != inputs:
                    raise ValueError(f"Inconsistent inputs or round counts for {point}")
                groups[point, row["method"]].append(row)

    if not groups:
        raise ValueError("No benchmark rows")
    for (point, method), rows in groups.items():
        queries, _, _, warmup, repeats = settings[point]
        if int(repeats) != len(rows) or sorted(int(r["round"]) for r in rows) != list(range(1, len(rows) + 1)):
            raise ValueError(f"Missing or duplicate rounds for {point}, {method}")
        build = [float(r["build_ms"]) for r in rows]
        sizes = [int(r["index_bytes"]) for r in rows]
        times = []
        if rows[0]["sweep"] != "build":
            times = [float(r["query_us"]) for r in rows]
        if any(not math.isfinite(x) or x < 0 for x in build + times + sizes):
            raise ValueError(f"Invalid measurement for {point}, {method}")
        yield [*point, method, queries, warmup, repeats,
               statistics.mean(build), statistics.mean(sizes),
               statistics.mean(times) if times else "",
               statistics.stdev(times) if len(times) > 1 else ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="Round CSVs from a single run")
    args = parser.parse_args()
    try:
        rows = list(summarize(args.files))
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(POINT + ["method", "queries", "warmup", "repeat", "mean_build_ms",
                             "mean_index_bytes", "mean_query_us", "stdev_query_us"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
