"""Prepare the ordered 2009 NYC yellow taxi intervals and fares for Figure 7(b)."""

import argparse
import math
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as csv
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit("Install PyArrow with python3 -m pip install pyarrow") from exc


PICKUP = "Trip_Pickup_DateTime"
DROPOFF = "Trip_Dropoff_DateTime"
FARE = "Fare_Amt"
EPOCH = pa.scalar(datetime(2009, 1, 1), type=pa.timestamp("s"))
ENDPOINTS = pa.schema([("start", pa.int64()), ("end", pa.int64())])
TRIPS = ENDPOINTS.append(pa.field("fare", pa.float64()))


def seconds(values):
    if values.null_count:
        raise ValueError("Missing pickup or dropoff time")
    if pa.types.is_timestamp(values.type):
        if values.type.tz is not None:
            raise ValueError("TLC timestamps must be local times without a time zone")
        times = pc.cast(values, pa.timestamp("s"))
    else:
        times = pc.strptime(values, format="%Y-%m-%d %H:%M:%S", unit="s")
    return pc.cast(pc.subtract(times, EPOCH), pa.int64())


def trips(files):
    for path in files:
        with pq.ParquetFile(path) as source:
            missing = {PICKUP, DROPOFF, FARE}.difference(source.schema_arrow.names)
            if missing:
                raise ValueError(f"{path.name} is missing {sorted(missing)}")
            for batch in source.iter_batches(columns=[PICKUP, DROPOFF, FARE]):
                start, end = seconds(batch[PICKUP]), seconds(batch[DROPOFF])
                fares = pc.cast(batch[FARE], pa.float64())
                rows = pa.record_batch([start, end, fares], schema=TRIPS)
                valid = rows.filter(pc.less(start, end))
                if valid.num_rows:
                    f = valid["fare"]
                    if f.null_count or not pc.all(pc.is_finite(f)).as_py() or pc.min(f).as_py() < 0:
                        raise ValueError(f"{path.name} contains an invalid fare on a retained row")
                    if pc.min(valid["start"]).as_py() < 0:
                        raise ValueError(f"{path.name} contains a trip starting before 2009")
                    yield valid


def retained_intervals(reader):
    for batch in reader:
        if any(col.null_count or pc.min(col).as_py() < 0 for col in batch.columns):
            raise ValueError("Expected nonnegative integer endpoints in taxi.csv")
        valid = batch.filter(pc.less(batch["start"], batch["end"]))
        if valid.num_rows:
            yield valid


def verify_order(batches, path):
    """Compare two streams even when the CSV and Parquet batch boundaries differ."""
    with csv.open_csv(
        path, read_options=csv.ReadOptions(column_names=ENDPOINTS.names),
        convert_options=csv.ConvertOptions(column_types=ENDPOINTS),
    ) as reader:
        previous = retained_intervals(reader)
        pending = None
        checked = 0
        for batch in batches:
            expected = batch.select(ENDPOINTS.names)
            while expected.num_rows:
                if pending is None or not pending.num_rows:
                    pending = next(previous, None)
                if pending is None:
                    raise ValueError(f"taxi.csv ended after {checked} retained rows")
                n = min(pending.num_rows, expected.num_rows)
                if not pending.slice(0, n).equals(expected.slice(0, n)):
                    raise ValueError(f"taxi.csv differs in retained rows {checked+1} to {checked+n}")
                pending, expected = pending.slice(n), expected.slice(n)
                checked += n
            yield batch
        if (pending is not None and pending.num_rows) or next(previous, None) is not None:
            raise ValueError(f"taxi.csv contains extra retained rows after row {checked}")


def prepare(input_dir, output_dir, verify_existing=False):
    files = [input_dir / f"yellow_tripdata_2009-{m:02d}.parquet" for m in range(1, 13)]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing monthly input {path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    intervals, fares = output_dir / "taxi.csv", output_dir / "taxi.fare.csv"
    outputs = [fares] if verify_existing else [intervals, fares]
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    batches = trips(files)
    if verify_existing:
        batches = verify_order(batches, intervals)

    count, low, high, sums = 0, math.inf, 0, []
    options = csv.WriteOptions(include_header=False)
    with TemporaryDirectory(dir=output_dir) as tmp:
        stage = Path(tmp)
        with ExitStack() as stack:
            def writer(name, schema):
                output = stack.enter_context((stage / name).open("wb"))
                return stack.enter_context(csv.CSVWriter(output, schema, write_options=options))

            values = writer(fares.name, TRIPS)
            if not verify_existing:
                pairs = writer(intervals.name, ENDPOINTS)
            for batch in batches:
                if not verify_existing:
                    pairs.write_batch(batch.select(ENDPOINTS.names))
                values.write_batch(batch)
                count += batch.num_rows
                low = min(low, pc.min(batch["start"]).as_py())
                high = max(high, pc.max(batch["end"]).as_py())
                sums.append(pc.sum(batch["fare"]).as_py())

        total = math.fsum(sums)
        if not count or total <= 0 or not math.isfinite(total):
            raise ValueError("Retained trips must have a finite, positive mean fare")
        if high - low > 2**31 - 1:
            raise ValueError("Interval span exceeds INT_MAX")
        # Publish complete files without replacing anything created during conversion.
        with ExitStack() as rollback:
            for path in outputs:
                os.link(stage / path.name, path)
                rollback.callback(path.unlink)
            rollback.pop_all()
    print(f"Retained {count:,} trips, domain span {high-low:,} s, mean fare {total/count:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of 12 monthly Parquet files")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset"), help="Default is dataset/")
    parser.add_argument("--verify-existing", action="store_true",
                        help="Check each retained interval against taxi.csv and write only taxi.fare.csv")
    args = parser.parse_args()
    try:
        prepare(args.input_dir, args.output_dir, args.verify_existing)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
