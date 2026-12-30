"""Exercise the optional taxi converter on temporary synthetic Parquet files."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_taxi_fares import DROPOFF, FARE, PICKUP, prepare


class TaxiConversionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.output = self.source / "dataset"
        self.output.mkdir()
        self.pairs = self.output / "taxi.csv"
        self.fares = self.output / "taxi.fare.csv"
        for month in range(1, 13):
            self.write(month, [("2009-01-01 00:00:10", "2009-01-01 00:00:30", month)])

    def write(self, month, trips):
        fields = {name: list(values) for name, values in zip([PICKUP, DROPOFF, FARE], zip(*trips))}
        pq.write_table(pa.table(fields), self.source / f"yellow_tripdata_2009-{month:02d}.parquet")

    def test_order_filter_and_cross_year(self):
        begin, end = "2009-01-01 00:00:10", "2009-01-01 00:00:30"
        self.write(1, [(end, begin, 5), (begin, end, 0.25), (begin, begin, 90), (begin, end, 0)])
        self.write(12, [("2009-12-31 23:59:00", "2010-01-01 00:02:00", 101)])
        prepare(self.source, self.output)
        intervals = self.pairs.read_text().splitlines()
        self.assertEqual(intervals, ["10,30"] * 12 + ["31535940,31536120"])
        data = [line.rsplit(",", 1) for line in self.fares.read_text().splitlines()]
        self.assertEqual([row for row, fare in data], intervals)
        self.assertEqual([float(fare) for row, fare in data], [0.25, 0, *range(2, 12), 101])
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output, verify_existing=True)

    def test_existing_intervals_are_preserved(self):
        rows = "20,10\n" + "10,30\n" * 12 + "40,40\n"
        self.pairs.write_text(rows)
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output)
        prepare(self.source, self.output, verify_existing=True)
        self.assertEqual(self.pairs.read_text(), rows)
        self.assertEqual(len(self.fares.read_text().splitlines()), 12)

    def test_reject_misaligned_intervals(self):
        for rows in ("11,30\n" * 12, "10,30\n" * 11, "10,30\n" * 13):
            with self.subTest(rows=rows):
                self.pairs.write_text(rows)
                with self.assertRaises(ValueError):
                    prepare(self.source, self.output, verify_existing=True)
                self.assertFalse(self.fares.exists())

    def test_invalid_fares_do_not_leave_outputs(self):
        for fare in (None, -1.0, float("nan"), float("inf")):
            with self.subTest(fare=fare):
                self.write(12, [("2009-12-31 23:59:00", "2010-01-01 00:02:00", fare)])
                with self.assertRaises(ValueError):
                    prepare(self.source, self.output)
                self.assertFalse(self.pairs.exists())
                self.assertFalse(self.fares.exists())

    def test_zero_mean_is_rejected(self):
        for month in range(1, 13):
            self.write(month, [("2009-01-01 00:00:10", "2009-01-01 00:00:30", 0.0)])
        with self.assertRaisesRegex(ValueError, "positive mean"):
            prepare(self.source, self.output)
        self.assertFalse(self.pairs.exists())
        self.assertFalse(self.fares.exists())

    def test_csv_and_parquet_batch_boundaries(self):
        n = 220000  # More than one 1 MiB CSV block and several Parquet batches.
        batch = pa.table({
            PICKUP: ["2009-01-01 00:00:05"] * n,
            DROPOFF: ["2009-01-01 00:00:30"] * n,
            FARE: [7.25] * n,
        })
        pq.write_table(batch, self.source / "yellow_tripdata_2009-02.parquet")
        self.pairs.write_bytes(b"10,30\n" + b"5,30\n" * n + b"10,30\n" * 10)
        prepare(self.source, self.output, verify_existing=True)
        with self.fares.open() as source:
            self.assertEqual(sum(1 for _ in source), n + 11)

    def test_missing_month(self):
        (self.source / "yellow_tripdata_2009-09.parquet").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "2009-09"):
            prepare(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
