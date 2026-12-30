"""Exercise the compiled benchmark with small, temporary inputs."""

import csv
from pathlib import Path
import subprocess
import tempfile
import unittest


BENCHMARK = Path(__file__).resolve().parents[1] / "performance" / "benchmark_ioas"
FARES = "150,160,4.75\n100,120,9\n100,120,1.25\n"


class PaperWorkloads(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cwd = root / "performance"
        self.cwd.mkdir()
        data = root / "dataset"
        data.mkdir()
        # A large gap forces uniform placement to retry empty queries.
        (data / "books.csv").write_text("100,108\n1090,1100\n", encoding="ascii")
        # The fare rows must follow retained trips, before coordinate shifting.
        (data / "taxi.csv").write_text("150,160\n120,120\n100,120\n100,120\n", encoding="ascii")
        self.fares = data / "taxi.fare.csv"
        self.fares.write_text(FARES, encoding="ascii")

    def benchmark(self, *args, dataset=1, reject=False):
        output = self.cwd / "results.csv"
        if output.exists():
            output.unlink()
        result = subprocess.run(
            [str(BENCHMARK), f"--dataset={dataset}", "--queries=20", "--warmup=0",
             "--sizes=7", f"--csv={output}", *args],
            cwd=self.cwd, capture_output=True, text=True, timeout=30,
        )
        if reject:
            self.assertGreater(result.returncode, 0, result.stdout)
            return
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with output.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(rows)
        return rows

    def test_shared_uniform_queries(self):
        methods = ["Ours-IOAS", "IT-Direct"]
        rows = self.benchmark("--methods=" + ",".join(methods),
                              "--query-placement=uniform-nonempty", "--repeat=2",
                              "--run-extent-sweep", "--extent-values=0.01,0.1",
                              "--extent-sample-size=9")
        sweeps = [("sample_size", 7, 0.01), ("extent", 9, 0.01), ("extent", 9, 0.1)]
        self.assertCountEqual(
            [(r["method"], r["sweep"], int(r["t"]), float(r["extent"])) for r in rows],
            [(method, *sweep) for method in methods for sweep in sweeps] * 2,
        )
        self.assertEqual(len({r["query_hash"] for r in rows}), 2)
        for extent in (0.01, 0.1):
            group = [r for r in rows if float(r["extent"]) == extent]
            self.assertEqual(len({(r["query_hash"], r["attempts"]) for r in group}), 1)
            self.assertGreater(int(group[0]["attempts"]), 20)
        for r in rows:
            self.assertEqual(int(r["queries"]), 20)
            self.assertEqual(int(r["samples"]), 20 * int(r["t"]))

    def test_alpha_scale(self):
        default, unit, scaled = [
            self.benchmark("--methods=Ours-IOAS", *args)[0]
            for args in ([], ["--alpha-scale=1"], ["--alpha-scale=10"])
        ]
        for key in ("alpha_scale", "alpha_mean", "query_hash"):
            self.assertEqual(default[key], unit[key])
        self.assertEqual(default["alpha_source"], "synthetic")
        self.assertEqual(default["query_hash"], scaled["query_hash"])
        self.assertEqual(float(scaled["alpha_scale"]), 10)
        self.assertAlmostEqual(float(scaled["alpha_mean"]), 10 * float(default["alpha_mean"]))

    def test_taxi_fares(self):
        methods = ["Ours-WIRS", "Weighted-FIRAS", "Ours-IOAS", "IT-Direct"]
        rows = self.benchmark("--methods=" + ",".join(methods),
                              f"--fare-file={self.fares}", dataset=4)
        self.assertCountEqual([r["method"] for r in rows], methods)
        self.assertEqual(len({r["query_hash"] for r in rows}), 1)
        for r in rows:
            self.assertEqual(r["alpha_source"], "fare")
            self.assertAlmostEqual(float(r["alpha_mean"]), 0.5)
            self.assertEqual(int(r["samples"]), 140)

    def test_invalid_fares(self):
        for invalid in (FARES.replace("150,160", "50,60"), FARES.splitlines()[0],
                        FARES + "100,120,1\n", FARES.replace("4.75", "-1"),
                        FARES.replace("4.75", "nan"), "150,160,0\n100,120,0\n100,120,0\n"):
            with self.subTest(fares=invalid):
                self.fares.write_text(invalid, encoding="ascii")
                self.benchmark(f"--fare-file={self.fares}", dataset=4, reject=True)

    def test_invalid_options(self):
        for option in ("--methods=Unknown", "--query-placement=invalid", "--alpha-scale=0",
                       "--alpha-scale=nan", f"--fare-file={self.fares}"):
            with self.subTest(option=option):
                self.benchmark(option, reject=True)
        self.benchmark(f"--fare-file={self.fares}", "--alpha-scale=2", dataset=4, reject=True)

    def test_build_only(self):
        rows = self.benchmark("--methods=Weighted-FIRAS", "--build-only", "--repeat=2")
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r["round"] for r in rows}), 2)
        for r in rows:
            self.assertEqual((r["method"], r["sweep"]), ("Weighted-FIRAS", "build"))
            self.assertGreater(int(r["index_bytes"]), 0)
            self.assertGreaterEqual(float(r["build_ms"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
