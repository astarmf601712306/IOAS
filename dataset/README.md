# Interval datasets

The repository includes the WebKit and Books intervals used in the paper.
To run another dataset, prepare its CSV in this directory and pass the
corresponding ID to `benchmark_ioas` with `--dataset=<ID>`. Filenames are
case-sensitive on Linux.

| ID | Dataset | File | Included | Valid intervals | Domain span | Mean length / span |
|---:|---|---|:---:|---:|---:|---:|
| 0 | WebKit | `webkit.csv` | Yes | 2,151,843 | 484,566,497 | 0.039915 |
| 1 | Books | `books.csv` | Yes | 2,295,260 | 31,507,200 | 0.070395 |
| 2 | BTC | `BTC.csv` | No | 2,538,921 | 6,876,400 | 0.000333 |
| 3 | Renfe | `renfe.csv` | No | 38,753,060 | 52,163,412 | 0.000192 |
| 4 | Taxis | `taxi.csv` | No | 170,099,643 | 31,684,838 | 0.000023 |

These are the statistics in Table 2 of the paper. Use them to check a
conversion. Different releases of the source data may yield different counts.

## File format

Write one interval per line as two nonnegative decimal integers separated by
a comma, with the start first. Omit the header. For example,

```csv
0,240
120,600
```

The [benchmark loader](../performance/benchmark_ioas.cpp) discards rows with
`start >= end`, then subtracts the minimum retained start from both endpoints.
The domain span is the maximum retained end minus the minimum retained start.
The normalized endpoints and query right endpoints must fit in a signed
32-bit integer. Keep duplicate intervals and preserve row order, since the
benchmark uses row positions to assign weights and generate queries.

## Included datasets

### WebKit

Each interval records how long a file path remained unchanged in the
[WebKit Git history](https://github.com/WebKit/WebKit) during 2001–2016.
The conversion uses timestamps in seconds, closes outstanding intervals at
the end of the observation window and shifts the time origin to zero.
The CSV contains only interval endpoints. Of its 2,151,913 rows, 70 are
discarded by the loader.

### Books

Each interval represents a book loan at the Aarhus municipal libraries in
2013. The input comes from the
[Aarhus Kommune library transactions](https://www.opendata.dk/city-of-aarhus/transaktionsdata-fra-aarhus-kommunes-biblioteker).
The records have been paired and converted to start and end offsets in
seconds. The file contains 2,312,602 rows, including 17,342 zero-length
intervals that the loader discards.

After normalizing line endings and field separators, the included file
matches both `AARHUS-BOOKS_2013.dat.gz` from
[HINT](https://github.com/pbour/hint/tree/main/samples) and `books.zip` from
[Independent Range Sampling on Interval Data](https://github.com/amgt-d1/IRS-interval/tree/main/source/dataset).

## Preparing additional datasets

### BTC

Use each price record's low and high as the two endpoints. For the
experimental snapshot, download the
[prepared BTC archive](https://github.com/amgt-d1/IRS-interval/blob/main/source/dataset/BTC.zip)
and run the following Python 3 code in a directory containing `BTC.zip`
and no existing `BTC.csv`. The archive contains 3,766,762 rows with prices
already in cents. The conversion truncates fractional cents in 366 rows
to match the integer endpoints used in the experiments.

```python
from decimal import Decimal
from zipfile import ZipFile

with ZipFile("BTC.zip") as archive, archive.open("BTC.csv") as source, open(
    "BTC.csv", "x", encoding="ascii"
) as output:
    for row in source:
        low, high = row.decode("ascii").strip().split(",")
        output.write(f"{int(Decimal(low))},{int(Decimal(high))}\n")
```

Place the resulting `BTC.csv` in this directory. If starting from
[Bitcoin Historical Data, version 5](https://www.kaggle.com/datasets/swaptr/bitcoin-historical-data/versions/5),
multiply `Low` and `High` in dollars by 100 before truncating to integer cents.

### Renfe

Use the departure and arrival timestamps of each trip in the
[Spanish Rail Tickets Pricing dataset](https://www.kaggle.com/datasets/thegurusteam/spanish-high-speed-rail-system-ticket-pricing).
Convert both timestamps to whole seconds relative to the same origin at
or before the earliest endpoint. Preserve the order of the records and save
the two columns as `renfe.csv`.

### Taxis

Download the twelve 2009 Yellow Taxi Parquet files from the
[New York City Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
into one directory. Keep the names `yellow_tripdata_2009-01.parquet`
through `yellow_tripdata_2009-12.parquet`. Run the following commands from
the repository root. Only the converter and its tests require PyArrow.

```bash
python3 -m pip install pyarrow
python3 scripts/prepare_taxi_fares.py --input-dir /path/to/tlc --output-dir dataset
```

The [converter](../scripts/prepare_taxi_fares.py) streams the files in
calendar order and preserves each file's row order. It converts
`Trip_Pickup_DateTime` and `Trip_Dropoff_DateTime` to whole seconds since
`2009-01-01 00:00:00` without converting time zones. It drops rows with
`start >= end` and keeps duplicate intervals and trips that end in 2010.
It writes two headerless files from the same retained rows.

| File | Fields | Purpose |
| --- | --- | --- |
| `taxi.csv` | `start,end` | Taxis intervals for all experiments |
| `taxi.fare.csv` | `start,end,fare` | Original endpoints and raw `Fare_Amt` for Figure 7(b) |

The converter refuses to overwrite either file. If you already have
`dataset/taxi.csv`, append `--verify-existing` to the conversion command.
It checks every retained endpoint pair in sequence and writes only the
fare file. Equal endpoint pairs cannot distinguish duplicate trips, so keep
their original order. The experimental snapshot retained 170,099,643 of
170,896,055 rows with a mean fare of approximately 9.89611347.

For Figure 7(b), pass `--dataset=4 --fare-file=../dataset/taxi.fare.csv`
when running `benchmark_ioas` from `performance/`. The benchmark divides each fare by
twice the mean over all retained trips, giving a mean α of 0.5. IOAS keeps
β = 1 / (end − start). Weighted IRS uses α alone. Leave fares unscaled
during preparation.

Run `python3 correctness_test/test_prepare_taxi_fares.py` from the repository
root to test the converter with temporary synthetic files.

## Data attribution and terms

The repository's [MIT license](../LICENSE) covers the software. The data
sources retain their own terms. The
[Aarhus metadata](https://admin.opendata.dk/api/3/action/package_show?id=transaktionsdata-fra-aarhus-kommunes-biblioteker)
lists [CC0](https://creativecommons.org/publicdomain/zero/1.0/) for the
specific resource `Transaktioner 2013` and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the collection.
Consult the linked sources for terms applicable to any further use or
redistribution.
