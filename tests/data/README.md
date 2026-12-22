# Test data

`m5_sample.parquet` and `m5_sample_future.parquet` are a small slice of the real M5
Forecasting Accuracy data (Walmart, via Zenodo record
[10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070), CC BY 4.0): stores
CA_1 and TX_1, items FOODS_3_090, HOBBIES_1_348 and HOUSEHOLD_1_110, the last 400 days of
history and the 28 future days. They let the tests and CI run without the 48 MB download.

Refresh them with `python -m src.data.m5 --write-test-sample`.
