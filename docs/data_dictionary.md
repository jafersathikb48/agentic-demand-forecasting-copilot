# Data dictionary

## Source

The [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
data: real daily unit sales of Walmart stores in California, Texas and Wisconsin from
2011-01-29 to 2016-05-22, with weekly prices and a calendar of events and SNAP days. It is
downloaded from the Zenodo mirror, record
[10.5281/zenodo.12636070](https://doi.org/10.5281/zenodo.12636070), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Zenodo record says the data
was taken over from the Kaggle competition, so the Kaggle competition rules may also apply
to some uses.

`make data` (or `python -m src.data.m5`) downloads `m5-forecasting-accuracy.zip` (48 MB)
to `data/raw/`, checks its SHA-256 checksum, and keeps:

- all 10 stores;
- the 15 best-selling items of each category (FOODS, HOBBIES, HOUSEHOLD) over the kept
  period, so 45 items and 450 store-item series;
- the last 1,095 days of history (2013-05-24 to 2016-05-22), from the first week an item
  had a listed price in a store.

Selecting best sellers keeps the series dense enough for daily forecasting; it also means
the results do not describe slow-moving or intermittent items.

## `data/sales.parquet` (history) and `data/future.parquet` (next 28 days, no sales)

| Column | Meaning |
|---|---|
| date | Day |
| region | State: CA, TX or WI |
| store | Store id, e.g. CA_1 |
| category | FOODS, HOBBIES or HOUSEHOLD |
| product | Item id, e.g. FOODS_3_090 |
| sales | Units sold that day (history only) |
| price | Weekly sell price listed for the store and item |
| discount | 1 if the price is at least 5% below the highest price of the previous 56 days (derived from real prices; M5 has no promotion flag) |
| event | 1 if the M5 calendar lists an event that day (national, religious, cultural or sporting) |
| snap | 1 on SNAP (food stamp) days in the store's state |

M5 has no stockout flag, so days with zero sales because an item was out of stock cannot be
told apart from days with no demand.
