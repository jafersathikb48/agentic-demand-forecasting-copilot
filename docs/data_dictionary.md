# Data dictionary (`data/sales.parquet`, synthetic, seed 42)

| Column | Meaning |
|---|---|
| date | Day, 1095 days from 2023-01-01 |
| region, store, category, product | Hierarchy ids |
| sales | Observed units (censored on stockout days) |
| price | Daily unit price |
| promo | 1 if promoted (20% price cut plus a 15% lift) |
| holiday | 1 for 20 Dec to 2 Jan |
| stockout | 1 if sales were censored |

Generator effects: trend, weekly and yearly seasonality, price elasticity, noise, and
about 10% of products launched late (cold start). Category is assigned independently of store.
