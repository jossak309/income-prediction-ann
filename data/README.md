# Data

| File | What it is | Source |
|---|---|---|
| `raw/kaggle-data-science-ai-ml-salaries-2025.csv.gz` | The Kaggle file `salaries.csv`, gzipped (151,445 rows, 11 columns). pandas reads it directly. | [Kaggle](https://www.kaggle.com/datasets/adilshamim8/salaries-for-data-science-jobs), Adil Shamim, version 15, downloaded 5 December 2026 |
| `raw/wikipedia-gdp-nominal-per-capita-2026-12-05.html` | The Wikipedia page the scraper reads, saved on 5 December 2026 (page last edited 24 November 2026). | [Wikipedia](https://en.wikipedia.org/wiki/List_of_countries_by_GDP_(nominal)_per_capita) |
| `scraped/gdp-per-capita-by-country.csv` | One row per country or territory: ISO code, the GDP per capita used, which source and year it came from, and all three figures. | Output of `src/scrape_gdp.py` |
| `processed/` | Cleaned records and the cleaning log. Not stored in the repository; `src/prepare.py` creates them. | Output of `src/prepare.py` |

## Licences

* The salary data is under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/); the cleaned records derived from it are shared under the same licence.
* Wikipedia text is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and so is the scraped GDP table derived from it; the figures come from the IMF, the World Bank and the United Nations.

## Checksums (SHA-256)

* `salaries.csv` as downloaded (uncompressed): `e547d089f2c153477d5658118a8f9f74a79d1513ca527050513f590577dc94ac`
* `wikipedia-gdp-nominal-per-capita-2026-12-05.html`: `f60afcbd4e154bbc50a90825f7f550cb3ad2c78da8b035730d37aa71594eb006`
