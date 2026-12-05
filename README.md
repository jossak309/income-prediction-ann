# Income prediction model: what do data jobs pay?

An **artificial neural network (ANN)** that predicts the annual salary of data, AI and analytics jobs from the job family, experience level, work setting, company size and country. It is built in **Python** on 71,162 salary records from a **Kaggle** dataset, enriched with GDP per capita collected by **web scraping** Wikipedia, and compared with four other **regression techniques**.

**[Open the interactive dashboard](https://jossak309.github.io/income-prediction-ann/)**: the trained ANN runs in your browser and estimates a salary for any job family, experience level and country.

**[Read the notebook](notebooks/income-prediction.ipynb)**: the full analysis, with every output.

![The dashboard: a salary estimate for a mid-level data and BI analyst in India](images/dashboard.png)

## Results at a glance

| | |
|---|---|
| Data | 71,162 unique full-time salaries from 99 countries (151,445 rows in the Kaggle file) |
| Web scraping | GDP per capita for 219 countries and territories, from Wikipedia |
| ANN used | two hidden layers (64 and 32 neurons), L2 penalty 2; never predicts lower pay for more experience in 29,403 checks |
| ANN on test data | typical (median) error \$35,805; 46% of predictions within 25% of the actual salary |
| All five models | average error \$47,310 to \$47,896, within 1.2% of each other |
| What scraping added | 6.1% lower average error for countries with fewer than 100 records; no real change elsewhere |
| Likely range | prediction × 0.59 to × 1.67; contains 79.8% of test salaries |

## How it works

**1. Data (Kaggle).** [Data Science, AI & ML Job Salaries in 2025](https://www.kaggle.com/datasets/adilshamim8/salaries-for-data-science-jobs) by Adil Shamim: 151,445 reported salaries, 2020 to 2025. Exact duplicate rows (79,532, more than half the file) are dropped first, so the same record cannot sit in both the training and the test data. Full-time jobs are kept, which leaves 71,162 records from 99 countries.

**2. Web scraping (Wikipedia).** `src/scrape_gdp.py` reads the table on [List of countries by GDP (nominal) per capita](https://en.wikipedia.org/wiki/List_of_countries_by_GDP_(nominal)_per_capita) with `requests` and `BeautifulSoup`, matches each name to an ISO country code with `pycountry`, and keeps the IMF figure, or the World Bank or UN figure where the IMF has none. The salary data is 84% American, so most countries have only a few records; GDP per capita tells the model how pay levels differ between countries it has barely seen. The page used here was saved on 5 December 2026 and is kept in `data/raw/`.

**3. Cleaning and features.** `src/prepare.py` groups over 400 job titles into 11 job families, codes experience as a level from 0 (entry) to 3 (executive), groups countries with fewer than 100 records as *Other*, and joins GDP per capita by the employee's country. Log GDP per capita is standardised across the world's countries, each counted once: scaling across salary rows would put India 9.8 standard deviations below the mean, because most rows share the US figure.

**4. Models.** `src/train.py` predicts the log of salary with five regression techniques that get the same inputs: linear regression, ridge regression, random forest, gradient boosting and an ANN (scikit-learn's `MLPRegressor`, ReLU, early stopping). The data is split 80/20; models are compared with 5-fold cross-validation on the 56,929 training salaries and scored once on the 14,233 test salaries.

The ANN is tuned for accuracy and checked for plausibility. Each setting is scored with 3-fold cross-validation, then asked: across every country, job family, work setting and company size (9,801 combinations), does predicted pay ever fall when experience rises? The ANN used is the most accurate setting that never does.

| Hidden layers | L2 penalty | 3-fold CV R² (log) | Pay falls with experience (of 29,403 checks) |
|---|---|---|---|
| 64 and 32 | 1 | 0.3527 | 6 |
| 64 and 32 | 2 | 0.3485 | 0 |
| 64 and 32 | 3 | 0.3470 | 0 |
| 128 and 64 | 1 | 0.3531 | 2,773 |
| 128 and 64 | 2 | 0.3470 | 0 |
| 128 and 64 | 3 | 0.3447 | 0 |

An earlier version with weak regularisation and row-based GDP scaling scored slightly higher in cross-validation, but predicted about \$102,500 for an entry-level analyst in Nigeria, more than for one in the US, and lower pay for mid-level than for entry-level jobs in hundreds of combinations.

**5. Dashboard.** `src/build_dashboard.py` designs the dashboard in Python: each chart is a Plotly figure, and the trained ANN is exported as JSON and run in the browser, so the page needs no server and is hosted on GitHub Pages from `docs/`. Its predictions match scikit-learn's to within 0.00004% on the test rows checked.

## Using the dashboard

* **Estimate a salary.** Choose a job family, experience level, country, work setting and company size. The page runs the trained ANN and shows the predicted annual salary in US dollars, a likely range, and how many records the data has from that country. Countries with few records get a note that the estimate leans on GDP per capita.
* **The small chart** shows the same job at each experience level, so you can see how pay climbs from entry to executive.
* **How well it predicts** compares the five models on the test data and plots predicted against actual salaries.
* **What drives pay** ranks the ANN's inputs and shows the median salary at each experience level in every job family.
* **Pay follows national income** plots median salary against the scraped GDP per capita for every country with at least 10 records.
* Every chart has a **Show the numbers** table, and the page follows the light or dark theme chosen on the portfolio.

## Key terms

* **Log salary:** the models predict the logarithm of salary, so a 10% gap counts the same at \$40k and at \$400k; predictions are turned back into dollars.
* **R² (log):** the share of the variation in log salary the model explains; 1 is perfect, 0 is no better than predicting the average.
* **Average error / median error:** the mean and the median of the gap between predicted and actual salary, in dollars.
* **Cross-validation:** the training data is split into folds; each fold is predicted by a model trained on the others, which scores a model without touching the test data.
* **L2 penalty (alpha):** how strongly the ANN's weights are pushed towards zero; higher values give a smoother, more cautious model.
* **Permutation importance:** how much accuracy drops when one input's values are shuffled between rows.

## Results

On 14,233 test salaries the models never saw:

| Model | 5-fold CV R² (log) | Test R² (log) | Average error | Median error | Within ±25% | Pay falls with experience (of 29,403) |
|---|---|---|---|---|---|---|
| Gradient boosting | 0.372 | 0.378 | \$47,310 | \$35,226 | 47% | 901 |
| Random forest | 0.371 | 0.378 | \$47,348 | \$35,301 | 47% | 2,420 |
| Ridge regression | 0.353 | 0.357 | \$47,798 | \$35,617 | 46% | 0 |
| Linear regression | 0.353 | 0.357 | \$47,799 | \$35,614 | 46% | 0 |
| ANN (neural network) | 0.347 | 0.353 | \$47,896 | \$35,805 | 46% | 0 |

**What the scraped GDP figure added.** The same ANN trained without it, scored on the same test salaries:

| Test salaries | Rows | Average error without GDP | With GDP | R² without | R² with |
|---|---|---|---|---|---|
| All test rows | 14,233 | \$48,139 | \$47,896 | 0.348 | 0.353 |
| US and Canada | 12,862 | \$49,822 | \$49,569 | 0.229 | 0.236 |
| Outside the US and Canada | 1,371 | \$32,353 | \$32,210 | 0.279 | 0.273 |
| Countries grouped as Other | 299 | \$38,168 | \$35,850 | 0.114 | 0.134 |

**What the ANN relies on** (drop in test R² when one input is shuffled):

| Input | R² drop |
|---|---|
| Job family | 0.156 |
| Experience level | 0.151 |
| Country (one-hot) | 0.102 |
| GDP per capita (scraped) | 0.069 |
| On-site, hybrid or remote | 0.003 |
| Company size | 0.001 |
| Year | 0.000 |

## What the model shows

* Job family and experience level set most of the differences in pay; the country sets the level.
* All five techniques land within 1.2% of each other on average error. The ceiling comes from the data: job ads that state a pay range put the same job in twice, at the bottom and the top, and no model can tell the two apart.
* Gradient boosting was the most accurate, 1.2% below the ANN, but the tree models predicted lower pay for more experience in 901 (gradient boosting) and 2,420 (random forest) of 29,403 checks. Linear regression passes that check and was 0.2% more accurate than the ANN: on this data, a neural network kept plausible adds no accuracy over linear regression. The dashboard runs the ANN, the model this project set out to build.
* GDP per capita matters where the data is thin: for countries with fewer than 100 records it cut the ANN's average error from \$38,168 to \$35,850.

## Project structure

```
income-prediction-ann/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md                 sources, licences and checksums
│   ├── raw/                      Kaggle salaries (gzip) and the saved Wikipedia page
│   ├── scraped/                  GDP per capita by country, from src/scrape_gdp.py
│   └── processed/                cleaned records, created by src/prepare.py
├── src/
│   ├── scrape_gdp.py             web scraping
│   ├── prepare.py                cleaning and features
│   ├── train.py                  the five regression models, the ANN and the checks
│   ├── build_dashboard.py        the dashboard, designed in Python
│   └── dashboard_template.html
├── notebooks/
│   └── income-prediction.ipynb   the full analysis, run end to end
├── models/                       trained ANN, metrics and dashboard data (JSON)
├── docs/                         the dashboard, served by GitHub Pages
└── images/
```

## How to run

Python 3.9 or later.

```bash
pip install -r requirements.txt

python src/scrape_gdp.py            # fetch the live Wikipedia page (or add --html data/raw/wikipedia-gdp-nominal-per-capita-2026-12-05.html)
python src/prepare.py
python src/train.py                 # a few minutes
python src/build_dashboard.py       # writes docs/index.html
```

Or open `notebooks/income-prediction.ipynb` and run all cells, then run `python src/build_dashboard.py`.

## Limits

* 84% of the records are from the US, so estimates for other countries are less certain.
* Many salaries come from job ads that state a range, not from what people were paid.
* GDP per capita stands in for local pay levels; it is not a cost-of-living adjustment.
* Estimates describe typical pay in the data, not what any one employer will offer.

## Sources and licences

* Salary data: [Data Science, AI & ML Job Salaries in 2025](https://www.kaggle.com/datasets/adilshamim8/salaries-for-data-science-jobs) by Adil Shamim, under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/). This repository contains information from that dataset.
* GDP per capita: [Wikipedia](https://en.wikipedia.org/wiki/List_of_countries_by_GDP_(nominal)_per_capita) (CC BY-SA 4.0), which cites the IMF, the World Bank and the United Nations.
* Charts: [plotly.js](https://github.com/plotly/plotly.js) (MIT), included in `docs/assets/`.

## About

Part of my portfolio: [jossak309.github.io](https://jossak309.github.io/).
