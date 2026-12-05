"""Compare regression models and an artificial neural network for annual salary.

Target: log of the salary in US dollars. Salaries are skewed, and a log target
lets every model treat a 10% gap the same way at $40k and at $400k.
Predictions are turned back into dollars for reporting.

Steps
1. Split the cleaned records 80/20 into training and test data.
2. Tune the ANN (a multi-layer perceptron). Each setting is scored with 3-fold
   cross-validation and checked for plausibility: across every country, job
   family, work setting and company size, does predicted pay ever fall when
   experience rises? The ANN used is the most accurate setting with no such case.
3. Score five models with 5-fold cross-validation, then once on the test data,
   and run the same plausibility check on each.
4. Measure what the scraped GDP feature adds by training the ANN without it.
5. Rank what drives the ANN's predictions (permutation importance).
6. Export the ANN and everything the dashboard needs.

Usage
    python src/train.py
Outputs: models/ann-salary-model.json, models/metrics.json, models/dashboard-data.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "salaries-clean.csv"
CLEANING_LOG = ROOT / "data" / "processed" / "cleaning-log.json"
MODELS = ROOT / "models"

SEED = 42
PREDICT_YEAR = 2025
EXPERIENCE_LEVELS = ["Entry", "Mid", "Senior", "Executive"]  # experience_rank 0 to 3
CATEGORICAL = ["job_family", "work_setting", "company_size_label", "country_group"]
SCALED = ["work_year", "experience_rank"]  # standardised inside the pipeline
GDP = "gdp_scaled"                          # already scaled across countries in prepare.py
FEATURES = CATEGORICAL + SCALED + [GDP]
TARGET = "log_salary"
FEATURE_LABELS = {
    "experience_rank": "Experience level",
    "job_family": "Job family",
    "work_setting": "On-site, hybrid or remote",
    "company_size_label": "Company size",
    "country_group": "Country (one-hot)",
    "work_year": "Year",
    GDP: "GDP per capita (scraped)",
}
ANN_GRID = [
    {"hidden_layer_sizes": hidden, "alpha": alpha}
    for hidden in [(64, 32), (128, 64)]
    for alpha in [1.0, 2.0, 3.0]
]


def load(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or CLEAN, keep_default_na=False, na_values=[""])


def preprocessor(with_gdp: bool = True) -> ColumnTransformer:
    parts = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), SCALED),
    ]
    if with_gdp:
        parts.append(("gdp", "passthrough", [GDP]))
    return ColumnTransformer(parts)


def ann(hidden_layer_sizes=(64, 32), alpha=1.0) -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        alpha=alpha,
        learning_rate_init=1e-3,
        batch_size=256,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=SEED,
    )


def candidate_models(best_ann: dict) -> dict[str, object]:
    return {
        "Linear regression": LinearRegression(),
        "Ridge regression": RidgeCV(alphas=np.logspace(-3, 3, 13)),
        "Random forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=SEED
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, early_stopping=True, random_state=SEED
        ),
        "ANN (neural network)": ann(**best_ann),
    }


def pipeline(model, with_gdp: bool = True) -> Pipeline:
    return Pipeline([("prep", preprocessor(with_gdp)), ("model", model)])


def scores(y_log: np.ndarray, pred_log: np.ndarray) -> dict[str, float]:
    """Scores on the log scale and in dollars."""
    actual, predicted = np.exp(y_log), np.exp(pred_log)
    ratio = predicted / actual
    return {
        "r2_log": float(r2_score(y_log, pred_log)),
        "r2_usd": float(r2_score(actual, predicted)),
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "median_abs_error_usd": float(median_absolute_error(actual, predicted)),
        "within_25pct": float(np.mean((ratio >= 0.75) & (ratio <= 1.25))),
    }


def experience_grid(data: pd.DataFrame) -> pd.DataFrame:
    """Every country x job family x work setting x company size, at each experience level."""
    countries = data[["employee_residence", "country_group", GDP]].drop_duplicates("employee_residence")
    rows = [
        {"employee_residence": c.employee_residence, "country_group": c.country_group, GDP: getattr(c, GDP),
         "job_family": family, "work_setting": setting, "company_size_label": size,
         "work_year": PREDICT_YEAR, "experience_rank": rank}
        for c in countries.itertuples()
        for family in sorted(data["job_family"].unique())
        for setting in sorted(data["work_setting"].unique())
        for size in sorted(data["company_size_label"].unique())
        for rank in range(len(EXPERIENCE_LEVELS))
    ]
    return pd.DataFrame(rows)


def inversions(fitted: Pipeline, grid: pd.DataFrame) -> int:
    """Number of steps (entry to mid, mid to senior, senior to executive) where predicted pay falls."""
    pred = fitted.predict(grid[FEATURES]).reshape(-1, len(EXPERIENCE_LEVELS))
    return int((np.diff(pred, axis=1) < 0).sum())


def tune_ann(X: pd.DataFrame, y: pd.Series, grid: pd.DataFrame) -> tuple[dict, list[dict]]:
    folds = KFold(n_splits=3, shuffle=True, random_state=SEED)
    steps = len(grid) // len(EXPERIENCE_LEVELS) * (len(EXPERIENCE_LEVELS) - 1)
    results = []
    for params in ANN_GRID:
        start = time.time()
        pred = cross_val_predict(pipeline(ann(**params)), X, y, cv=folds)
        inv = inversions(pipeline(ann(**params)).fit(X, y), grid)
        results.append({"hidden_layer_sizes": list(params["hidden_layer_sizes"]), "alpha": params["alpha"],
                        "cv_r2_log": float(r2_score(y, pred)), "inversions": inv, "steps_checked": steps,
                        "seconds": round(time.time() - start, 1)})
        r = results[-1]
        print(f"  ANN {params} -> CV R² (log) {r['cv_r2_log']:.4f}, pay falls with experience in "
              f"{inv:,} of {steps:,} steps ({r['seconds']}s)")
    plausible = [r for r in results if r["inversions"] == 0]
    pool = plausible or sorted(results, key=lambda r: r["inversions"])[:1]
    best = max(pool, key=lambda r: r["cv_r2_log"])
    return {"hidden_layer_sizes": tuple(best["hidden_layer_sizes"]), "alpha": best["alpha"]}, results


def export_ann(fitted: Pipeline, path: Path, interval: dict, train_rows: int, cleaning: dict) -> dict:
    """Write everything a browser needs to run the trained ANN."""
    prep, model = fitted.named_steps["prep"], fitted.named_steps["model"]
    encoder = prep.named_transformers_["cat"]
    scaler = prep.named_transformers_["num"]
    numeric = [{"name": name, "center": float(m), "scale": float(s)}
               for name, m, s in zip(SCALED, scaler.mean_, scaler.scale_)]
    # gdp_scaled = (log GDP per capita - center) / scale, with the cross-country statistics from prepare.py
    numeric.append({"name": "log_gdp_per_capita", "center": cleaning["gdp_center"], "scale": cleaning["gdp_scale"]})
    payload = {
        "description": "Trained MLPRegressor (scikit-learn) predicting log(annual salary in USD).",
        "categorical_order": CATEGORICAL,
        "categorical": {name: [str(c) for c in cats] for name, cats in zip(CATEGORICAL, encoder.categories_)},
        "numeric": numeric,
        "experience_levels": EXPERIENCE_LEVELS,
        "activation": model.activation,
        "weights": [w.round(7).tolist() for w in model.coefs_],
        "biases": [b.round(7).tolist() for b in model.intercepts_],
        "interval_log": interval,
        "training_rows": train_rows,
        "predict_year": PREDICT_YEAR,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return payload


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    data = load()
    cleaning = json.loads(CLEANING_LOG.read_text())
    train, test = train_test_split(data, test_size=0.2, random_state=SEED)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    grid = experience_grid(data)
    steps = len(grid) // len(EXPERIENCE_LEVELS) * (len(EXPERIENCE_LEVELS) - 1)
    print(f"{len(train):,} training rows, {len(test):,} test rows; "
          f"plausibility check covers {len(grid) // len(EXPERIENCE_LEVELS):,} job-country combinations")

    print("Tuning the ANN (3-fold CV, then the plausibility check):")
    best_ann, ann_grid = tune_ann(X_train, y_train, grid)
    print("Chosen ANN (most accurate with no fall in pay as experience rises):", best_ann)

    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    comparison, fitted, oof = [], {}, {}
    for name, model in candidate_models(best_ann).items():
        start = time.time()
        pipe = pipeline(model)
        oof[name] = cross_val_predict(pipe, X_train, y_train, cv=folds)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        row = {"model": name, "cv": scores(y_train.values, oof[name]),
               "test": scores(y_test.values, pipe.predict(X_test)),
               "inversions": inversions(pipe, grid), "steps_checked": steps,
               "seconds": round(time.time() - start, 1)}
        comparison.append(row)
        print(f"  {name:22s} CV R² {row['cv']['r2_log']:.4f} | test R² {row['test']['r2_log']:.4f} "
              f"| test MAE ${row['test']['mae_usd']:,.0f} | pay falls with experience in {row['inversions']:,} "
              f"steps ({row['seconds']}s)")

    ann_name = "ANN (neural network)"
    final = fitted[ann_name]
    test_pred = final.predict(X_test)

    # Likely range: the 10th to 90th percentile of the ANN's out-of-fold errors.
    residuals = y_train.values - oof[ann_name]
    interval = {"low": float(np.quantile(residuals, 0.10)), "high": float(np.quantile(residuals, 0.90))}
    test_resid = y_test.values - test_pred
    coverage = float(np.mean((test_resid >= interval["low"]) & (test_resid <= interval["high"])))
    print(f"80% range: x{np.exp(interval['low']):.2f} to x{np.exp(interval['high']):.2f}; "
          f"covers {coverage:.1%} of test salaries")

    # What does the scraped GDP feature add? Same ANN, trained without it.
    print("ANN without the scraped GDP feature:")
    no_gdp = pipeline(ann(**best_ann), with_gdp=False).fit(X_train.drop(columns=GDP), y_train)
    no_gdp_pred = no_gdp.predict(X_test.drop(columns=GDP))
    subsets = {
        "All test rows": np.ones(len(test), bool),
        "US and Canada": test["employee_residence"].isin(["US", "CA"]).values,
        "Outside the US and Canada": ~test["employee_residence"].isin(["US", "CA"]).values,
        "Countries grouped as Other": (test["country_group"] == "Other").values,
    }
    ablation = []
    for label, mask in subsets.items():
        ablation.append({
            "subset": label, "rows": int(mask.sum()),
            "with_gdp": scores(y_test.values[mask], test_pred[mask]),
            "without_gdp": scores(y_test.values[mask], no_gdp_pred[mask]),
        })
        a = ablation[-1]
        print(f"  {label:28s} n={a['rows']:5d}  MAE ${a['without_gdp']['mae_usd']:,.0f} -> "
              f"${a['with_gdp']['mae_usd']:,.0f}  R² {a['without_gdp']['r2_log']:.3f} -> {a['with_gdp']['r2_log']:.3f}")

    print("Permutation importance (test data):")
    perm = permutation_importance(final, X_test, y_test, n_repeats=5, random_state=SEED, scoring="r2", n_jobs=1)
    importance = sorted(
        ({"feature": FEATURE_LABELS[f], "column": f, "mean": float(m), "std": float(s)}
         for f, m, s in zip(FEATURES, perm.importances_mean, perm.importances_std)),
        key=lambda r: r["mean"], reverse=True,
    )
    for r in importance:
        print(f"  {r['feature']:28s} {r['mean']:.4f} ± {r['std']:.4f}")

    export_ann(final, MODELS / "ann-salary-model.json", interval, len(train), cleaning)

    metrics = {
        "cleaning": cleaning,
        "rows": {"train": len(train), "test": len(test), "total": len(data)},
        "best_ann": {"hidden_layer_sizes": list(best_ann["hidden_layer_sizes"]), "alpha": best_ann["alpha"],
                     "epochs": int(final.named_steps["model"].n_iter_)},
        "ann_grid": ann_grid,
        "comparison": comparison,
        "ablation": ablation,
        "importance": importance,
        "interval": {**interval, "low_factor": float(np.exp(interval["low"])),
                     "high_factor": float(np.exp(interval["high"])), "test_coverage": coverage},
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Data for the dashboard's charts.
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(test), size=min(2500, len(test)), replace=False)
    by_country = (data.groupby(["employee_residence", "residence_country"])
                  .agg(records=("salary_in_usd", "size"), median_salary=("salary_in_usd", "median"),
                       gdp_per_capita=("gdp_per_capita_usd", "first"))
                  .reset_index().sort_values("records", ascending=False))
    family_experience = (data.groupby(["job_family", "experience"])
                         .agg(records=("salary_in_usd", "size"), median_salary=("salary_in_usd", "median"))
                         .reset_index())
    dashboard = {
        "test_sample": {"actual": np.exp(y_test.values[sample]).round(0).tolist(),
                        "predicted": np.exp(test_pred[sample]).round(0).tolist(),
                        "family": test["job_family"].values[sample].tolist()},
        "by_country": by_country.to_dict(orient="records"),
        "family_experience": family_experience.to_dict(orient="records"),
        "family_counts": data["job_family"].value_counts().to_dict(),
        "common_countries": sorted(c for c in data["country_group"].unique() if c != "Other"),
        "training_counts_by_country": train["employee_residence"].value_counts().to_dict(),
        "years": sorted(int(y) for y in data["work_year"].unique()),
    }
    (MODELS / "dashboard-data.json").write_text(json.dumps(dashboard, separators=(",", ":")))
    print("Saved models/ann-salary-model.json, models/metrics.json, models/dashboard-data.json")


if __name__ == "__main__":
    main()
