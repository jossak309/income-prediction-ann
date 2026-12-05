"""Clean the Kaggle salary records and join the scraped GDP per capita.

Steps
1. Drop exact duplicate rows (52.5% of the file). Keeping them would put the
   same record in both the training and the test data and flatter the scores.
2. Keep full-time roles (99% of records).
3. Group 400+ job titles into 11 job families with keyword rules.
4. Join GDP per capita by the employee's country of residence.
5. Group countries with fewer than 100 records as "Other".
6. Code experience as a level from 0 (entry) to 3 (executive).
7. Scale log GDP per capita across the world's countries, each counted once.
   Scaling across salary rows would not work: 84% of rows are American, so
   every poorer country would become an extreme value (India: -9.8).

Usage
    python src/prepare.py
Output: data/processed/salaries-clean.csv
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kaggle-data-science-ai-ml-salaries-2025.csv.gz"  # gzip of the Kaggle file
GDP = ROOT / "data" / "scraped" / "gdp-per-capita-by-country.csv"
OUT = ROOT / "data" / "processed" / "salaries-clean.csv"
LOG = ROOT / "data" / "processed" / "cleaning-log.json"

MIN_COUNTRY_RECORDS = 100

EXPERIENCE = {"EN": "Entry", "MI": "Mid", "SE": "Senior", "EX": "Executive"}
EXPERIENCE_RANK = {"Entry": 0, "Mid": 1, "Senior": 2, "Executive": 3}
REMOTE = {0: "On-site", 50: "Hybrid", 100: "Remote"}
COMPANY_SIZE = {"S": "Small", "M": "Medium", "L": "Large"}

# Checked in order; the first rule that matches the job title wins.
FAMILY_RULES = [
    ("Director or head", r"\b(head of|director|vice president|vp|chief)\b|^executive$"),
    ("Product", r"\bproduct (manager|owner|lead|designer|specialist)\b"),
    ("Manager or lead", r"\b(manager|lead)\b"),
    ("ML and AI engineering", r"machine learning|\bml\b|mlops|\bai\b|artificial intelligence|deep learning"
                              r"|\bnlp\b|computer vision|prompt|robotics|algorithm"),
    ("Data science", r"data scien|decision scien|applied scien"),
    ("Data engineering", r"data engineer|analytics engineer|\betl\b|data architect|data model|data platform"
                         r"|data infrastructure|data integration|dataops|big data|database|data warehouse"
                         r"|data developer"),
    ("Data and BI analysis", r"(?<!quantitative )analyst|business intelligence|\bbi\b|power bi|tableau"
                             r"|analytics|insight|reporting|visuali[sz]ation|data analysis"),
    ("Research and quant", r"research|scientist|postdoc|statistic|economist|quantitative|actuar"
                           r"|bioinformatic|computational"),
    ("Data management", r"governance|data management|data quality|master data|data operations"
                        r"|data specialist|data steward|data strateg"),
    ("Software and IT engineering", r"engineer|developer|software|architect|devops|site reliability"
                                    r"|programmer|technical staff|administrator|cloud|full ?stack"
                                    r"|backend|front ?end|\bqa\b"),
]
OTHER_FAMILY = "Other roles"
FAMILIES = [name for name, _ in FAMILY_RULES] + [OTHER_FAMILY]


def job_family(title: str) -> str:
    """Map a job title to one of the 11 job families."""
    text = title.lower()
    for name, pattern in FAMILY_RULES:
        if re.search(pattern, text):
            return name
    return OTHER_FAMILY


def load_gdp(path: Path | None = None) -> pd.DataFrame:
    gdp = pd.read_csv(path or GDP, keep_default_na=False, na_values=[""])
    gdp = gdp.dropna(subset=["iso2", "gdp_per_capita_usd"])
    return gdp.drop_duplicates("iso2")[["iso2", "country", "gdp_per_capita_usd"]]


def gdp_scaling(gdp: pd.DataFrame) -> tuple[float, float]:
    """Mean and standard deviation of log GDP per capita across countries (each once)."""
    world = np.log(gdp["gdp_per_capita_usd"])
    return float(world.mean()), float(world.std())


def prepare(raw_path: Path | None = None, gdp_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned records and a log of how many rows each step kept."""
    raw = pd.read_csv(raw_path or RAW, keep_default_na=False)  # keep_default_na: 'NA' is Namibia
    log = {"raw_rows": len(raw)}

    data = raw.drop_duplicates().copy()
    log["after_dropping_duplicates"] = len(data)

    data = data[data["employment_type"] == "FT"].copy()
    log["full_time_rows"] = len(data)

    data["experience"] = data["experience_level"].map(EXPERIENCE)
    data["work_setting"] = data["remote_ratio"].map(REMOTE)
    data["company_size_label"] = data["company_size"].map(COMPANY_SIZE)
    data["job_family"] = data["job_title"].map(job_family)

    gdp = load_gdp(gdp_path)
    gdp_center, gdp_scale = gdp_scaling(gdp)
    log["gdp_countries"], log["gdp_center"], log["gdp_scale"] = len(gdp), gdp_center, gdp_scale
    gdp = gdp.rename(columns={"iso2": "employee_residence", "country": "residence_country"})
    data["experience_rank"] = data["experience"].map(EXPERIENCE_RANK)
    data = data.merge(gdp, on="employee_residence", how="left")
    missing = sorted(data.loc[data["gdp_per_capita_usd"].isna(), "employee_residence"].unique())
    log["rows_without_gdp"] = int(data["gdp_per_capita_usd"].isna().sum())
    log["countries_without_gdp"] = missing
    data = data.dropna(subset=["gdp_per_capita_usd"])

    counts = data["employee_residence"].value_counts()
    common = counts[counts >= MIN_COUNTRY_RECORDS].index
    data["country_group"] = np.where(data["employee_residence"].isin(common), data["employee_residence"], "Other")

    data["log_gdp_per_capita"] = np.log(data["gdp_per_capita_usd"])
    data["gdp_scaled"] = (data["log_gdp_per_capita"] - gdp_center) / gdp_scale
    data["log_salary"] = np.log(data["salary_in_usd"])
    log["final_rows"] = len(data)
    log["countries"] = int(data["employee_residence"].nunique())
    log["countries_grouped_as_other"] = int((counts < MIN_COUNTRY_RECORDS).sum())
    log["us_share"] = float((data["employee_residence"] == "US").mean())

    columns = ["work_year", "experience", "experience_rank", "job_title", "job_family", "work_setting",
               "company_size_label", "employee_residence", "residence_country", "country_group",
               "gdp_per_capita_usd", "log_gdp_per_capita", "gdp_scaled", "salary_in_usd", "log_salary"]
    return data[columns].reset_index(drop=True), log


def main() -> None:
    data, log = prepare()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT, index=False)
    LOG.write_text(json.dumps(log, indent=2))
    for key, value in log.items():
        print(f"{key:28s} {value}")
    print(f"-> {OUT.relative_to(ROOT)}, {LOG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
