"""Build the dashboard: one static web page, designed here in Python.

Every chart is a Plotly figure built below. Colours are written as roles
('@data', '@emph', ...) that the page fills in for the light or dark theme.
The trained ANN is embedded as JSON and runs in the visitor's browser, so the
page needs no server and can be hosted on GitHub Pages.

Usage
    python src/build_dashboard.py
Output: docs/index.html (with docs/assets/plotly-basic-4.1.1.min.js beside it)
"""
from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
OUT = ROOT / "docs" / "index.html"
PLOTLY_JS = ROOT / "docs" / "assets" / "plotly-basic-4.1.1.min.js"
REPO_URL = "https://github.com/jossak309/income-prediction-ann"
GDP_CSV = ROOT / "data" / "scraped" / "gdp-per-capita-by-country.csv"

EXPERIENCE = ["Entry", "Mid", "Senior", "Executive"]
WORK_SETTING = ["On-site", "Hybrid", "Remote"]
COMPANY_SIZE = ["Small", "Medium", "Large"]
DEFAULTS = {"job_family": "Data and BI analysis", "experience": "Mid", "country": "IN",
            "work_setting": "On-site", "company_size": "Medium"}
MIN_CELL = 20          # ladder: leave out levels with fewer records
MIN_COUNTRY = 10       # country chart: leave out countries with fewer records
HIGHLIGHT = ["IN", "US"]
FONT = "IBM Plex Sans, system-ui, -apple-system, Segoe UI, sans-serif"


# ---------- formatting ----------
def usd(v: float) -> str:
    return f"${v:,.0f}"


def usd_k(v: float) -> str:
    return f"${v / 1000:,.0f}k"


def pct(v: float) -> str:
    """Whole percent, or one decimal below 10%."""
    return f"{v * 100:.1f}%" if abs(v) < 0.1 else f"{v * 100:.0f}%"


def log_ticks(lo: float, hi: float, steps=(1, 2, 5)) -> dict:
    """Round tick values with $ labels for a log axis between lo and hi."""
    vals = [m * 10 ** e for e in range(2, 8) for m in steps if lo <= m * 10 ** e <= hi]
    return {"tickvals": vals, "ticktext": [("$" + f"{v / 1e6:g}M") if v >= 1e6 else ("$" + f"{v / 1e3:g}k") for v in vals]}


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def no_nan(value):
    """Plotly reads null as a gap; JSON has no NaN."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: no_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [no_nan(v) for v in value]
    if isinstance(value, np.generic):
        return no_nan(value.item())
    return value


def table(headers: list[str], rows: list[list], numeric: set[int]) -> str:
    head = "".join(f'<th{" class=num" if i in numeric else ""}>{esc(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td{" class=num" if i in numeric else ""}>{esc(c)}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# ---------- shared chart styling ----------
def base_layout(height: int, **extra) -> dict:
    axis = dict(gridcolor="@grid", linecolor="@axis", zeroline=False, tickfont=dict(color="@textMuted", size=14),
                title=dict(font=dict(color="@textMuted", size=14)), automargin=True, showline=True, ticks="")
    layout = dict(
        height=height, autosize=True, margin=dict(l=8, r=16, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=14, color="@textMuted"),
        hoverlabel=dict(bgcolor="@surface", bordercolor="@line", font=dict(family=FONT, size=15, color="@text")),
        showlegend=False, xaxis=dict(axis), yaxis=dict(axis), hovermode="closest",
    )
    for key, value in extra.items():
        if key in ("xaxis", "yaxis"):
            layout[key] = {**layout[key], **value}
        else:
            layout[key] = value
    return layout


# ---------- charts ----------
def chart_models(metrics: dict) -> tuple[dict, str]:
    rows = sorted(metrics["comparison"], key=lambda r: r["test"]["mae_usd"], reverse=True)
    names = [r["model"] for r in rows]
    mae = [r["test"]["mae_usd"] for r in rows]
    figure = {
        "data": [{
            "type": "bar", "orientation": "h", "x": mae, "y": names,
            "marker": {"color": ["@emph" if n.startswith("ANN") else "@muted" for n in names], "cornerradius": 4},
            "text": [usd(v) for v in mae], "textposition": "outside", "cliponaxis": False,
            "textfont": {"color": "@text", "size": 14},
            "hovertemplate": "%{y}<br>Average error %{text}<extra></extra>",
        }],
        "layout": base_layout(
            300, bargap=0.5,
            xaxis={"title": {"text": "Average error per prediction (US$)"}, "range": [0, max(mae) * 1.25],
                   "tickprefix": "$", "tickformat": "~s", "showline": False},
            yaxis={"showgrid": False},
        ),
    }
    steps = metrics["comparison"][0]["steps_checked"]
    cols = ["Model", "CV R² (log)", "Test R² (log)", "Test average error", "Test median error", "Within ±25%",
            f"Pay falls with experience (of {steps:,} checks)"]
    body = [[r["model"], f'{r["cv"]["r2_log"]:.3f}', f'{r["test"]["r2_log"]:.3f}', usd(r["test"]["mae_usd"]),
             usd(r["test"]["median_abs_error_usd"]), pct(r["test"]["within_25pct"]), f'{r["inversions"]:,}']
            for r in sorted(metrics["comparison"], key=lambda r: r["test"]["mae_usd"])]
    return figure, table(cols, body, {1, 2, 3, 4, 5, 6})


def chart_fit(dash: dict) -> tuple[dict, str]:
    actual = np.array(dash["test_sample"]["actual"])
    predicted = np.array(dash["test_sample"]["predicted"])
    lo, hi = 14_000, 820_000
    figure = {
        "data": [
            {"type": "scatter", "mode": "lines", "x": [lo, hi], "y": [lo, hi], "hoverinfo": "skip",
             "line": {"color": "@textMuted", "width": 1}},
            {"type": "scatter", "mode": "markers", "x": actual.tolist(), "y": predicted.tolist(),
             "customdata": dash["test_sample"]["family"],
             "marker": {"color": "@data", "size": 8, "opacity": 0.28, "line": {"width": 0}},
             "hovertemplate": "Actual %{x:$,.0f}<br>Predicted %{y:$,.0f}<br>%{customdata}<extra></extra>"},
        ],
        "layout": base_layout(
            340, hoverdistance=24,
            xaxis={"type": "log", "range": [np.log10(lo), np.log10(hi)], "title": {"text": "Actual salary"},
                   **log_ticks(lo, hi)},
            yaxis={"type": "log", "range": [np.log10(lo), np.log10(hi)], "title": {"text": "Predicted salary"},
                   **log_ticks(lo, hi)},
            annotations=[{"x": np.log10(520e3), "y": np.log10(560e3), "xref": "x", "yref": "y",
                          "text": "Predicted = actual", "showarrow": False, "xanchor": "right",
                          "font": {"color": "@textMuted", "size": 13}}],
        ),
    }
    bands = [(0, 60e3), (60e3, 100e3), (100e3, 150e3), (150e3, 200e3), (200e3, 300e3), (300e3, 1e9)]
    rows = []
    for a, b in bands:
        m = (actual >= a) & (actual < b)
        if m.sum() == 0:
            continue
        label = f"Under {usd_k(b)}" if a == 0 else (f"{usd_k(a)} and over" if b > 1e8 else f"{usd_k(a)} to {usd_k(b)}")
        rows.append([label, f"{m.sum():,}", usd(np.median(actual[m])), usd(np.median(predicted[m])),
                     usd(np.median(np.abs(predicted[m] - actual[m])))])
    cols = ["Actual salary", "Test salaries", "Median actual", "Median predicted", "Median error"]
    return figure, table(cols, rows, {1, 2, 3, 4})


def chart_drivers(metrics: dict) -> tuple[dict, str]:
    rows = sorted(metrics["importance"], key=lambda r: r["mean"])
    names = [r["feature"] for r in rows]
    values = [max(r["mean"], 0.0) for r in rows]
    figure = {
        "data": [{
            "type": "bar", "orientation": "h", "x": values, "y": names,
            "marker": {"color": ["@emph" if r["column"] == "gdp_scaled" else "@data" for r in rows],
                       "cornerradius": 4},
            "text": [f"{v:.3f}" for v in values], "textposition": "outside", "cliponaxis": False,
            "textfont": {"color": "@text", "size": 14},
            "hovertemplate": "%{y}<br>R² drop %{x:.3f}<extra></extra>",
        }],
        "layout": base_layout(
            330, bargap=0.42,
            xaxis={"title": {"text": "Drop in R² when the input is shuffled"}, "range": [0, max(values) * 1.22],
                   "showline": False},
            yaxis={"showgrid": False},
        ),
    }
    body = [[r["feature"], f'{r["mean"]:.4f}', f'{r["std"]:.4f}'] for r in sorted(rows, key=lambda r: -r["mean"])]
    return figure, table(["Input", "R² drop (mean of 5 shuffles)", "Spread (SD)"], body, {1, 2})


def chart_ladder(dash: dict) -> tuple[dict, str]:
    fe = pd.DataFrame(dash["family_experience"])
    fe = fe[fe["records"] >= MIN_CELL]
    pivot = fe.pivot(index="job_family", columns="experience", values="median_salary")
    counts = fe.pivot(index="job_family", columns="experience", values="records")
    order = pivot["Senior"].sort_values().index.tolist()  # bottom to top: highest-paid family on top
    tick = [f"<b>{f}</b>" if f == DEFAULTS["job_family"] else f for f in order]
    xs, ys = [], []
    for fam in order:
        vals = pivot.loc[fam].dropna()
        xs += [vals.min(), vals.max(), None]
        ys += [fam, fam, None]
    data = [{"type": "scatter", "mode": "lines", "x": xs, "y": ys, "hoverinfo": "skip",
             "line": {"color": "@grid", "width": 3}, "showlegend": False}]
    for i, level in enumerate(EXPERIENCE):
        if level not in pivot:
            continue
        col = pivot[level].reindex(order)
        n = counts[level].reindex(order)
        data.append({
            "type": "scatter", "mode": "markers", "name": level, "x": col.tolist(), "y": order,
            "customdata": [None if pd.isna(v) else int(v) for v in n.tolist()],
            "marker": {"color": f"@ord{i}", "size": 12, "line": {"color": "@surface", "width": 2}},
            "hovertemplate": "%{y}<br>" + level + ": median %{x:$,.0f}<br>%{customdata:,} records<extra></extra>",
        })
    layout = base_layout(
        560, showlegend=True,
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "font": {"color": "@text", "size": 14},
                "title": {"text": "Experience  ", "font": {"color": "@textMuted", "size": 14}}},
        xaxis={"title": {"text": "Median annual salary"}, "tickprefix": "$", "tickformat": "~s", "showline": False},
        yaxis={"categoryorder": "array", "categoryarray": order, "tickvals": order, "ticktext": tick,
               "showgrid": False, "tickfont": {"color": "@text", "size": 14}},
        margin={"l": 8, "r": 16, "t": 40, "b": 8},
    )
    rows = []
    for fam in reversed(order):
        rows.append([fam] + [("" if pd.isna(pivot.loc[fam].get(l, np.nan)) else
                              f'{usd(pivot.loc[fam][l])} ({int(counts.loc[fam][l]):,})') for l in EXPERIENCE])
    cols = ["Job family"] + [f"{l} (records)" for l in EXPERIENCE]
    return {"data": data, "layout": layout}, table(cols, rows, {1, 2, 3, 4})


def chart_countries(dash: dict) -> tuple[dict, str, dict]:
    bc = pd.DataFrame(dash["by_country"])
    bc = bc[bc["records"] >= MIN_COUNTRY].copy()
    slope, intercept = np.polyfit(np.log(bc["gdp_per_capita"]), np.log(bc["median_salary"]), 1)
    gx = np.geomspace(bc["gdp_per_capita"].min() * 0.9, bc["gdp_per_capita"].max() * 1.1, 40)
    size = (8 + 6 * np.log10(bc["records"])).round(1)
    is_hi = bc["employee_residence"].isin(HIGHLIGHT)
    hover = "%{customdata[0]}<br>Median %{y:$,.0f}<br>GDP per capita %{x:$,.0f}<br>%{customdata[1]:,} records<extra></extra>"

    def trace(mask, colour, labelled):
        part = bc[mask]
        t = {"type": "scatter", "mode": "markers+text" if labelled else "markers",
             "x": part["gdp_per_capita"].tolist(), "y": part["median_salary"].tolist(),
             "customdata": part[["residence_country", "records"]].values.tolist(),
             "marker": {"color": colour, "size": size[mask].tolist(), "opacity": 0.85 if not labelled else 1,
                        "line": {"color": "@surface", "width": 2}},
             "hovertemplate": hover}
        if labelled:
            t.update(text=part["residence_country"].tolist(), textposition="top center",
                     textfont={"color": "@text", "size": 14})
        return t

    figure = {
        "data": [
            {"type": "scatter", "mode": "lines", "x": gx.tolist(), "y": np.exp(intercept + slope * np.log(gx)).tolist(),
             "hoverinfo": "skip", "line": {"color": "@textMuted", "width": 1}},
            trace(~is_hi, "@data", False),
            trace(is_hi, "@emph", True),
        ],
        "layout": base_layout(
            440, hoverdistance=24,
            xaxis={"type": "log", "title": {"text": "GDP per capita (US$, scraped from Wikipedia)"},
                   "range": [np.log10(bc["gdp_per_capita"].min() * 0.75), np.log10(bc["gdp_per_capita"].max() * 1.3)],
                   **log_ticks(bc["gdp_per_capita"].min() * 0.8, bc["gdp_per_capita"].max() * 1.25)},
            yaxis={"type": "log", "title": {"text": "Median salary"},
                   "range": [np.log10(bc["median_salary"].min() * 0.8), np.log10(bc["median_salary"].max() * 1.3)],
                   **log_ticks(bc["median_salary"].min() * 0.8, bc["median_salary"].max() * 1.25, (1, 1.5, 2, 3, 5, 7))},
        ),
    }
    rows = [[r.residence_country, f"{r.records:,}", usd(r.median_salary), usd(r.gdp_per_capita)]
            for r in bc.sort_values("records", ascending=False).itertuples()]
    fit = {"slope": float(slope), "countries": int(len(bc)), "doubling_effect": float(2 ** slope - 1)}
    return figure, table(["Country", "Records", "Median salary", "GDP per capita"], rows, {1, 2, 3}), fit


def you_template() -> dict:
    return {
        "data": [{
            "type": "scatter", "mode": "markers", "x": [], "y": [],
            "marker": {"size": 13, "color": "@data", "line": {"color": "@surface", "width": 2}},
            "error_y": {"type": "data", "symmetric": False, "array": [], "arrayminus": [],
                        "color": "@textMuted", "thickness": 1.5, "width": 0},
            "hovertemplate": "%{x}: %{y:$,.0f}<br>Likely range %{customdata[0]} to %{customdata[1]}<extra></extra>",
        }],
        "layout": base_layout(
            250, margin={"l": 8, "r": 16, "t": 8, "b": 8},
            xaxis={"showgrid": False, "tickfont": {"color": "@text", "size": 14}},
            yaxis={"rangemode": "tozero", "tickprefix": "$", "tickformat": "~s", "nticks": 5, "title": {"text": ""}},
        ),
    }


# ---------- words that depend on the results ----------
def texts(metrics: dict, fit: dict, log: dict) -> dict:
    comp = {r["model"]: r for r in metrics["comparison"]}
    ann = comp["ANN (neural network)"]["test"]
    best = min(metrics["comparison"], key=lambda r: r["test"]["mae_usd"])
    linear = comp["Linear regression"]["test"]
    maes = [r["test"]["mae_usd"] for r in metrics["comparison"]]
    spread = (max(maes) - min(maes)) / min(maes)
    steps = comp["ANN (neural network)"]["steps_checked"]
    ann_inv = comp["ANN (neural network)"]["inversions"]
    implausible = sorted((r for r in metrics["comparison"] if r["inversions"] > 0), key=lambda r: r["test"]["mae_usd"])
    accuracy = (
        f"On salaries it never saw, the ANN's typical (median) error is {usd(ann['median_abs_error_usd'])}, and "
        f"{pct(ann['within_25pct'])} of its predictions land within 25% of the actual salary. All five models finish "
        f"within {pct(spread)} of each other on average error, because the same job often appears at both ends of an "
        f"advertised pay range. "
    )
    if implausible and ann_inv == 0:
        names = " and ".join(r["model"].lower() for r in implausible)
        names = names[0].upper() + names[1:]
        gain = (ann["mae_usd"] - implausible[0]["test"]["mae_usd"]) / ann["mae_usd"]
        counts = " and ".join(f"{r['inversions']:,}" for r in implausible)
        accuracy += (f"{names} are up to {pct(gain)} more accurate, but they predict lower pay for more experience in "
                     f"{counts} of {steps:,} checks across every country, job family, work setting and company size; "
                     f"the ANN never does. ")
    lin = linear["mae_usd"]
    if comp["Linear regression"]["inversions"] == 0 and lin < ann["mae_usd"] * 0.9995:
        accuracy += (f"Linear regression passes that check too and is {pct((ann['mae_usd'] - lin) / ann['mae_usd'])} "
                     f"more accurate: on this data, a neural network kept plausible adds no accuracy over linear "
                     f"regression. The estimate above runs the ANN, the model this project set out to build.")
    elif comp["Linear regression"]["inversions"] == 0 and lin > ann["mae_usd"] * 1.0005:
        accuracy += (f"Linear regression passes that check too, with an average error "
                     f"{pct((lin - ann['mae_usd']) / ann['mae_usd'])} higher than the ANN's.")
    else:
        accuracy += "Linear regression passes that check too, with practically the same average error."
    fit_sub = ("A sample of 2,500 test salaries. Many jobs appear twice, once at the bottom and once at the top of "
               "an advertised pay range, so no model can predict both.")
    imp = sorted(metrics["importance"], key=lambda r: -r["mean"])
    names = [r["feature"].replace(" (scraped)", "").replace(" (one-hot)", "") for r in imp]
    lower = [n[0].lower() + n[1:] if not n.startswith("GDP") else n for n in names]
    drivers = (f"The ANN leans most on {lower[0]}, then {lower[1]} and {lower[2]}. "
               f"Below, the ladder shows how pay climbs with experience in each job family.")
    countries_lede = (
        f"The salary records are {pct(log['us_share'])} American, so most countries have only a few. GDP per capita, scraped from "
        "Wikipedia with Python, tells the model how pay levels differ between countries it has barely seen."
    )
    countries_sub = (f"{fit['countries']} countries with at least {MIN_COUNTRY} records. Bubble size grows with the "
                     f"number of records. The line, fitted across countries, rises by about "
                     f"{pct(fit['doubling_effect'])} in median pay for each doubling of GDP per capita.")
    ab = {a["subset"]: a for a in metrics["ablation"]}
    out = ab["Outside the US and Canada"]
    other = ab["Countries grouped as Other"]

    def rel(a):
        return (a["without_gdp"]["mae_usd"] - a["with_gdp"]["mae_usd"]) / a["without_gdp"]["mae_usd"]

    def change(a):
        before, after = a["without_gdp"]["mae_usd"], a["with_gdp"]["mae_usd"]
        if rel(a) >= 0.01:
            return f"cut the average error from {usd(before)} to {usd(after)}, {pct(rel(a))} lower"
        if rel(a) <= -0.01:
            return f"raised the average error from {usd(before)} to {usd(after)}"
        return f"barely changed the average error ({usd(before)} without it, {usd(after)} with it)"

    uc = ab["US and Canada"]
    if abs(rel(uc)) < 0.01 and abs(rel(out)) < 0.01:
        first = (f"On American and Canadian jobs ({uc['rows']:,} test salaries) and on the {out['rows']:,} from other "
                 f"countries, it barely changed the average error ({usd(uc['without_gdp']['mae_usd'])} without it and "
                 f"{usd(uc['with_gdp']['mae_usd'])} with it, and {usd(out['without_gdp']['mae_usd'])} and "
                 f"{usd(out['with_gdp']['mae_usd'])}).")
    else:
        first = (f"On American and Canadian jobs ({uc['rows']:,} test salaries), the scraped figure {change(uc)}. "
                 f"Outside the US and Canada ({out['rows']:,}), it {change(out)}.")
    callout = (
        f"<p><strong>What the scraping added.</strong> The same ANN was trained again without the GDP figure and "
        f"tested on the same salaries. {first} Where the model knows least, the {other['rows']:,} test salaries from "
        f"countries with fewer than 100 records, it {change(other)}.</p>"
    )
    return {"ACCURACY_LEDE": accuracy, "FIT_SUB": fit_sub, "DRIVERS_LEDE": drivers,
            "COUNTRIES_LEDE": countries_lede, "COUNTRIES_SUB": countries_sub, "SCRAPE_CALLOUT": callout}


def method_html(metrics: dict, log: dict, gdp_info: dict) -> str:
    best = metrics["best_ann"]
    layers = " and ".join(str(n) for n in best["hidden_layer_sizes"])
    alpha = best["alpha"]
    steps = metrics["comparison"][0]["steps_checked"]
    interval = metrics["interval"]
    return f"""
<div>
  <h3>Data</h3>
  <p>{log['raw_rows']:,} salary records for data, AI and ML jobs, 2020 to 2025, from the Kaggle dataset
  <a href="https://www.kaggle.com/datasets/adilshamim8/salaries-for-data-science-jobs">Data Science, AI &amp; ML Job Salaries in 2025</a>
  by Adil Shamim, released under the Open Database License. Dropping exact duplicate rows left {log['after_dropping_duplicates']:,};
  keeping full-time jobs left {log['final_rows']:,} from {log['countries']} countries. Over 400 job titles were grouped into 11 job families.</p>
</div>
<div>
  <h3>Web scraping</h3>
  <p>A Python scraper (requests and BeautifulSoup) reads the table on Wikipedia's
  <a href="https://en.wikipedia.org/wiki/List_of_countries_by_GDP_(nominal)_per_capita">List of countries by GDP (nominal) per capita</a>,
  matches {gdp_info['matched']} countries and territories to ISO codes and keeps the IMF figure, or the World Bank or UN figure where the IMF has none.
  The page was saved on {gdp_info['date']}. Each salary record gets the GDP per capita of the employee's country.</p>
</div>
<div>
  <h3>Models</h3>
  <p>Five regression techniques predict the log of salary from the same inputs: job family, experience level (0 to 3),
  work setting, company size, country (one-hot, with countries under 100 records grouped as Other), year, and the scraped
  GDP per capita. GDP is scaled across the world's countries, each counted once, because {pct(log['us_share'])} of the records share
  the United States' figure. The models are linear regression, ridge regression, random forest, gradient boosting and an
  artificial neural network (scikit-learn's multi-layer perceptron, ReLU, early stopping). Each ANN setting was scored with
  3-fold cross-validation and checked across {steps:,} combinations of country, job family, work setting, company size and
  experience step; the one used, with two hidden layers of {layers} neurons and L2 penalty {alpha:g}, is the most accurate
  setting that never predicts lower pay for more experience. All five were then compared with 5-fold cross-validation on
  {metrics['rows']['train']:,} training salaries and scored once on {metrics['rows']['test']:,} held-out test salaries.
  The likely range is the middle 80% of the ANN's cross-validated errors; it contains
  {interval['test_coverage'] * 100:.1f}% of the test salaries.</p>
</div>
<div>
  <h3>Limits</h3>
  <ul>
    <li>{pct(log['us_share'])} of the records are from the US, so estimates for other countries are less certain.</li>
    <li>Many records come from job ads that state a pay range, so the same job appears at both ends of the range.</li>
    <li>GDP per capita stands in for local pay levels; it is not a cost-of-living adjustment.</li>
    <li>Estimates describe typical pay in the data, not what any one employer will offer.</li>
  </ul>
</div>
<div>
  <h3>Licences</h3>
  <p>Contains information from the Kaggle dataset above, made available under the
  <a href="https://opendatacommons.org/licenses/odbl/1-0/">Open Database License</a>. GDP figures from Wikipedia
  (CC BY-SA), which cites the IMF, the World Bank and the United Nations. Charts drawn with Plotly (MIT).</p>
</div>"""


def main() -> None:
    model = json.loads((MODELS / "ann-salary-model.json").read_text())
    metrics = json.loads((MODELS / "metrics.json").read_text())
    dash = json.loads((MODELS / "dashboard-data.json").read_text())
    log = metrics["cleaning"]
    gdp = pd.read_csv(GDP_CSV, keep_default_na=False, na_values=[""])
    saved = dt.date.fromisoformat(gdp["scraped_on"].iloc[0])
    gdp_info = {"matched": int(gdp["iso2"].notna().sum()), "date": f"{saved.day} {saved:%B %Y}"}  # %-d fails on Windows
    if not PLOTLY_JS.exists():
        raise SystemExit(f"Missing {PLOTLY_JS.relative_to(ROOT)}: copy plotly.js-basic-dist-min 4.1.1 there.")

    fig_models, tab_models = chart_models(metrics)
    fig_fit, tab_fit = chart_fit(dash)
    fig_drivers, tab_drivers = chart_drivers(metrics)
    fig_ladder, tab_ladder = chart_ladder(dash)
    fig_countries, tab_countries, fit = chart_countries(dash)

    counts = {c["employee_residence"]: c for c in dash["by_country"]}
    countries = sorted(
        ({"code": code, "name": c["residence_country"], "records": int(c["records"]), "gdp": float(c["gdp_per_capita"])}
         for code, c in counts.items()),
        key=lambda c: c["name"],
    )
    families = sorted(dash["family_counts"].keys())
    lo, hi = metrics["interval"]["low_factor"], metrics["interval"]["high_factor"]
    predictor = {
        "families": families, "countries": countries, "experience": EXPERIENCE,
        "work_setting": WORK_SETTING, "company_size": COMPANY_SIZE, "defaults": DEFAULTS,
        "common_countries": dash["common_countries"],
        "range_note": f"About 8 in 10 similar salaries in the test data fell inside a range this wide.",
    }
    payload = {
        "model": model, "predictor": predictor, "you_template": you_template(),
        "charts": {"chart-models": fig_models, "chart-fit": fig_fit, "chart-drivers": fig_drivers,
                   "chart-ladder": fig_ladder, "chart-countries": fig_countries},
    }
    data_json = json.dumps(no_nan(payload), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")

    ann = next(r for r in metrics["comparison"] if r["model"].startswith("ANN"))["test"]
    fills = {
        "RECORDS": f"{metrics['rows']['total']:,}",
        "COUNTRIES": f"{log['countries']}",
        "MEDIAN_ERROR": usd(ann["median_abs_error_usd"]),
        "TEST_ROWS": f"{metrics['rows']['test']:,}",
        "PREDICT_YEAR": str(model["predict_year"]),
        "MIN_CELL": str(MIN_CELL),
        "REPO_URL": REPO_URL,
        "BUILD_YEAR": str(dt.date.today().year),
        "TABLE_MODELS": tab_models, "TABLE_FIT": tab_fit, "TABLE_DRIVERS": tab_drivers,
        "TABLE_LADDER": tab_ladder, "TABLE_COUNTRIES": tab_countries,
        "METHOD_HTML": method_html(metrics, log, gdp_info),
        **texts(metrics, fit, log),
        "DATA_JSON": data_json,
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    for key, value in fills.items():
        page = page.replace("{{" + key + "}}", value)
    leftover = [part.split("}}")[0] for part in page.split("{{")[1:]]
    if leftover:
        raise SystemExit(f"Unfilled placeholders: {leftover}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    shown = OUT.relative_to(ROOT) if OUT.is_relative_to(ROOT) else OUT
    print(f"Wrote {shown} ({OUT.stat().st_size / 1024:,.0f} KB); "
          f"likely range x{lo:.2f} to x{hi:.2f}; GDP doubling effect {pct(fit['doubling_effect'])}")


if __name__ == "__main__":
    main()
