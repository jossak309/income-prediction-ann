"""Scrape GDP per capita (nominal, US dollars) for every country from Wikipedia.

The salary data is 84% American, so most countries have only a handful of
records. National income per person tells the model how pay levels differ
between countries it has barely seen, which is why it is scraped here and
joined to every salary record by country.

Usage
    python src/scrape_gdp.py                 # fetch the live page and parse it
    python src/scrape_gdp.py --html FILE     # parse a saved copy of the page

Output: data/scraped/gdp-per-capita-by-country.csv
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import pandas as pd
import pycountry
import requests
from bs4 import BeautifulSoup

URL = "https://en.wikipedia.org/wiki/List_of_countries_by_GDP_(nominal)_per_capita"
# Wikimedia asks automated clients to identify themselves with a contact.
HEADERS = {"User-Agent": "income-prediction-ann/1.0 (portfolio project; https://github.com/jossak309)"}

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "scraped" / "gdp-per-capita-by-country.csv"

# Wikipedia names that pycountry cannot match on its own.
NAME_TO_ISO2 = {
    "Kosovo": "XK",  # user-assigned code, the one the salary data uses
    "Russia": "RU",
    "Turkey": "TR",
    "Ivory Coast": "CI",
    "DR Congo": "CD",
    "Congo": "CG",
    "Republic of the Congo": "CG",
    "Democratic Republic of the Congo": "CD",
    "Cape Verde": "CV",
    "East Timor": "TL",
    "Micronesia": "FM",
    "Federated States of Micronesia": "FM",
    "Laos": "LA",
    "Palestine": "PS",
    "South Korea": "KR",
    "North Korea": "KP",
    "Taiwan": "TW",
    "Vietnam": "VN",
    "Iran": "IR",
    "Syria": "SY",
    "Bolivia": "BO",
    "Venezuela": "VE",
    "Tanzania": "TZ",
    "Moldova": "MD",
    "Brunei": "BN",
    "The Bahamas": "BS",
    "Bahamas": "BS",
    "The Gambia": "GM",
    "Gambia": "GM",
    "Sint Maarten": "SX",
    "Curaçao": "CW",
    "São Tomé and Príncipe": "ST",
    "Eswatini": "SZ",
    "Czech Republic": "CZ",
    "United States": "US",
    "United Kingdom": "GB",
    "Hong Kong": "HK",
    "Macau": "MO",
    "Netherlands": "NL",
    "Saint Kitts and Nevis": "KN",
    "Saint Lucia": "LC",
    "Saint Vincent and the Grenadines": "VC",
    "British Virgin Islands": "VG",
    "U.S. Virgin Islands": "VI",
    "United States Virgin Islands": "VI",
}

# Rows on the page that are not countries or territories.
NOT_COUNTRIES = {"World", "European Union", "Euro area", "Zanzibar"}


def fetch_html(url: str = URL, timeout: int = 30) -> str:
    """Download the page as HTML text."""
    response = requests.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.text


def _cell_text(cell) -> str:
    """Visible text of a table cell, without footnote markers or inline CSS."""
    for tag in cell.find_all(["style", "sup"]):
        tag.decompose()
    return re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()


def _parse_value(text: str) -> tuple[float | None, int | None]:
    """'288,002 (2024)' -> (288002.0, 2024); '— N/a' -> (None, None)."""
    match = re.search(r"(\d[\d,]*(?:\.\d+)?)", text)
    if not match or "—" in text[: match.start() + 1]:
        return None, None
    value = float(match.group(1).replace(",", ""))
    year = re.search(r"\((\d{4})\)", text)
    return value, int(year.group(1)) if year else None


def _header_year(text: str) -> str:
    """'IMF(2026)[b][5]' -> '2026'; 'United Nations(2023–24)[7]' -> '2023–24'."""
    match = re.search(r"\(([\d–-]+)\)", text)
    return match.group(1) if match else ""


def parse_table(html: str) -> pd.DataFrame:
    """Turn the page's country table into one row per country."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="wikitable")
    if table is None:
        raise ValueError("No table with class 'wikitable' found on the page.")

    header = [_cell_text(th) for th in table.find("tr").find_all("th")]
    if len(header) != 4 or not header[0].startswith("Country"):
        raise ValueError(f"Unexpected table header: {header}")
    years = {"imf": _header_year(header[1]), "world_bank": _header_year(header[2]), "un": _header_year(header[3])}

    records = []
    for row in table.find_all("tr"):
        cells = row.find_all("td")
        if len(cells) != 4:  # header, spacer and notes rows
            continue
        country = _cell_text(cells[0])
        record = {"country": country}
        for key, cell in zip(("imf", "world_bank", "un"), cells[1:]):
            value, year = _parse_value(_cell_text(cell))
            record[key] = value
            record[f"{key}_year"] = year or years[key]
        records.append(record)

    frame = pd.DataFrame(records)
    if len(frame) < 150:
        raise ValueError(f"Only {len(frame)} rows parsed; the page layout may have changed.")
    return frame


def to_iso2(name: str) -> str | None:
    """Country name -> ISO 3166-1 alpha-2 code, or None if it is not a country."""
    clean = re.sub(r"\s*\(.*?\)\s*", " ", name).strip()  # 'Georgia (country)' -> 'Georgia'
    if clean in NOT_COUNTRIES:
        return None
    if clean in NAME_TO_ISO2:
        return NAME_TO_ISO2[clean]
    try:
        return pycountry.countries.lookup(clean).alpha_2
    except LookupError:
        try:
            return pycountry.countries.search_fuzzy(clean)[0].alpha_2
        except LookupError:
            return None


def build_table(html: str, scraped_on: str) -> pd.DataFrame:
    """Parse the page, add ISO codes and pick one figure per country."""
    frame = parse_table(html)
    frame["iso2"] = frame["country"].map(to_iso2)

    # IMF first; World Bank, then UN where the IMF has no figure.
    frame["gdp_per_capita_usd"] = frame["imf"].fillna(frame["world_bank"]).fillna(frame["un"])
    frame["figure_from"] = (
        frame["imf"].notna().map({True: "IMF", False: None})
        .fillna(frame["world_bank"].notna().map({True: "World Bank", False: None}))
        .fillna(frame["un"].notna().map({True: "United Nations", False: None}))
    )
    frame["figure_year"] = [
        row.imf_year if row.figure_from == "IMF"
        else row.world_bank_year if row.figure_from == "World Bank"
        else row.un_year if row.figure_from == "United Nations"
        else None
        for row in frame.itertuples()
    ]
    frame["source_url"] = URL
    frame["scraped_on"] = scraped_on
    columns = ["country", "iso2", "gdp_per_capita_usd", "figure_from", "figure_year",
               "imf", "world_bank", "un", "source_url", "scraped_on"]
    return frame[columns]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", type=Path, help="parse a saved copy of the page instead of fetching it")
    parser.add_argument("--scraped-on", help="date the page was saved (YYYY-MM-DD); defaults to today")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    html = args.html.read_text(encoding="utf-8") if args.html else fetch_html()
    scraped_on = args.scraped_on or dt.date.today().isoformat()
    table = build_table(html, scraped_on)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    matched = table["iso2"].notna().sum()
    print(f"{len(table)} rows scraped, {matched} matched to a country code, "
          f"{table['gdp_per_capita_usd'].notna().sum()} with a figure -> {args.out.relative_to(ROOT)}")
    unmatched = table.loc[table["iso2"].isna(), "country"].tolist()
    if unmatched:
        print("Not matched to a country code:", ", ".join(unmatched))


if __name__ == "__main__":
    main()
