"""An industry label for each S&P 500 company, from the SEC submissions files already saved (no network).

``python -m stockwatch.sp500_industries`` writes ``stockwatch/sp500_industries.csv``: one row per company
key with the SIC of its latest CIK window and that SIC's major group (the first two digits). A major
group with fewer than ``SMALL`` companies is labelled with its SIC division instead, as a range.

Known limit: the SIC is the one each CIK's submissions file has today, and it is used for every past
day. A company that changed its SIC is labelled with the current one throughout. shortcut: one SIC per
company, not per day; upgrade when a model needs the industry as it was on each day.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from stockwatch import model_prices, sp500_filings

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "stockwatch" / "sp500_industries.csv"
LAST_DAY = "2026-12-18"         # the saved files are newer than this (sp500_filings.saved_paths)
SMALL = 8
COLUMNS = ["company", "cik", "sic", "sic_description", "group", "group_name", "note"]
BANK_GROUP = "60"               # the two companies with no SEC filer are banks: SIC 60, depository institutions
DIVISIONS = [("01-09", 1, 9), ("10-14", 10, 14), ("15-17", 15, 17), ("20-39", 20, 39), ("40-49", 40, 49),
             ("50-51", 50, 51), ("52-59", 52, 59), ("60-67", 60, 67), ("70-89", 70, 89), ("91-99", 91, 99)]
GROUP_NAMES = {
    "01-09": "Agriculture, forestry and fishing", "10-14": "Mining", "15-17": "Construction",
    "20-39": "Manufacturing", "40-49": "Transportation, communications, electric, gas and sanitary services",
    "50-51": "Wholesale trade", "52-59": "Retail trade", "60-67": "Finance, insurance and real estate",
    "70-89": "Services", "91-99": "Public administration", "none": "No SIC on file",
    "01": "Agricultural production - crops", "10": "Metal mining", "13": "Oil and gas extraction",
    "14": "Mining and quarrying of nonmetallic minerals (no fuels)",
    "15": "Building construction: general contractors and operative builders",
    "16": "Heavy construction other than building", "17": "Construction: special trade contractors",
    "20": "Food and kindred products", "21": "Tobacco products", "22": "Textile mill products",
    "23": "Apparel and other finished products from fabrics", "24": "Lumber and wood products (no furniture)",
    "25": "Furniture and fixtures", "26": "Paper and allied products", "27": "Printing, publishing and allied industries",
    "28": "Chemicals and allied products", "29": "Petroleum refining and related industries",
    "30": "Rubber and miscellaneous plastics products", "31": "Leather and leather products",
    "32": "Stone, clay, glass and concrete products", "33": "Primary metal industries",
    "34": "Fabricated metal products", "35": "Industrial machinery and computer equipment",
    "36": "Electronic and other electrical equipment", "37": "Transportation equipment",
    "38": "Measuring, analysing and controlling instruments; photographic, medical and optical goods",
    "39": "Miscellaneous manufacturing industries", "40": "Railroad transportation",
    "42": "Motor freight transportation and warehousing", "44": "Water transportation",
    "45": "Transportation by air", "47": "Transportation services", "48": "Communications",
    "49": "Electric, gas and sanitary services", "50": "Wholesale trade: durable goods",
    "51": "Wholesale trade: nondurable goods", "52": "Building materials, hardware and garden supply dealers",
    "53": "General merchandise stores", "54": "Food stores", "55": "Automotive dealers and gasoline service stations",
    "56": "Apparel and accessory stores", "57": "Home furniture, furnishings and equipment stores",
    "58": "Eating and drinking places", "59": "Miscellaneous retail", "60": "Depository institutions",
    "61": "Non-depository credit institutions", "62": "Security and commodity brokers, dealers and exchanges",
    "63": "Insurance carriers", "64": "Insurance agents, brokers and service", "65": "Real estate",
    "67": "Holding and other investment offices", "70": "Hotels, rooming houses, camps and other lodging places",
    "72": "Personal services", "73": "Business services", "75": "Automotive repair, services and parking",
    "78": "Motion pictures", "79": "Amusement and recreation services", "80": "Health services",
    "87": "Engineering, accounting, research, management and related services",
}


def division(major: str) -> str:
    number = int(major)
    for label, low, high in DIVISIONS:
        if low <= number <= high:
            return label
    raise ValueError(f"SIC major group {major} is in no SIC division: add it to DIVISIONS")


def latest(found: pd.DataFrame) -> pd.Series:
    """The CIK whose window runs latest: an open end is latest, then the later start."""
    return found.loc[max(found.index, key=lambda i: (found.at[i, "cik_to"] or "9999-12-31", found.at[i, "cik_from"]))]


def build(ciks: pd.DataFrame, folder: Path = None) -> pd.DataFrame:
    """One row per company key from the saved submissions files, grouped as the module says."""
    filed = ciks[ciks["cik"] != ""]
    mains = {}
    for path in sp500_filings.saved_paths(sorted(set(filed["cik"])), LAST_DAY, folder):
        if "-submissions" not in path.name:
            mains[path.name.split("_")[0][3:]] = path
    rows = []
    for company, own in ciks.groupby("company", sort=True):
        if (own["cik"] == "").all():
            rows.append({"company": company, "cik": "", "sic": "", "sic_description": "", "major": BANK_GROUP,
                         "note": own["note"].iloc[0]})
            continue
        found = own[own["cik"] != ""]
        chosen = latest(found)
        sics = {cik: json.loads(mains[cik].read_bytes()) for cik in found["cik"]}
        sic = sics[chosen["cik"]].get("sic", "")
        notes = []
        if sic == "":
            notes.append("the SEC file has no SIC")
        for cik, data in sics.items():
            if cik != chosen["cik"] and data.get("sic", "") != sic:
                notes.append(f"CIK {cik} has SIC {data.get('sic', '') or 'none'}, not used: its window is not the latest")
        rows.append({"company": company, "cik": chosen["cik"], "sic": sic,
                     "sic_description": sics[chosen["cik"]].get("sicDescription", ""),
                     "major": sic[:2] if sic else "none", "note": "; ".join(notes)})
    frame = pd.DataFrame(rows)
    counts = frame.loc[frame["major"] != "none"].groupby("major")["company"].nunique()
    small = set(counts[counts < SMALL].index)
    frame["group"] = [division(major) if major in small else major for major in frame["major"]]
    frame["group_name"] = frame["group"].map(GROUP_NAMES)
    return frame[COLUMNS]


def write_industries(table: pd.DataFrame, path: Path = CSV) -> None:
    table.to_csv(path, index=False, lineterminator="\n")


def load_industries(path: Path = CSV) -> pd.DataFrame:
    """The industry table, checked: the columns, and every company key of ``model_prices`` on exactly one row."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != COLUMNS:
        raise ValueError(f"{path} must have the columns {COLUMNS}")
    keys = set(model_prices.load_companies()["company"])
    twice = table.loc[table["company"].duplicated(), "company"].tolist()
    missing = sorted(keys - set(table["company"]))
    unknown = sorted(set(table["company"]) - keys)
    if twice or missing or unknown:
        raise ValueError(f"{path}: one row per company key; twice {twice}, missing {missing}, unknown {unknown}")
    return table


def main(argv: list) -> None:
    if argv:
        raise SystemExit("usage: python -m stockwatch.sp500_industries")
    companies = model_prices.load_companies()
    table = build(sp500_filings.load_ciks(companies))
    write_industries(table)
    print(f"{len(table)} companies, {table['group'].nunique()} groups -> {CSV}")


if __name__ == "__main__":
    main(sys.argv[1:])
