"""Export the raw, cleaned, and summary EPA RMP tables into a single multi-tab Excel workbook.

Output:
    data/epa_rmp_data.xlsx
        - Summary           Key tables backing Figures 1-3 (rate tiers, within-industry skew, causes)
        - Facilities_Clean  21,814 cleaned facilities with normalized 10-year rates
        - Accidents_Clean   7,261 cleaned accidents with causes and facility rates
        - Facility_Tenure   21,814 facilities with exact RMP operating years covered
        - Raw_Facilities    Original 21,814 facilities.csv extract
        - Raw_Accidents     Original 7,267 accidents.csv extract

Usage:
    python build_excel.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "epa_rmp_data.xlsx"

SECTORS = {
    "32411": "Petroleum refineries",
    "32511": "Petrochemicals",
    "32518": "Basic inorganic chem.",
    "32519": "Basic organic chem.",
    "32521": "Resins & rubber",
    "32531": "Fertilizer",
    "31161": "Meat & poultry",
    "49312": "Cold storage",
}


def share_of_plants_for(values: np.ndarray, target: float) -> float:
    v = np.sort(values)[::-1]
    k = int(np.searchsorted(np.cumsum(v) / v.sum(), target)) + 1
    return round(k / len(v) * 100.0, 2)


def build_summary_tables(fac: pd.DataFrame, acc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Table 1: Rate-tier inequality (Figure 1)
    tot_n = len(fac)
    tot_r = fac["rate_per_10yr"].sum()
    tot_d = fac["dmg_per_10yr"].sum()
    t1_rows = []
    for label, cond in [
        ("1.5+ / 10 yrs", fac["rate_per_10yr"] >= 1.5),
        ("0.5-1.5 / 10 yrs", fac["rate_per_10yr"].ge(0.5) & fac["rate_per_10yr"].lt(1.5)),
        ("< 0.5 / 10 yrs", fac["rate_per_10yr"].gt(0) & fac["rate_per_10yr"].lt(0.5)),
        ("0 / 10 yrs", fac["rate_per_10yr"] == 0),
    ]:
        s = fac[cond]
        t1_rows.append({
            "Rate Tier (acc / 10 yrs)": label,
            "Plants": len(s),
            "Share of Plants (%)": round(len(s) / tot_n * 100, 2),
            "Sum 10-Yr Accident Rate": round(s["rate_per_10yr"].sum(), 1),
            "Share of 10-Yr Accident Rate (%)": round(s["rate_per_10yr"].sum() / tot_r * 100, 2),
            "Sum 10-Yr Damage ($M)": round(s["dmg_per_10yr"].sum() / 1e6, 1),
            "Share of 10-Yr Damage (%)": round(s["dmg_per_10yr"].sum() / tot_d * 100, 2),
        })
    t1 = pd.DataFrame(t1_rows)

    # Table 2: Within-industry 10-year skew (Figure 2)
    t2_rows = []
    for code, name in SECTORS.items():
        s = fac[fac["naics5"] == code]
        t2_rows.append({
            "NAICS": code,
            "Industry": name,
            "Plants": len(s),
            "Total Accidents": int(s["n_acc"].sum()),
            "Pooled Rate (acc / 10 yrs)": round(s["n_acc"].sum() / s["years_covered"].sum() * 10, 2),
            "% Plants Driving 50% of 10-Yr Accident Rate": share_of_plants_for(s["rate_per_10yr"].to_numpy(), 0.50),
            "% Plants Driving 80% of 10-Yr Damage Rate": share_of_plants_for(s["dmg_per_10yr"].to_numpy(), 0.80),
        })
    t2 = pd.DataFrame(t2_rows).sort_values("% Plants Driving 50% of 10-Yr Accident Rate")

    # Table 3: High-rate (1.5+/10yr) vs low-rate (<1/10yr) equipment failure share (Figure 3A)
    ab = acc[acc["InitiatingEvent"].isin(["a", "b"])].copy()
    ab["is_eq"] = (ab["InitiatingEvent"] == "a").astype(int)
    t3_rows = []
    for code in ["32531", "31161", "32519", "32411", "32521", "32511", "32518"]:
        s = ab[ab["naics5"] == code]
        lo = s.loc[s["rate_per_10yr"] < 1.0, "is_eq"]
        hi = s.loc[s["rate_per_10yr"] >= 1.5, "is_eq"]
        p = float(stats.fisher_exact([
            [int(hi.sum()), int((1 - hi).sum())],
            [int(lo.sum()), int((1 - lo).sum())],
        ])[1])
        t3_rows.append({
            "Industry": SECTORS[code],
            "Low-Rate (<1/10yr) n": len(lo),
            "Low-Rate Equip Failure (%)": round(lo.mean() * 100, 1),
            "High-Rate (1.5+/10yr) n": len(hi),
            "High-Rate Equip Failure (%)": round(hi.mean() * 100, 1),
            "Difference (pp)": round((hi.mean() - lo.mean()) * 100, 1),
            "Fisher p-value": round(p, 4),
        })
    t3 = pd.DataFrame(t3_rows).sort_values("Difference (pp)", ascending=False)
    return t1, t2, t3


def format_sheet(ws, df: pd.DataFrame, header_fmt) -> None:
    """Style header row, freeze top row, enable autofilter, and set readable column widths."""
    ws.freeze_panes(1, 0)
    ws.autofilter(0, 0, len(df), len(df.columns) - 1)
    for col_idx, col_name in enumerate(df.columns):
        ws.write(0, col_idx, col_name, header_fmt)
        sample = df[col_name].head(200).astype(str).str.len().max() if len(df) else 10
        width = min(max(len(str(col_name)) + 2, int(sample) + 2, 10), 42)
        ws.set_column(col_idx, col_idx, width)


def main() -> None:
    fac_clean = pd.read_csv(PROC / "facilities_clean.csv", dtype={"EPAFacilityID": str, "naics5": str})
    acc_clean = pd.read_csv(PROC / "accidents_clean.csv",
                            dtype={"EPAFacilityID": str, "AccidentHistoryID": str, "naics5": str})
    tenure = pd.read_csv(RAW / "facility_tenure.csv", dtype={"EPAFacilityID": str})
    fac_raw = pd.read_csv(RAW / "facilities.csv", dtype={"EPAFacilityID": str, "NAICSCodesInLatest": str},
                          low_memory=False)
    acc_raw = pd.read_csv(RAW / "accidents.csv",
                          dtype={"EPAFacilityID": str, "AccidentHistoryID": str, "NAICSCode": str,
                                 "AccidentReleaseDuration": str, "AccidentTime": str},
                          low_memory=False)

    t1, t2, t3 = build_summary_tables(fac_clean, acc_clean)

    with pd.ExcelWriter(OUT, engine="xlsxwriter") as writer:
        wb = writer.book
        hdr_fmt = wb.add_format({"bold": True, "bg_color": "#eef3fb", "border": 1, "font_color": "#0b0b0b"})
        sec_fmt = wb.add_format({"bold": True, "font_size": 11, "font_color": "#184f95"})

        # 1. Summary tab with all 3 key analysis tables stacked cleanly
        ws_sum = wb.add_worksheet("Summary")
        writer.sheets["Summary"] = ws_sum
        row = 0
        for heading, tbl in [
            ("1. Concentration by Normalized 10-Year Accident Rate Tier (21,814 U.S. RMP Facilities)", t1),
            ("2. Within-Industry Skew Ranked by 10-Year Accident & Damage Rates", t2),
            ("3. Equipment Failure Share: High-Rate (1.5+/10 yr) vs. Low-Rate (<1/10 yr) Plants", t3),
        ]:
            ws_sum.write(row, 0, heading, sec_fmt)
            row += 1
            tbl.to_excel(writer, sheet_name="Summary", startrow=row, index=False)
            for c_idx, c_name in enumerate(tbl.columns):
                ws_sum.write(row, c_idx, c_name, hdr_fmt)
            row += len(tbl) + 3
        for c_idx in range(8):
            ws_sum.set_column(c_idx, c_idx, 24 if c_idx == 0 else 20)

        # 2-6. Data tabs
        tabs = [
            ("Facilities_Clean", fac_clean),
            ("Accidents_Clean", acc_clean),
            ("Facility_Tenure", tenure),
            ("Raw_Facilities", fac_raw),
            ("Raw_Accidents", acc_raw),
        ]
        for sheet_name, df in tabs:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            format_sheet(writer.sheets[sheet_name], df, hdr_fmt)

    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT} ({size_mb:.2f} MB) with 6 tabs: Summary, Facilities_Clean, Accidents_Clean, Facility_Tenure, Raw_Facilities, Raw_Accidents")


if __name__ == "__main__":
    main()
