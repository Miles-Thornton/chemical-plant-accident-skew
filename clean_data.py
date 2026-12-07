"""Clean and merge U.S. EPA Risk Management Program (RMP) accident and facility data,
computing normalized 10-year accident and property-damage rates per facility.

Inputs:
    data/raw/accidents.csv         7,267 deduplicated RMP accident reports
    data/raw/facilities.csv        21,814 RMP-regulated facilities (incl. zero-accident sites)
    data/raw/facility_tenure.csv   Exact RMP operating years covered per facility (union of
                                   5-year lookback windows from EPA submissions.csv). If
                                   data/raw/submissions.csv is present, tenure is recomputed.

Outputs:
    data/processed/facilities_clean.csv   21,814 facilities with 10-year accident & damage rates
    data/processed/accidents_clean.csv    7,261 cleaned accidents with causes & facility rates

Usage:
    python clean_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

CF_COLS = [
    "CF_Maintenance", "CF_EquipmentFailure", "CF_UnsuitableEquipment",
    "CF_UpsetCondition", "CF_Overpressurization", "CF_ManagementError",
    "CF_ImproperProcedure", "CF_HumanError",
]


def load_or_compute_tenure() -> pd.DataFrame:
    """Return exact RMP operating years covered per facility (union of 5-yr filing windows)."""
    subs_path = RAW / "submissions.csv"
    cache_path = RAW / "facility_tenure.csv"

    if not subs_path.exists():
        return pd.read_csv(cache_path, dtype={"EPAFacilityID": str})

    subs = pd.read_csv(
        subs_path,
        usecols=["EPAFacilityID", "ReceiptDate", "ValidationDate"],
        dtype={"EPAFacilityID": str},
        low_memory=False,
    )
    dt = pd.to_datetime(subs["ReceiptDate"], errors="coerce").fillna(
        pd.to_datetime(subs["ValidationDate"], errors="coerce")
    )
    subs = subs.assign(dt=dt).dropna(subset=["dt"]).sort_values(["EPAFacilityID", "dt"])

    t0 = pd.Timestamp("1990-01-01")
    min_start = (pd.Timestamp("1994-06-21") - t0).days / 365.25
    t_end = (subs["dt"] - t0).dt.days.to_numpy() / 365.25
    t_start = np.maximum(t_end - 5.0, min_start)
    fids = subs["EPAFacilityID"].to_numpy()

    rows = []
    cur_fid, cur_s, cur_e, total = None, 0.0, 0.0, 0.0
    for fid, s, e in zip(fids, t_start, t_end):
        if fid != cur_fid:
            if cur_fid is not None:
                rows.append((cur_fid, round(total + (cur_e - cur_s), 3)))
            cur_fid, cur_s, cur_e, total = fid, s, e, 0.0
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_fid is not None:
        rows.append((cur_fid, round(total + (cur_e - cur_s), 3)))

    tenure = pd.DataFrame(rows, columns=["EPAFacilityID", "years_covered"])
    tenure.to_csv(cache_path, index=False)
    return tenure


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)

    # 1. Load raw tables (keep IDs and NAICS codes as strings to preserve leading zeros)
    acc = pd.read_csv(
        RAW / "accidents.csv",
        dtype={"EPAFacilityID": str, "AccidentHistoryID": str, "NAICSCode": str},
        low_memory=False,
    )
    fac = pd.read_csv(
        RAW / "facilities.csv",
        dtype={"EPAFacilityID": str, "NAICSCodesInLatest": str},
        low_memory=False,
    )
    tenure = load_or_compute_tenure()

    # 2. Clean accidents: deduplicate by ID and drop 6 invalid date typos (<1994 or >2025)
    n_raw = len(acc)
    acc = acc.drop_duplicates(subset=["AccidentHistoryID"]).copy()
    acc["year"] = pd.to_datetime(acc["AccidentDate"], errors="coerce").dt.year
    acc = acc[acc["year"].between(1994, 2025)].copy()
    acc["year"] = acc["year"].astype(int)
    print(f"Accidents: {n_raw:,} raw -> {len(acc):,} clean ({n_raw - len(acc)} invalid dates removed)")

    for col in ["OnsitePropertyDamage", "OffsitePropertyDamage"]:
        acc[col] = pd.to_numeric(acc[col], errors="coerce").fillna(0.0)
    acc["total_damage"] = acc["OnsitePropertyDamage"] + acc["OffsitePropertyDamage"]
    acc["naics5"] = acc["NAICSCode"].astype(str).str[:5]

    # 3. Clean facilities, attach RMP operating tenure, and aggregate accidents per plant
    fac = fac.drop_duplicates(subset=["EPAFacilityID"]).copy()
    fac["naics5"] = fac["NAICSCodesInLatest"].astype(str).str.split(r"[,•\s]+").str[0].str[:5]
    fac = fac.merge(tenure[["EPAFacilityID", "years_covered"]], on="EPAFacilityID", how="left")

    acc_agg = acc.groupby("EPAFacilityID").agg(
        n_acc=("AccidentHistoryID", "count"),
        total_damage=("total_damage", "sum"),
    ).reset_index()

    fac = fac.merge(acc_agg, on="EPAFacilityID", how="left")
    fac["n_acc"] = fac["n_acc"].fillna(0).astype(int)
    fac["total_damage"] = fac["total_damage"].fillna(0.0)

    # Normalized 10-year operating rates (removes bias from longer-tenured facilities)
    fac["rate_per_10yr"] = fac["n_acc"] / fac["years_covered"] * 10.0
    fac["dmg_per_10yr"] = fac["total_damage"] / fac["years_covered"] * 10.0

    # Attach facility accident count and 10-year rate back to each accident row
    acc = acc.merge(
        fac[["EPAFacilityID", "years_covered", "n_acc", "rate_per_10yr"]],
        on="EPAFacilityID",
        how="left",
    )

    # 4. Write compact processed CSVs
    fac_cols = [
        "EPAFacilityID", "Name", "State", "naics5",
        "years_covered", "n_acc", "rate_per_10yr", "total_damage", "dmg_per_10yr",
    ]
    acc_cols = [
        "EPAFacilityID", "AccidentHistoryID", "year", "naics5",
        "InitiatingEvent", "total_damage", "years_covered", "n_acc", "rate_per_10yr",
    ] + CF_COLS

    fac[fac_cols].to_csv(PROC / "facilities_clean.csv", index=False)
    acc[acc_cols].to_csv(PROC / "accidents_clean.csv", index=False)
    print(f"Saved {len(fac):,} facilities -> {PROC / 'facilities_clean.csv'}")
    print(f"Saved {len(acc):,} accidents  -> {PROC / 'accidents_clean.csv'}")


if __name__ == "__main__":
    main()
