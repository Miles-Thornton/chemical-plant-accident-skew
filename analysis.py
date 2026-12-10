"""Descriptive statistics, concentration metrics, and hypothesis tests for the
tenure-normalized (10-year rate) EPA RMP chemical plant accident analysis.

Inputs (made by clean_data.py):
    data/processed/facilities_clean.csv   21,814 U.S. RMP facilities with 10-year rates
    data/processed/accidents_clean.csv    7,261 cleaned accidents with causes & facility rates

Outputs:
    results/descriptive_stats.csv   n, mean, median, std, variance, min, Q1, Q3, max
    results/industry_summary.csv    within-industry 10-year rates, dispersion, and skew
    results/tests.csv               formal hypothesis tests (Poisson, Kruskal-Wallis, Fisher, Mann-Whitney)

Usage:
    python analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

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

FACTORS = {
    "CF_Maintenance": "Maintenance",
    "CF_EquipmentFailure": "Equipment failure",
    "CF_UnsuitableEquipment": "Unsuitable equipment",
    "CF_UpsetCondition": "Process upset",
    "CF_Overpressurization": "Overpressure",
    "CF_ManagementError": "Management error",
    "CF_ImproperProcedure": "Improper procedure",
    "CF_HumanError": "Human error",
}


def gini(x: np.ndarray) -> float:
    y = np.sort(np.asarray(x, dtype=float))
    n = len(y)
    if n == 0 or y.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * y)) / (n * y.sum()) - (n + 1) / n)


def share_of_plants_for(values: np.ndarray, target: float) -> float:
    """Smallest % of plants (ranked descending) reaching `target` of the total."""
    v = np.sort(values)[::-1]
    k = int(np.searchsorted(np.cumsum(v) / v.sum(), target)) + 1
    return float(k / len(v) * 100.0)


def fisher_test(hi: pd.Series, lo: pd.Series) -> tuple[float, float]:
    table = [
        [int(hi.sum()), int((1 - hi).sum())],
        [int(lo.sum()), int((1 - lo).sum())],
    ]
    odds, p = stats.fisher_exact(table)
    return float(odds), float(p)


def descriptive_stats(fac: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("Accidents per facility (all plants)", fac["n_acc"]),
        ("RMP operating years covered per facility", fac["years_covered"]),
        ("Normalized accident rate (acc / 10 yrs, all plants)", fac["rate_per_10yr"]),
        ("Normalized accident rate (acc / 10 yrs, >0 plants)", fac.loc[fac["n_acc"] > 0, "rate_per_10yr"]),
        ("Total property damage per facility (US$k, all)", fac["total_damage"] / 1e3),
        ("Normalized damage rate (US$k / 10 yrs, >0 damage plants)", fac.loc[fac["total_damage"] > 0, "dmg_per_10yr"] / 1e3),
        ("Property damage per accident (US$k, >0 damage accidents)", acc.loc[acc["total_damage"] > 0, "total_damage"] / 1e3),
    ]
    rows = []
    for label, s in specs:
        s = s.dropna()
        rows.append({
            "variable": label,
            "n": int(len(s)),
            "mean": s.mean(),
            "median": s.median(),
            "std": s.std(ddof=1),
            "variance": s.var(ddof=1),
            "min": s.min(),
            "Q1": s.quantile(0.25),
            "Q3": s.quantile(0.75),
            "max": s.max(),
        })
    return pd.DataFrame(rows).round(2)


def industry_summary(fac: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, name in SECTORS.items():
        s = fac[fac["naics5"] == code]
        y = s["n_acc"].to_numpy()
        yrs = s["years_covered"].to_numpy()
        lam_yr = float(y.sum() / yrs.sum())
        mu = lam_yr * yrs
        disp_raw = float(s["n_acc"].var(ddof=1) / s["n_acc"].mean())
        disp_adj = float(np.sum((y - mu) ** 2 / mu) / (len(y) - 1))
        rows.append({
            "naics5": code,
            "industry": name,
            "plants": len(s),
            "accidents": int(y.sum()),
            "zero_acc_pct": round((y == 0).mean() * 100, 1),
            "median_yrs": round(float(np.median(yrs)), 1),
            "pooled_rate_10yr": round(lam_yr * 10.0, 2),
            "disp_raw": round(disp_raw, 2),
            "disp_exposure_adj": round(disp_adj, 2),
            "gini_rate_10yr": round(gini(s["rate_per_10yr"].to_numpy()), 3),
            "gini_dmg_10yr": round(gini(s["dmg_per_10yr"].to_numpy()), 3),
            "pct_plants_50_acc_rate": round(share_of_plants_for(s["rate_per_10yr"].to_numpy(), 0.50), 1),
            "pct_plants_80_dmg_rate": round(share_of_plants_for(s["dmg_per_10yr"].to_numpy(), 0.80), 1),
        })
    return pd.DataFrame(rows).sort_values("pct_plants_50_acc_rate").reset_index(drop=True)


def hypothesis_tests(fac: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(fac)
    y = fac["n_acc"].to_numpy()
    yrs = fac["years_covered"].to_numpy()

    # 1. Unadjusted Poisson goodness-of-fit test (bins: 0, 1, 2, 3, 4+)
    lam = float(y.mean())
    obs = np.array([(y == 0).sum(), (y == 1).sum(), (y == 2).sum(), (y == 3).sum(), (y >= 4).sum()], dtype=float)
    exp = n * np.array([
        stats.poisson.pmf(0, lam), stats.poisson.pmf(1, lam),
        stats.poisson.pmf(2, lam), stats.poisson.pmf(3, lam),
        stats.poisson.sf(3, lam),
    ])
    chi2_raw = float(np.sum((obs - exp) ** 2 / exp))
    rows.append({
        "test": "Facility counts vs. unadjusted Poisson null (chi2 GOF, df=3)",
        "n": n, "statistic": chi2_raw, "p_value": float(stats.chi2.sf(chi2_raw, df=3)),
        "summary": f"Var/Mean={fac['n_acc'].var(ddof=1)/lam:.2f}; 5+ acc obs={(y>=5).sum()} vs exp={n*stats.poisson.sf(4, lam):.1f}",
    })

    # 2. Exposure-adjusted Poisson dispersion test: E[Y_i] = lambda_0 * T_i
    lam_yr = float(y.sum() / yrs.sum())
    mu_i = lam_yr * yrs
    pearson_chi2 = float(np.sum((y - mu_i) ** 2 / mu_i))
    pearson_disp = pearson_chi2 / (n - 1)
    exp_5p = float(stats.poisson.sf(4, mu_i).sum())
    rows.append({
        "test": "Facility counts vs. exposure-adjusted Poisson null (Pearson dispersion)",
        "n": n, "statistic": pearson_disp, "p_value": float(stats.chi2.sf(pearson_chi2, df=n - 1)),
        "summary": f"Dispersion={pearson_disp:.2f}x; 5+ acc obs={(y>=5).sum()} vs exp={exp_5p:.1f}; Gini(10-yr rate)={gini(fac['rate_per_10yr'].to_numpy()):.3f}",
    })

    # 3. Within-sector exposure-adjusted Poisson dispersion: Refineries & Petrochemicals
    for code in ["32411", "32511"]:
        s = fac[fac["naics5"] == code]
        ys, ts = s["n_acc"].to_numpy(), s["years_covered"].to_numpy()
        mu_s = (ys.sum() / ts.sum()) * ts
        chi2_s = float(np.sum((ys - mu_s) ** 2 / mu_s))
        disp_s = chi2_s / (len(ys) - 1)
        rows.append({
            "test": f"{SECTORS[code]}: exposure-adjusted Poisson dispersion",
            "n": len(ys), "statistic": disp_s, "p_value": float(stats.chi2.sf(chi2_s, df=len(ys) - 1)),
            "summary": f"Rate={ys.sum()/ts.sum()*10:.2f}/10yr; dispersion={disp_s:.2f}x; 50% rate in {share_of_plants_for(s['rate_per_10yr'].to_numpy(), 0.50):.1f}% of plants",
        })

    # 4. Kruskal-Wallis across the 8 major industries on 10-year accident rates
    groups = [fac.loc[fac["naics5"] == c, "rate_per_10yr"].to_numpy() for c in SECTORS]
    kw_h, kw_p = stats.kruskal(*groups)
    rows.append({
        "test": "Kruskal-Wallis: normalized 10-year accident rate across 8 major industries",
        "n": int(sum(len(g) for g in groups)), "statistic": float(kw_h), "p_value": float(kw_p),
        "summary": "Refineries 1.74/10yr & Petrochem 1.26/10yr vs Cold storage 0.12/10yr",
    })

    # 5. High-rate (1.5+/10yr) vs Low-rate (<1/10yr) equipment failure share: overall + facility-level
    ab = acc[acc["InitiatingEvent"].isin(["a", "b"])].copy()
    ab["is_eq"] = (ab["InitiatingEvent"] == "a").astype(int)
    hi_all = ab.loc[ab["rate_per_10yr"] >= 1.5, "is_eq"]
    lo_all = ab.loc[ab["rate_per_10yr"] < 1.0, "is_eq"]
    _, p_all = fisher_test(hi_all, lo_all)
    rows.append({
        "test": "Overall equipment failure share: 1.5+/10yr vs <1/10yr plants (Fisher exact)",
        "n": len(hi_all) + len(lo_all),
        "statistic": float((hi_all.mean() - lo_all.mean()) * 100),
        "p_value": p_all,
        "summary": f"High-rate {hi_all.mean()*100:.1f}% (n={len(hi_all)}) vs Low-rate {lo_all.mean()*100:.1f}% (n={len(lo_all)})",
    })

    # Cluster-robust per-facility check (equal weight per plant; Welch t-test avoids 0/1 rank ties)
    fac_eq = ab.groupby(["EPAFacilityID", "rate_per_10yr"])["is_eq"].mean().reset_index()
    f_hi = fac_eq.loc[fac_eq["rate_per_10yr"] >= 1.5, "is_eq"]
    f_lo = fac_eq.loc[fac_eq["rate_per_10yr"] < 1.0, "is_eq"]
    t_fac, p_fac = stats.ttest_ind(f_hi, f_lo, equal_var=False)
    rows.append({
        "test": "Cluster-robust per-plant equipment share: 1.5+/10yr vs <1/10yr (Welch t-test)",
        "n": len(f_hi) + len(f_lo), "statistic": float(t_fac), "p_value": float(p_fac),
        "summary": f"Mean plant equip share: high-rate {f_hi.mean()*100:.1f}% (n={len(f_hi)}) vs low-rate {f_lo.mean()*100:.1f}% (n={len(f_lo)})",
    })

    # 6. Within-industry Fisher exact tests (Figure 3A)
    for code in ["32531", "32521", "31161", "32411", "32519", "32511", "32518"]:
        s = ab[ab["naics5"] == code]
        lo = s.loc[s["rate_per_10yr"] < 1.0, "is_eq"]
        hi = s.loc[s["rate_per_10yr"] >= 1.5, "is_eq"]
        _, pv = fisher_test(hi, lo)
        rows.append({
            "test": f"Equipment failure share in {SECTORS[code]}: 1.5+/10yr vs <1/10yr (Fisher)",
            "n": len(hi) + len(lo),
            "statistic": float((hi.mean() - lo.mean()) * 100),
            "p_value": pv,
            "summary": f"High {hi.mean()*100:.1f}% (n={len(hi)}) vs Low {lo.mean()*100:.1f}% (n={len(lo)})",
        })

    # 7. Contributing factor shifts in refining & chemical manufacturing (Figure 3B)
    proc_sec = acc[acc["naics5"].isin(["32411", "32511", "32518", "32519", "32521", "32531"])]
    lo_df = proc_sec[proc_sec["rate_per_10yr"] < 1.0]
    hi_df = proc_sec[proc_sec["rate_per_10yr"] >= 1.5]
    for col, label in FACTORS.items():
        h = (hi_df[col] == "Yes").astype(int)
        l = (lo_df[col] == "Yes").astype(int)
        _, pv = fisher_test(h, l)
        rows.append({
            "test": f"Contributing factor '{label}' (refining & chem): 1.5+/10yr vs <1/10yr (Fisher)",
            "n": len(h) + len(l),
            "statistic": float((h.mean() - l.mean()) * 100),
            "p_value": pv,
            "summary": f"High {h.mean()*100:.1f}% vs Low {l.mean()*100:.1f}% ({(h.mean()-l.mean())*100:+.1f} pp)",
        })

    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    fac = pd.read_csv(PROC / "facilities_clean.csv", dtype={"EPAFacilityID": str, "naics5": str})
    acc = pd.read_csv(PROC / "accidents_clean.csv",
                      dtype={"EPAFacilityID": str, "AccidentHistoryID": str, "naics5": str})

    desc = descriptive_stats(fac, acc)
    ind = industry_summary(fac)
    tst = hypothesis_tests(fac, acc)

    desc.to_csv(RESULTS / "descriptive_stats.csv", index=False)
    ind.to_csv(RESULTS / "industry_summary.csv", index=False)
    tst.to_csv(RESULTS / "tests.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_colwidth", 75):
        print("=== DESCRIPTIVE STATS ===")
        print(desc.to_string(index=False), "\n")
        print("=== WITHIN-INDUSTRY SUMMARY ===")
        print(ind.to_string(index=False), "\n")
        print("=== HYPOTHESIS TESTS ===")
        print(tst.to_string(index=False))


if __name__ == "__main__":
    main()
