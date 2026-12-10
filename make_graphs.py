"""Generate the three tenure-normalized (10-year rate) skew graphs for U.S. EPA RMP plants.

Inputs (made by clean_data.py):
    data/processed/facilities_clean.csv
    data/processed/accidents_clean.csv

Outputs (300 DPI PNGs):
    figures/1_tier_inequality.png
    figures/2_within_industry_skew.png
    figures/3_equipment_failure_shift.png

Usage:
    python make_graphs.py
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "figures"

# Palette and clean typography
RED = "#c0392b"         # high-rate plants / main emphasis
BLUE = "#2f6db5"        # comparison group
LIGHT_BLUE = "#a9c6e8"
LIGHT_GRAY = "#e4e3dc"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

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


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 9.5,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 300,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "text.color": INK,
    })


def add_title(fig, text: str, sub: str, y: float = 0.975) -> None:
    fig.text(0.02, y, text, fontsize=12, fontweight="bold", color=INK, va="top")
    if sub:
        fig.text(0.02, y - 0.065, sub, fontsize=8.8, color=INK_2, va="top")


# ---------------------------------------------------------------- Figure 1
def plot_tier_inequality(fac: pd.DataFrame) -> None:
    """Share of plants, 10-year accident rate, and 10-year damage rate by rate tier."""
    tiers = [
        ("1.5+ / 10 yrs", fac["rate_per_10yr"] >= 1.5, RED, "white"),
        ("0.5–1.5", fac["rate_per_10yr"].ge(0.5) & fac["rate_per_10yr"].lt(1.5), BLUE, "white"),
        ("< 0.5", fac["rate_per_10yr"].gt(0) & fac["rate_per_10yr"].lt(0.5), LIGHT_BLUE, INK),
        ("0", fac["rate_per_10yr"] == 0, LIGHT_GRAY, INK_2),
    ]
    totals = [len(fac), fac["rate_per_10yr"].sum(), fac["dmg_per_10yr"].sum()]
    rows = ["Plants", "Accidents\n(10-yr rate)", "Damage\n(10-yr rate)"]
    notes = [
        f"{len(fac):,} plants",
        f"{totals[1]:,.0f} / 10 yrs",
        f"${totals[2] / 1e9:.1f}B / 10 yrs",
    ]

    hi = fac[fac["rate_per_10yr"] >= 1.5]
    p_hi = len(hi) / totals[0] * 100
    a_hi = hi["rate_per_10yr"].sum() / totals[1] * 100
    d_hi = hi["dmg_per_10yr"].sum() / totals[2] * 100

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.array([2, 1, 0])
    left = np.zeros(3)
    for name, cond, color, txt in tiers:
        sub = fac[cond]
        vals = np.array([
            len(sub) / totals[0],
            sub["rate_per_10yr"].sum() / totals[1],
            sub["dmg_per_10yr"].sum() / totals[2],
        ]) * 100
        lbl = name if "10 yrs" in name else f"{name} / 10 yrs"
        ax.barh(y, vals, left=left, height=0.62, color=color, edgecolor=SURFACE, lw=1.5, label=lbl)
        for yi, lft, v in zip(y, left, vals):
            if v >= 6:
                ax.text(lft + v / 2, yi, f"{v:.0f}%", ha="center", va="center",
                        fontsize=9.5, fontweight="bold", color=txt)
        left += vals

    ax.annotate(
        f"Just {p_hi:.1f}% of plants\n({len(hi):,} plants)",
        xy=(p_hi / 2, 2.31), xytext=(4.5, 2.60), fontsize=8.3, color=RED,
        fontweight="bold", va="bottom",
        arrowprops=dict(arrowstyle="-", color=RED, lw=1),
    )

    for yi, note in zip(y, notes):
        ax.text(101.2, yi, note, va="center", fontsize=8, color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=9.2, color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, 3.05)
    ax.set_xticks([])
    ax.grid(False)
    for s in ["left", "bottom", "top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8.2,
        frameon=False, title="Plants grouped by normalized accident rate (per 10 operating years)",
        title_fontsize=8.2, handlelength=1.2,
    )

    add_title(
        fig,
        f"Just {p_hi:.1f}% of plants drive {a_hi:.0f}% of the accident rate and {d_hi:.0f}% of damage",
        "Normalized by each plant's exact RMP operating years covered (1994–2025) to remove tenure bias",
    )
    fig.tight_layout(rect=[0, 0.02, 0.88, 0.87])
    fig.savefig(OUT / "1_tier_inequality.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2
def share_of_plants_for(values: np.ndarray, target: float) -> float:
    """Smallest % of plants (ranked worst first) reaching `target` of the industry total."""
    v = np.sort(values)[::-1]
    k = int(np.searchsorted(np.cumsum(v) / v.sum(), target)) + 1
    return k / len(v) * 100


def plot_within_industry_skew(fac: pd.DataFrame) -> None:
    """Concentration of 10-year accident and damage rates inside 8 major industries."""
    rows = []
    for code, name in SECTORS.items():
        s = fac[fac["naics5"] == code]
        rows.append({
            "name": f"{name} ({len(s):,})",
            "acc50": share_of_plants_for(s["rate_per_10yr"].to_numpy(), 0.50),
            "dmg80": share_of_plants_for(s["dmg_per_10yr"].to_numpy(), 0.80),
        })
    d = pd.DataFrame(rows).sort_values("acc50").reset_index(drop=True)

    # Split x-axis: linear 0–15% on the left half, log 15–90% on the right half
    split, frac, xmax = 15.0, 0.5, 90.0

    def fwd(x):
        x = np.asarray(x, dtype=float)
        lin = x / split * frac
        log = frac + np.log10(np.clip(x, split, None) / split) / np.log10(xmax / split) * (1 - frac)
        return np.where(x <= split, lin, log)

    def inv(u):
        u = np.asarray(u, dtype=float)
        lin = u / frac * split
        log = split * 10 ** ((u - frac) / (1 - frac) * np.log10(xmax / split))
        return np.where(u <= frac, lin, log)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.set_xscale("function", functions=(fwd, inv))
    y = np.arange(len(d))
    h = 0.38
    for col, off, color, label in [
        ("acc50", +h / 2, BLUE, "Plants driving 50% of 10-yr accident rate"),
        ("dmg80", -h / 2, RED, "Plants driving 80% of 10-yr damage rate"),
    ]:
        ax.barh(y + off, d[col], height=h, color=color, zorder=3, label=label)
        for yi, v in zip(y, d[col]):
            ax.annotate(
                f"{v:.1f}%", (v, yi + off), xytext=(3, 0), textcoords="offset points",
                va="center", fontsize=7.8, color=INK_2, zorder=5,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6),
            )

    top = ax.get_xaxis_transform()
    for x, color in [(50, BLUE), (80, RED)]:
        ax.axvline(x, color=color, lw=1.4, ls=(0, (5, 3)), zorder=2)
        ax.text(x, 1.01, f"No skew\n{x}%", transform=top, ha="center", va="bottom",
                fontsize=7.6, color=color, fontweight="bold")

    ax.axvline(split, color=MUTED, lw=0.8, zorder=1)
    ax.text(split, -1.2, "← linear   |   log scale →", ha="center", va="top", fontsize=7, color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels(d["name"], fontsize=8.5)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 30, 50, 80])
    ax.set_xticklabels(["0", "3", "6", "9", "12", "15", "30", "50", "80"])
    ax.minorticks_off()
    ax.set_xlabel("% of plants in that industry", fontsize=8.8, labelpad=16)
    ax.grid(axis="y", visible=False)
    ax.tick_params(labelsize=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.6,
              frameon=False, borderaxespad=0.3, handlelength=1.2)

    add_title(
        fig,
        "The skew holds inside every industry even on 10-year rates",
        "Ranked by accidents & damage per 10 operating years; dashed lines = equal rates across plants",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT / "2_within_industry_skew.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 3
def fisher_p(a: pd.Series, b: pd.Series) -> float:
    return float(stats.fisher_exact([
        [int(a.sum()), int((1 - a).sum())],
        [int(b.sum()), int((1 - b).sum())],
    ])[1])


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def plot_equipment_shift(acc: pd.DataFrame) -> None:
    """Compare equipment failure and contributing factors in high-rate (1.5+/10yr) vs low-rate (<1/10yr) plants."""
    hi_cut, lo_cut = 1.5, 1.0

    # Panel A: equipment failure share across 7 major industries
    ab = acc[acc["InitiatingEvent"].isin(["a", "b"])].copy()
    ab["is_eq"] = (ab["InitiatingEvent"] == "a").astype(int)
    rows = []
    for code in ["32531", "31161", "32519", "32411", "32521", "32511", "32518"]:
        s = ab[ab["naics5"] == code]
        lo = s.loc[s["rate_per_10yr"] < lo_cut, "is_eq"]
        hi = s.loc[s["rate_per_10yr"] >= hi_cut, "is_eq"]
        rows.append({"name": SECTORS[code], "lo": lo.mean() * 100, "hi": hi.mean() * 100,
                     "p": fisher_p(hi, lo)})
    da = pd.DataFrame(rows)
    da["diff"] = da["hi"] - da["lo"]
    da = da.sort_values("diff").reset_index(drop=True)

    # Panel B: contributing factors in refining & chemical manufacturing
    proc_sec = acc[acc["naics5"].isin(["32411", "32511", "32518", "32519", "32521", "32531"])]
    lo_df = proc_sec[proc_sec["rate_per_10yr"] < lo_cut]
    hi_df = proc_sec[proc_sec["rate_per_10yr"] >= hi_cut]
    factors = {
        "CF_Maintenance": "Maintenance",
        "CF_EquipmentFailure": "Equipment failure",
        "CF_UnsuitableEquipment": "Unsuitable equipment",
        "CF_UpsetCondition": "Process upset",
        "CF_Overpressurization": "Overpressure",
        "CF_ManagementError": "Management error",
        "CF_ImproperProcedure": "Improper procedure",
        "CF_HumanError": "Human error",
    }
    cf_rows = []
    for col, name in factors.items():
        h = (hi_df[col] == "Yes").astype(int)
        l = (lo_df[col] == "Yes").astype(int)
        cf_rows.append({"name": name, "diff": (h.mean() - l.mean()) * 100, "p": fisher_p(h, l)})
    db = pd.DataFrame(cf_rows).sort_values("diff").reset_index(drop=True)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})

    y = np.arange(len(da))
    a1.hlines(y, da["lo"], da["hi"], color=AXIS, lw=2.4, zorder=2)
    a1.scatter(da["lo"], y, s=48, color=BLUE, edgecolor=SURFACE, lw=1, zorder=3,
               label="< 1 acc. / 10 yrs")
    a1.scatter(da["hi"], y, s=48, color=RED, edgecolor=SURFACE, lw=1, zorder=3,
               label="1.5+ acc. / 10 yrs")
    for yi, r in da.iterrows():
        sig = stars(r["p"])
        x_lbl = max(r["hi"], r["lo"]) + 1.5
        a1.text(x_lbl, yi, f"{r['diff']:+.0f}{sig}", va="center", fontsize=8,
                color=INK if sig else MUTED, fontweight="bold" if sig else "normal")
    a1.set_yticks(y)
    a1.set_yticklabels(da["name"], fontsize=8.3)
    a1.set_xlim(40, 90)
    a1.set_ylim(-0.6, len(da) - 0.4)
    a1.set_xlabel("% of accidents started by equipment failure\n(rest started by human error)", fontsize=8.3)
    a1.set_title("A. Equipment failure is more common at high-rate plants", fontsize=9, loc="left", pad=22)
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.6, frameon=False,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    a1.grid(axis="y", visible=False)
    a1.tick_params(labelsize=8)

    y = np.arange(len(db))
    colors = [RED if v > 0 else BLUE for v in db["diff"]]
    a2.barh(y, db["diff"], height=0.6, color=colors, zorder=3)
    a2.axvline(0, color=INK_2, lw=0.9, zorder=4)
    for yi, r in db.iterrows():
        sig = stars(r["p"])
        right = r["diff"] >= 0
        a2.text(r["diff"] + (0.4 if right else -0.4), yi, f"{r['diff']:+.1f}{sig}",
                ha="left" if right else "right", va="center", fontsize=8,
                color=INK if sig else MUTED, fontweight="bold" if sig else "normal")
    a2.set_yticks(y)
    a2.set_yticklabels(db["name"], fontsize=8.3)
    a2.set_xlim(-15, 10)
    a2.set_ylim(-0.6, len(db) - 0.4)
    a2.set_xlabel("Percentage-point difference,\n1.5+ / 10 yr plants minus < 1 / 10 yr plants", fontsize=8.3)
    a2.set_title("B. Contributing factors (refining & chemical plants)", fontsize=9, loc="left", pad=22)
    a2.text(0.5, 1.0, "← less common at high-rate plants      more common →",
            transform=a2.transAxes, ha="center", va="bottom", fontsize=7.5, color=MUTED)
    a2.grid(axis="y", visible=False)
    a2.tick_params(labelsize=8)

    add_title(
        fig,
        "High-rate plants fail more from equipment and maintenance",
        "Causes compared between plants with 1.5+ vs. < 1 accidents per 10 operating years (tenure-normalized)",
        y=0.98,
    )
    fig.text(
        0.02, 0.015,
        "Fisher exact test: * p < 0.05, ** p < 0.01, *** p < 0.001. Causes are self-reported by plant operators.",
        fontsize=7.2, color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.88], w_pad=2.5)
    fig.savefig(OUT / "3_equipment_failure_shift.png", dpi=300)
    plt.close(fig)


def main() -> None:
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fac = pd.read_csv(PROC / "facilities_clean.csv", dtype={"EPAFacilityID": str, "naics5": str})
    acc = pd.read_csv(PROC / "accidents_clean.csv",
                      dtype={"EPAFacilityID": str, "AccidentHistoryID": str, "naics5": str})

    plot_tier_inequality(fac)
    plot_within_industry_skew(fac)
    plot_equipment_shift(acc)
    print(f"Wrote 3 figures -> {OUT}")


if __name__ == "__main__":
    main()
