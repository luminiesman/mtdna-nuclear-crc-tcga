"""WP3 pilot: per-patient summaries of HoVer-Net neoplastic nuclei and an exploratory look against mtDNA.
n = 15 patients: this is a feasibility pilot, NOT an association test.

Run: .venv/bin/python -I wp3_pilot_summary.py <project folder>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(sys.argv[1])
P = ROOT / "results/WP3_pilot"
AREA_MIN, AREA_MAX = 10.0, 300.0
BINS = np.linspace(np.log10(AREA_MIN), np.log10(AREA_MAX), 41)

pilot = pd.read_csv(P / "pilot_patients.csv")
nuc = {f.stem: pd.read_parquet(f) for f in sorted((P / "hovernet").glob("*.parquet"))}
neo = {k: v[(v.type == "neoplastic") & v.area_um2.between(AREA_MIN, AREA_MAX)] for k, v in nuc.items()}
large_cut = pd.concat(neo.values()).area_um2.quantile(0.95)


def entropy(a):
    h, _ = np.histogram(np.clip(np.log10(a), BINS[0], BINS[-1]), bins=BINS)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


rows = []
for p, d in neo.items():
    a = d.area_um2
    allp = nuc[p]
    tile_med = d.groupby("tile").area_um2.median()
    rows.append({
        "patient": p, "n_tiles": int(allp.n_tiles_sampled.iloc[0]), "n_clean_tumour_tiles": int(allp.n_clean_tumour_tiles.iloc[0]),
        "n_nuclei_all": len(allp), "n_neoplastic": len(d), "frac_neoplastic": len(d) / len(allp),
        "area_mean": a.mean(), "area_median": a.median(), "area_CV": a.std() / a.mean(),
        "area_IQR_over_median": (a.quantile(.75) - a.quantile(.25)) / a.median(), "area_entropy_bits": entropy(a),
        "frac_large_nuclei": (a > large_cut).mean(),
        "between_tile_CV_of_median_area": tile_med.std() / tile_med.mean(),
        "circularity_median": d.circularity.median(), "eccentricity_median": d.eccentricity.median(),
        "solidity_median": d.solidity.median(), "frac_irregular_solidity_lt_0.9": (d.solidity < 0.9).mean(),
        "hema_mean_median": d.hema_mean.median(), "hema_texture_entropy_median": d.hema_texture_entropy.median()})
f = pilot[["patient", "tertile", "reznik_study", "mt_z", "WGD", "ploidy_ABSOLUTE", "purity_ABSOLUTE"]].merge(pd.DataFrame(rows), on="patient")
f = f.sort_values("mt_z")
f.to_csv(P / "pilot_hovernet_neoplastic_features.csv", index=False)

feats = ["area_median", "area_CV", "area_entropy_bits", "frac_large_nuclei", "between_tile_CV_of_median_area",
         "circularity_median", "eccentricity_median", "solidity_median", "hema_texture_entropy_median"]
expl = []
for c in feats:
    for x in ["mt_z", "ploidy_ABSOLUTE"]:
        rho, p = stats.spearmanr(f[x], f[c])
        expl.append({"feature": c, "vs": x, "n": len(f), "rho": rho, "p_uncorrected": p})
expl = pd.DataFrame(expl)
expl.to_csv(P / "pilot_exploratory_correlations.csv", index=False)

# reliability: split each patient's tiles into two halves (odd / even tile index), recompute features
half = []
for p, d in neo.items():
    for h in (0, 1):
        s = d[d.tile % 2 == h]
        a = s.area_um2
        half.append({"patient": p, "half": h, "area_median": a.median(), "area_CV": a.std() / a.mean(),
                     "area_entropy_bits": entropy(a), "circularity_median": s.circularity.median(),
                     "solidity_median": s.solidity.median(), "hema_texture_entropy_median": s.hema_texture_entropy.median()})
half = pd.DataFrame(half)
rel = []
for c in [c for c in half.columns if c not in ("patient", "half")]:
    w = half.pivot(index="patient", columns="half", values=c)
    r = stats.pearsonr(w[0], w[1])[0]
    rel.append({"feature": c, "split_half_r": r, "spearman_brown": 2 * r / (1 + r)})
rel = pd.DataFrame(rel)
rel.to_csv(P / "pilot_split_half_reliability.csv", index=False)

# figure: per-patient area distributions ordered by mtDNA + two summary scatters
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
TC = {"low": "#2b6cb0", "mid": "#9e9e9e", "high": "#c0392b"}
fig = plt.figure(figsize=(183 / 25.4, 95 / 25.4))
gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 1, 1], hspace=0.6, wspace=0.5)
ax = fig.add_subplot(gs[:, 0])
order = f.patient.tolist()
vp = ax.violinplot([np.log10(neo[p].area_um2) for p in order], showextrema=False, showmedians=True, widths=0.8)
for b, t in zip(vp["bodies"], f.tertile):
    b.set_facecolor(TC[t]); b.set_alpha(0.55); b.set_edgecolor("none")
vp["cmedians"].set_color("k"); vp["cmedians"].set_linewidth(0.6)
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([p[5:] for p in order], rotation=90, fontsize=5.5)
yt = [10, 20, 50, 100, 200]
ax.set_yticks(np.log10(yt)); ax.set_yticklabels(yt)
ax.set_ylabel("Neoplastic nuclear area (µm²)")
ax.set_xlabel("Patients ordered by tumour mtDNA copy number →")
for t, c in TC.items():
    ax.scatter([], [], c=c, s=12, label=f"mtDNA {t}")
ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=3)
ax.text(-0.12, 1.02, "a", transform=ax.transAxes, fontsize=8, fontweight="bold")
for i, (c, lab) in enumerate([("area_median", "Median area (µm²)"), ("area_CV", "CV of area"),
                             ("between_tile_CV_of_median_area", "Between-region CV"),
                             ("hema_texture_entropy_median", "Texture entropy (bits)")]):
    ax = fig.add_subplot(gs[i // 2, 1 + i % 2])
    ax.scatter(f.mt_z, f[c], c=[TC[t] for t in f.tertile], s=10, lw=0)
    r = expl[(expl.feature == c) & (expl.vs == "mt_z")].iloc[0]
    ax.set_title(f"ρ = {r.rho:.2f} (n = 15)", fontsize=6, loc="left")
    ax.set_xlabel("mtDNA (z)"); ax.set_ylabel(lab)
    ax.text(-0.45, 1.08, "bcde"[i], transform=ax.transAxes, fontsize=8, fontweight="bold")
for ext in ("png", "pdf"):
    fig.savefig(P / f"fig_wp3_pilot.{ext}", dpi=600, bbox_inches="tight")

pd.set_option("display.width", 250)
print(f"large-nucleus cut: {large_cut:.1f} um2")
print(f.round(3).to_string(index=False))
print(expl.round(3).to_string(index=False))
print(rel.round(3).to_string(index=False))
