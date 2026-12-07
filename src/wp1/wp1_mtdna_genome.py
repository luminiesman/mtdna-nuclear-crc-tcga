"""WP1: tumour mtDNA copy number vs nuclear genome (ploidy, WGD, aneuploidy),
proliferation and CRC molecular background, plus a first look at the candidate
nuclear-architecture genes (WP2 preview).

Run: .venv/bin/python -I wp1_mtdna_genome.py <project folder>
Needs: results/master_table_TCGA_CRC.csv (build_master_table.py) and
raw_data/cbioportal_rna/*.csv (fetch_rna_genes.py).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(sys.argv[1])
OUT = ROOT / "results/WP1"
OUT.mkdir(parents=True, exist_ok=True)

m = pd.read_csv(ROOT / "results/master_table_TCGA_CRC.csv")
d = m[m.has_mtDNA_CN & (m.reznik_seq == "WXS")].copy()  # drop the single WGS sample

# mtDNA metrics -------------------------------------------------------------
# main: plate-corrected log10 mtDNA CN per cell (Reznik), z-scored within COAD / READ
d["mt"] = d.mtDNA_log10_corrected_tumour
d["mt_z"] = d.groupby("reznik_study").mt.transform(lambda x: (x - x.mean()) / x.std())
# sensitivity 1: uncorrected (no plate correction) log10 CN, z within study
d["mt_raw_z"] = d.groupby("reznik_study").mtDNA_CN_tumour.transform(
    lambda x: (np.log10(x) - np.log10(x).mean()) / np.log10(x).std())
# sensitivity 2: approximate mtDNA:nuclear-DNA ratio = undo the per-cell ploidy
# correction with ABSOLUTE purity/ploidy (Reznik used ASCAT; R = (p*ploidy + (1-p)*2)/2)
R = (d.purity_ABSOLUTE * d.ploidy_ABSOLUTE + (1 - d.purity_ABSOLUTE) * 2) / 2
d["mt_ratio"] = d.mt - np.log10(R)
d["mt_ratio_z"] = d.groupby("reznik_study").mt_ratio.transform(lambda x: (x - x.mean()) / x.std())

# covariates ------------------------------------------------------------------
rna = pd.read_csv(ROOT / "raw_data/cbioportal_rna/rna_rsem_candidate_genes.csv", index_col=0)
rna = rna[rna.index.str.endswith("-01")]
rna.index = rna.index.str[:12]
lg = np.log2(rna.clip(lower=0) + 1)
lgz = (lg - lg.mean()) / lg.std()
groups = pd.read_csv(ROOT / "raw_data/cbioportal_rna/gene_groups.csv")
prolif_genes = groups[groups.group == "proliferation"].gene.tolist()
d = d.set_index("patient")
d["proliferation"] = lgz[prolif_genes].mean(axis=1).reindex(d.index)
d["MSI_H"] = (d.MSI_status == "MSI-H").astype(float).where(d.MSI_status.notna())
d["TP53_mut"] = d.TP53_mutated.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
d["WGD_i"] = d.WGD.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
st = d.AJCC_PATHOLOGIC_TUMOR_STAGE.fillna("")
d["stage_III_IV"] = np.where(st.str.contains("IV|III"), 1.0, np.where(st.str.contains("STAGE I"), 0.0, np.nan))
d["READ"] = (d.reznik_study == "READ").astype(float)
d.to_csv(OUT / "wp1_analysis_table.csv")

# 1. univariate associations --------------------------------------------------
cont = {"ploidy_ABSOLUTE": "Ploidy (ABSOLUTE)", "ANEUPLOIDY_SCORE": "Aneuploidy score",
        "FRACTION_GENOME_ALTERED": "Fraction genome altered", "proliferation": "Proliferation score",
        "purity_ABSOLUTE": "Tumour purity", "TMB_NONSYNONYMOUS": "Tumour mutational burden",
        "MSI_SCORE_MANTIS": "MSI score (MANTIS)", "AGE": "Age"}
binary = {"WGD_i": "Whole-genome doubling", "MSI_H": "MSI-high", "TP53_mut": "TP53 mutated",
          "stage_III_IV": "Stage III-IV (vs I-II)"}
rows = []
for metric in ["mt_z", "mt_raw_z", "mt_ratio_z"]:
    for cohort, sub in [("all", d), ("MSS", d[d.MSI_H == 0])]:
        for c, lab in cont.items():
            x = sub[[metric, c]].dropna()
            rho, p = stats.spearmanr(x[metric], x[c])
            rows.append(dict(metric=metric, cohort=cohort, variable=lab, test="Spearman", n=len(x), effect=rho, p=p))
        for c, lab in binary.items():
            x = sub[[metric, c]].dropna()
            a, b = x[x[c] == 1][metric], x[x[c] == 0][metric]
            if len(a) < 5 or len(b) < 5:
                continue
            p = stats.mannwhitneyu(a, b).pvalue
            rows.append(dict(metric=metric, cohort=cohort, variable=lab, test="Mann-Whitney (diff of medians, SD units)",
                             n=len(x), effect=a.median() - b.median(), p=p, n_yes=len(a), n_no=len(b)))
uni = pd.DataFrame(rows)
uni["q_BH"] = uni.groupby(["metric", "cohort"]).p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
uni.to_csv(OUT / "wp1_univariate.csv", index=False)

# 2. multivariable model --------------------------------------------------------
mv = d[["mt_z", "WGD_i", "ANEUPLOIDY_SCORE", "proliferation", "purity_ABSOLUTE", "MSI_H", "TP53_mut",
        "stage_III_IV", "READ"]].dropna()
num = ["ANEUPLOIDY_SCORE", "proliferation", "purity_ABSOLUTE"]
mvs = mv.copy()
mvs[num] = (mvs[num] - mvs[num].mean()) / mvs[num].std()
fit = smf.ols("mt_z ~ WGD_i + ANEUPLOIDY_SCORE + proliferation + purity_ABSOLUTE + MSI_H + TP53_mut + stage_III_IV + READ",
              data=mvs).fit(cov_type="HC3")
coef = pd.DataFrame({"beta": fit.params, "ci_low": fit.conf_int()[0], "ci_high": fit.conf_int()[1], "p": fit.pvalues}).drop("Intercept")
coef.to_csv(OUT / "wp1_multivariable.csv")
with open(OUT / "wp1_multivariable_summary.txt", "w") as f:
    f.write(fit.summary().as_text())

# 3. candidate genes (WP2 preview): Spearman + partial (proliferation, purity, ploidy, study, MSI)
genes = groups[groups.group != "proliferation"]
grow = []
for _, gr in genes.iterrows():
    g = gr.gene
    if g not in lg:
        continue
    x = d[["mt_z", "proliferation", "purity_ABSOLUTE", "ploidy_ABSOLUTE", "READ", "MSI_H"]].join(lg[g].rename("expr")).dropna()
    rho, p = stats.spearmanr(x.mt_z, x.expr)
    rk = x.rank()
    cov = rk[["proliferation", "purity_ABSOLUTE", "ploidy_ABSOLUTE", "READ", "MSI_H"]].assign(c=1.0)
    res = lambda y: y - cov @ np.linalg.lstsq(cov, y, rcond=None)[0]
    pr = stats.pearsonr(res(rk.mt_z), res(rk.expr))[0]
    dof = len(rk) - 2 - (cov.shape[1] - 1)  # degrees of freedom reduced by the covariates
    pp = 2 * stats.t.sf(abs(pr) * np.sqrt(dof / (1 - pr * pr)), dof)
    grow.append(dict(group=gr.group, gene=g, n=len(x), rho=rho, p=p, partial_rho=pr, partial_p=pp))
gt = pd.DataFrame(grow)
gt["q_BH"] = multipletests(gt.p, method="fdr_bh")[1]
gt["partial_q_BH"] = multipletests(gt.partial_p, method="fdr_bh")[1]
gt.to_csv(OUT / "wp2_preview_candidate_genes.csv", index=False)

# Figures (Nature style) --------------------------------------------------------
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
BLUE, RED, GREY = "#2b6cb0", "#c0392b", "#7f7f7f"
YL = "mtDNA copy number\n(z-score within COAD/READ)"


def u(metric, var, cohort="all"):
    return uni[(uni.metric == metric) & (uni.variable == var) & (uni.cohort == cohort)].iloc[0]


def fmt_p(p):
    return f"P = {p:.2g}" if p >= 1e-3 else f"P = {p:.1e}"


def scatter(ax, col, var, xl):
    x = d[[col, "mt_z", "MSI_H"]].dropna()
    ax.scatter(x[col], x.mt_z, s=4, c=np.where(x.MSI_H == 1, RED, BLUE), lw=0, alpha=0.75)
    r = u("mt_z", var)
    ax.set_title(f"ρ = {r.effect:.2f}, {fmt_p(r.p)}", fontsize=6, loc="left")
    ax.set_xlabel(xl); ax.set_ylabel(YL)


def box(ax, col, var, labels, colors=(GREY, BLUE)):
    x = d[[col, "mt_z"]].dropna()
    data = [x[x[col] == 0].mt_z, x[x[col] == 1].mt_z]
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5),
                    capprops=dict(lw=0.5))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.35)
    rng = np.random.default_rng(1)
    for i, v in enumerate(data, 1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=3, c="k", lw=0, alpha=0.6)
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"{labels[0]}\n(n={len(data[0])})", f"{labels[1]}\n(n={len(data[1])})"])
    ax.set_title(fmt_p(u("mt_z", var).p), fontsize=6, loc="left"); ax.set_ylabel(YL)


fig, axs = plt.subplots(2, 3, figsize=(183 / 25.4, 110 / 25.4))
box(axs[0, 0], "WGD_i", "Whole-genome doubling", ["No WGD", "WGD"])
scatter(axs[0, 1], "ANEUPLOIDY_SCORE", "Aneuploidy score", "Aneuploidy score (arms altered)")
scatter(axs[0, 2], "ploidy_ABSOLUTE", "Ploidy (ABSOLUTE)", "Tumour ploidy (ABSOLUTE)")
scatter(axs[1, 0], "proliferation", "Proliferation score", "Proliferation score (mean z, 11 genes)")
box(axs[1, 1], "MSI_H", "MSI-high", ["MSS/MSI-L", "MSI-H"], colors=(BLUE, RED))
ax = axs[1, 2]
lab = {"WGD_i": "WGD", "ANEUPLOIDY_SCORE": "Aneuploidy (per SD)", "proliferation": "Proliferation (per SD)",
       "purity_ABSOLUTE": "Purity (per SD)", "MSI_H": "MSI-H", "TP53_mut": "TP53 mutated",
       "stage_III_IV": "Stage III–IV", "READ": "Rectum (vs colon)"}
cf = coef.loc[list(lab)][::-1]
yy = np.arange(len(cf))
ax.errorbar(cf.beta, yy, xerr=[cf.beta - cf.ci_low, cf.ci_high - cf.beta], fmt="o", ms=2.5, color="k", elinewidth=0.6, capsize=0)
ax.axvline(0, color=GREY, lw=0.5, ls="--")
ax.set_yticks(yy); ax.set_yticklabels([lab[i] for i in cf.index])
ax.set_xlabel("Effect on mtDNA CN (SD, 95% CI)")
ax.set_title(f"Multivariable model, n = {int(fit.nobs)}", fontsize=6, loc="left")
for a, letter in zip(axs.flat, "abcdef"):
    a.text(-0.32, 1.08, letter, transform=a.transAxes, fontsize=8, fontweight="bold")
axs[0, 1].scatter([], [], s=6, c=BLUE, label="MSS/MSI-L"); axs[0, 1].scatter([], [], s=6, c=RED, label="MSI-H")
axs[0, 1].legend(frameon=False, fontsize=6, handletextpad=0.2, loc="upper left", bbox_to_anchor=(0.0, 1.02))
fig.tight_layout(w_pad=1.5, h_pad=1.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_wp1_mtdna_vs_nuclear_genome.{ext}", dpi=600)

# gene heatmap-style dot plot
gt2 = gt.copy()
gt2["label"] = gt2.gene
order = gt2.group.unique()
fig, ax = plt.subplots(figsize=(89 / 25.4, 120 / 25.4))
yy = np.arange(len(gt2))[::-1]
for xi, col, qcol in [(0, "rho", "q_BH"), (1, "partial_rho", "partial_q_BH")]:
    sc = ax.scatter(np.full(len(gt2), xi), yy, c=gt2[col], cmap="RdBu_r", vmin=-0.4, vmax=0.4,
                    s=np.where(gt2[qcol] < 0.05, 28, 10), edgecolors=np.where(gt2[qcol] < 0.05, "k", "none"), linewidths=0.4)
ax.set_yticks(yy); ax.set_yticklabels(gt2.label, fontsize=5.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Spearman ρ", "Partial ρ\n(prolif., purity,\nploidy, site, MSI)"])
ax.set_xlim(-0.6, 1.6)
prev = None
for y, g in zip(yy, gt2.group):
    if g != prev:
        ax.text(1.75, y, g.replace("_", " "), fontsize=5.5, va="center", color=GREY)
        if prev is not None:
            ax.axhline(y + 0.5, color=GREY, lw=0.3, ls=":")
    prev = g
cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.35, shrink=0.4)
cb.set_label("Correlation with mtDNA CN", fontsize=6); cb.outline.set_linewidth(0.4)
ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(length=0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_wp2_preview_candidate_genes.{ext}", dpi=600)

pd.set_option("display.width", 200)
print(uni[uni.metric == "mt_z"].round(4).to_string(index=False))
print(uni[(uni.metric != "mt_z") & (uni.cohort == "all")][["metric", "variable", "n", "effect", "p"]].round(4).to_string(index=False))
print(coef.round(3).to_string())
print(gt.sort_values("p").round(4).head(20).to_string(index=False))
