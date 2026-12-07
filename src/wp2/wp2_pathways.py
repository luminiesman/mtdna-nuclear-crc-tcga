"""WP2: nuclear-architecture / chromatin transcriptional programmes vs tumour mtDNA copy number.

A) Targeted: ssGSEA scores for pre-specified gene sets (nuclear envelope, lamina, chromatin
   remodelling, heterochromatin, chromosome segregation, DNA repair, E2F, G2/M; OXPHOS and
   mitochondrial translation/mtDNA maintenance as positive controls), correlated with mtDNA
   raw and adjusted for proliferation, purity, ploidy, tumour site and MSI; also MSS only.
B) Unbiased: every gene's partial correlation with mtDNA (same adjustment), then preranked GSEA
   on Hallmark and GO Biological Process sets.

Run: .venv/bin/python -I wp2_pathways.py <project folder>
Needs: results/WP1/wp1_analysis_table.csv, raw_data/pancan_rna/*.tsv, raw_data/msigdb/*.gmt
"""
import sys
from pathlib import Path

import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(sys.argv[1])
OUT = ROOT / "results/WP2"
OUT.mkdir(parents=True, exist_ok=True)
MS = ROOT / "raw_data/msigdb"

TARGET = {  # label: (gene set, category)
    "Nuclear envelope (GO CC)": ("GOCC_NUCLEAR_ENVELOPE", "Nuclear envelope"),
    "Nuclear lamina (GO CC)": ("GOCC_NUCLEAR_LAMINA", "Nuclear envelope"),
    "Nuclear envelope organisation": ("GOBP_NUCLEAR_ENVELOPE_ORGANIZATION", "Nuclear envelope"),
    "Nuclear membrane organisation": ("GOBP_NUCLEAR_MEMBRANE_ORGANIZATION", "Nuclear envelope"),
    "Nucleus organisation": ("GOBP_NUCLEUS_ORGANIZATION", "Nuclear envelope"),
    "Nuclear pore organisation": ("GOBP_NUCLEAR_PORE_ORGANIZATION", "Nuclear envelope"),
    "Chromatin remodelling": ("GOBP_CHROMATIN_REMODELING", "Chromatin"),
    "Heterochromatin formation": ("GOBP_HETEROCHROMATIN_FORMATION", "Chromatin"),
    "Heterochromatin (GO CC)": ("GOCC_HETEROCHROMATIN", "Chromatin"),
    "DNA-methylation-dependent heterochromatin": ("GOBP_DNA_METHYLATION_DEPENDENT_HETEROCHROMATIN_FORMATION", "Chromatin"),
    "Chromosome segregation": ("GOBP_CHROMOSOME_SEGREGATION", "Genome maintenance"),
    "DNA repair (GO)": ("GOBP_DNA_REPAIR", "Genome maintenance"),
    "DNA repair (Hallmark)": ("HALLMARK_DNA_REPAIR", "Genome maintenance"),
    "E2F targets": ("HALLMARK_E2F_TARGETS", "Cell cycle"),
    "G2/M checkpoint": ("HALLMARK_G2M_CHECKPOINT", "Cell cycle"),
    "Mitotic spindle": ("HALLMARK_MITOTIC_SPINDLE", "Cell cycle"),
    "Oxidative phosphorylation": ("HALLMARK_OXIDATIVE_PHOSPHORYLATION", "Mitochondria (control)"),
    "Mitochondrial translation": ("GOBP_MITOCHONDRIAL_TRANSLATION", "Mitochondria (control)"),
    "mtDNA metabolic process": ("GOBP_MITOCHONDRIAL_DNA_METABOLIC_PROCESS", "Mitochondria (control)"),
}
ADJ = ["proliferation", "purity_ABSOLUTE", "ploidy_ABSOLUTE", "READ", "MSI_H"]


def read_gmt(*files):
    sets = {}
    for f in files:
        for line in open(MS / f):
            p = line.rstrip("\n").split("\t")
            sets[p[0]] = [g for g in p[2:] if g]
    return sets


def partial_spearman(df, x, y, covs):
    """Rank-based partial correlation of x and y given covs (Pearson on residualised ranks)."""
    rk = df[[x, y] + covs].rank()
    C = np.column_stack([rk[covs].to_numpy(), np.ones(len(rk))])
    res = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    r = stats.pearsonr(res(rk[x].to_numpy()), res(rk[y].to_numpy()))[0]
    dof = len(rk) - 2 - len(covs)  # degrees of freedom reduced by the covariates
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r * r)), dof)


# ---------------- data ----------------
d = pd.read_csv(ROOT / "results/WP1/wp1_analysis_table.csv", index_col="patient")
rna_file = ROOT / "raw_data/pancan_rna/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"
header = pd.read_csv(rna_file, sep="\t", nrows=0).columns
cols = [c for c in header[1:] if c[:12] in d.index and c[13:15] == "01"]
cols = sorted(cols)
cols = [c for i, c in enumerate(cols) if c[:12] not in {x[:12] for x in cols[:i]}]  # one aliquot per patient
rna = pd.read_csv(rna_file, sep="\t", usecols=[header[0]] + cols, index_col=0)
rna.columns = [c[:12] for c in rna.columns]
rna.index = rna.index.str.split("|").str[0]
rna = rna[(rna.index != "?") & ~rna.index.duplicated()]
lg = np.log2(rna.clip(lower=0) + 1)
lg = lg[(lg.mean(axis=1) >= 1) & (lg.notna().all(axis=1))]   # drop unexpressed / missing genes
d = d.loc[d.index.intersection(lg.columns)].copy()
lg = lg[d.index]
print(f"RNA: {lg.shape[0]} genes x {lg.shape[1]} tumours with mtDNA")

gsets = read_gmt("h.all.v2024.1.Hs.symbols.gmt", "c5.go.v2024.1.Hs.symbols.gmt")

# ---------------- A) targeted ssGSEA ----------------
tsets = {lab: gsets[gs] for lab, (gs, _) in TARGET.items() if gs in gsets}
ss = gp.ssgsea(data=lg, gene_sets=tsets, sample_norm_method="rank", min_size=5, max_size=1000,
               outdir=None, threads=8, verbose=False)
scores = ss.res2d.pivot(index="Name", columns="Term", values="NES").astype(float)
scores.to_csv(OUT / "ssgsea_scores_targeted.csv")
dd = d.join(scores)
rows = []
for lab in scores.columns:
    cat = TARGET[lab][1]
    n_genes = len([g for g in tsets[lab] if g in lg.index])
    x = dd[["mt_z", lab] + ADJ].dropna()
    rho, p = stats.spearmanr(x.mt_z, x[lab])
    covs = [c for c in ADJ if not (cat == "Cell cycle" and c == "proliferation")]
    pr, pp = partial_spearman(x, "mt_z", lab, covs)
    xm = x[x.MSI_H == 0]
    prm, ppm = partial_spearman(xm, "mt_z", lab, [c for c in covs if c != "MSI_H"])
    rows.append(dict(pathway=lab, gene_set=TARGET[lab][0], category=cat, n_genes=n_genes, n=len(x),
                     rho=rho, p=p, partial_rho=pr, partial_p=pp, MSS_partial_rho=prm, MSS_partial_p=ppm,
                     n_MSS=len(xm), adjusted_for=", ".join(covs)))
tg = pd.DataFrame(rows)
tg = tg.set_index("pathway").loc[[k for k in TARGET if k in set(tg.pathway)]].reset_index()
for p, q in [("p", "q_BH"), ("partial_p", "partial_q"), ("MSS_partial_p", "MSS_partial_q")]:
    tg[q] = multipletests(tg[p], method="fdr_bh")[1]
tg.to_csv(OUT / "wp2_targeted_pathways.csv", index=False)

# ---------------- B) transcriptome-wide partial correlation + preranked GSEA ----------------
x = d[["mt_z"] + ADJ].dropna()
L = lg[x.index]
rk_g = L.rank(axis=1).to_numpy().T                      # tumours x genes
C = np.column_stack([x[ADJ].rank().to_numpy(), np.ones(len(x))])
H = C @ np.linalg.pinv(C)
rg = rk_g - H @ rk_g
rm = (x.mt_z.rank().to_numpy()) - H @ x.mt_z.rank().to_numpy()
r = (rg * rm[:, None]).sum(0) / np.sqrt((rg ** 2).sum(0) * (rm ** 2).sum())
dfree = len(x) - C.shape[1] - 1
tstat = r * np.sqrt(dfree / (1 - r ** 2))
pg = 2 * stats.t.sf(np.abs(tstat), dfree)
genes = pd.DataFrame({"gene": L.index, "partial_rho": r, "p": pg})
genes["q_BH"] = multipletests(genes.p, method="fdr_bh")[1]
genes = genes.sort_values("partial_rho", ascending=False)
genes.to_csv(OUT / "wp2_gene_partial_correlations.csv", index=False)
print(f"genes with q<0.05: {(genes.q_BH < 0.05).sum()} (up {((genes.q_BH < 0.05) & (genes.partial_rho > 0)).sum()})")

rnk = genes.set_index("gene").partial_rho
pre = {}
for name, files in [("hallmark", ["h.all.v2024.1.Hs.symbols.gmt"]), ("GO_BP", ["c5.go.v2024.1.Hs.symbols.gmt"])]:
    gs = read_gmt(*files)
    if name == "GO_BP":
        gs = {k: v for k, v in gs.items() if k.startswith("GOBP_")}
    res = gp.prerank(rnk=rnk, gene_sets=gs, min_size=15, max_size=500, permutation_num=2000,
                     seed=7, threads=8, outdir=None, verbose=False).res2d
    res = res[["Term", "NES", "NOM p-val", "FDR q-val", "Lead_genes"]].copy()
    res[["NES", "NOM p-val", "FDR q-val"]] = res[["NES", "NOM p-val", "FDR q-val"]].astype(float)
    res = res.sort_values("NES", ascending=False)
    res.to_csv(OUT / f"wp2_prerank_{name}.csv", index=False)
    pre[name] = res

# nuclear/chromatin GO BP terms in the unbiased ranking
kw = "NUCLEAR_ENVELOPE|NUCLEAR_MEMBRANE|NUCLEAR_LAMINA|LAMIN_FILAMENT|HETEROCHROMATIN|CHROMATIN_REMODEL|NUCLEUS_ORGANIZATION|CHROMOSOME_SEGREGATION|DNA_METHYLATION|NUCLEAR_PORE"
nuc = pre["GO_BP"][pre["GO_BP"].Term.str.contains(kw)]
nuc.to_csv(OUT / "wp2_prerank_GO_BP_nuclear_terms.csv", index=False)

# ---------------- figures ----------------
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
GREY = "#7f7f7f"
fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
gsp = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.9)

ax = fig.add_subplot(gsp[0])
t = tg.iloc[::-1].reset_index(drop=True)
y = np.arange(len(t))
for col, off, c, lab in [("rho", 0.18, "#bdbdbd", "Unadjusted"), ("partial_rho", 0, "#2b6cb0", "Adjusted"),
                         ("MSS_partial_rho", -0.18, "#c0392b", "Adjusted, MSS only")]:
    qcol = {"rho": "q_BH", "partial_rho": "partial_q", "MSS_partial_rho": "MSS_partial_q"}[col]
    ax.scatter(t[col], y + off, s=np.where(t[qcol] < 0.05, 16, 6), c=c, edgecolors=np.where(t[qcol] < 0.05, "k", "none"),
               linewidths=0.4, label=lab, zorder=3)
ax.axvline(0, color=GREY, lw=0.5, ls="--")
ax.set_yticks(y); ax.set_yticklabels(t.pathway)
prev = None
for yi, cat in zip(y, t.category):
    if prev is not None and cat != prev:
        ax.axhline(yi - 0.5, color=GREY, lw=0.3, ls=":")
    prev = cat
ax.set_xlabel("Correlation with mtDNA copy number (ρ)")
ax.legend(frameon=False, fontsize=5.5, loc="lower left", bbox_to_anchor=(-0.75, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.8)
ax.text(-0.95, 1.02, "a", transform=ax.transAxes, fontsize=8, fontweight="bold")

ax = fig.add_subplot(gsp[1])
h = pre["hallmark"]
top = pd.concat([h.head(8), h.tail(8)]).drop_duplicates("Term").sort_values("NES")
yy = np.arange(len(top))
from matplotlib.colors import to_rgba
ax.barh(yy, top.NES, height=0.7,
        color=[to_rgba("#c0392b" if n > 0 else "#2b6cb0", 1.0 if q < 0.05 else 0.35)
               for n, q in zip(top.NES, top["FDR q-val"])])
ax.set_yticks(yy); ax.set_yticklabels(top.Term.str.replace("HALLMARK_", "").str.replace("_", " ").str.capitalize())
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("NES (genes ranked by adjusted\ncorrelation with mtDNA)")
ax.text(-1.05, 1.02, "b", transform=ax.transAxes, fontsize=8, fontweight="bold")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_wp2_pathways.{ext}", dpi=600, bbox_inches="tight")

pd.set_option("display.width", 250)
print(tg[["pathway", "n_genes", "rho", "q_BH", "partial_rho", "partial_q", "MSS_partial_rho", "MSS_partial_q"]].round(3).to_string(index=False))
for k, v in pre.items():
    print("==", k); print(v.head(12)[["Term", "NES", "FDR q-val"]].round(3).to_string(index=False))
    print(v.tail(12)[["Term", "NES", "FDR q-val"]].round(3).to_string(index=False))
print("== nuclear GO BP terms"); print(nuc[["Term", "NES", "FDR q-val"]].round(3).to_string(index=False))
print(genes.head(15).round(4).to_string(index=False)); print(genes.tail(15).round(4).to_string(index=False))
