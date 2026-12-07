"""Assemble figures for the PI report (cohort figure redrawn with H&E-slide eligibility; others copied/cropped)."""
import shutil, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
R = Path(sys.argv[1]); res = R / "results"; F = R / "report/Figures"
F.mkdir(parents=True, exist_ok=True)
m = pd.read_csv(res / "master_table_TCGA_CRC.csv")
mt = m.has_mtDNA_CN & (m.reznik_seq != "WGS")
rows = [("All TCGA colorectal cancer patients", len(m), "#9e9e9e"),
        ("RNA-seq", m.has_RNAseq.sum(), "#9e9e9e"), ("Ploidy / genome doubling", m.has_ploidy_WGD.sum(), "#9e9e9e"),
        ("Diagnostic H&E slide", m.has_DX_slide.sum(), "#9e9e9e"),
        ("Tumour mtDNA copy number", mt.sum(), "#2b6cb0"),
        ("mtDNA + RNA-seq + ploidy (WP1, WP2)", (mt & m.has_RNAseq & m.has_ploidy_WGD).sum(), "#2b6cb0"),
        ("mtDNA + H&E slide (WP3)", (mt & m.has_DX_slide).sum(), "#2b6cb0"),
        ("All data types", (mt & m.has_RNAseq & m.has_ploidy_WGD & m.has_DX_slide).sum(), "#c0392b")]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5})
fig, ax = plt.subplots(figsize=(120 / 25.4, 55 / 25.4))
for i, (l, n, c) in enumerate(rows):
    ax.barh(i, n, color=c, height=0.7); ax.text(n + 6, i, str(n), va="center", fontsize=6.5)
ax.axhline(3.5, color="k", lw=0.4, ls=":")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlabel("Patients (TCGA colon + rectum)"); ax.set_xlim(0, 700)
fig.savefig(F / "Fig1_cohort.png", dpi=600, bbox_inches="tight"); fig.savefig(F / "Fig1_cohort.pdf", bbox_inches="tight")
print([(r[0], int(r[1])) for r in rows])
cp = [(res / "WP1/fig_wp1_mtdna_vs_nuclear_genome", "Fig2_WP1_mtDNA_vs_nuclear_genome"),
      (res / "WP1/fig_wp2_preview_candidate_genes", "Fig3_WP1_candidate_genes"),
      (res / "WP2/fig_wp2_pathways", "Fig4_WP2_pathways"),
      (res / "WP3_pilot/tissue_maps_v2/TCGA-AH-6903", "Fig5_WP3_tissue_map_example"),
      (res / "WP3_pilot/fig_wp3_pilot", "Fig7_WP3_pilot_results")]
for s, d in cp:
    for ext in ("png", "pdf"):
        shutil.copy(f"{s}.{ext}", F / f"{d}.{ext}")
im = Image.open(res / "WP3_pilot/qc_overlays/review_pages/TCGA-F5-6813.png")
w, h = im.size
im.crop((0, int(0.045 * h), w, int(0.50 * h))).save(F / "Fig6_WP3_nucleus_segmentation_example.png")
