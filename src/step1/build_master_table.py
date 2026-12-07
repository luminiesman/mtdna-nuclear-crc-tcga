"""Step 1: build the patient-level master table for TCGA colorectal cancer and
count how many patients have each combination of data types.

Run:  .venv/bin/python -I build_master_table.py <project folder>
Inputs are the files downloaded into raw_data/ (see docs/DATA.md).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(sys.argv[1])
RAW, OUT = ROOT / "raw_data", ROOT / "results"
OUT.mkdir(exist_ok=True)
STUDY = "coadread_tcga_pan_can_atlas_2018"


def pid(s):
    """TCGA barcode -> 12-character patient ID."""
    return s.str[:12]


# 1. mtDNA copy number, Reznik et al. 2016 eLife (Supplementary file 1)
rz = pd.read_csv(RAW / "reznik2016/Supplementary_file_1.csv")
rz = rz[rz.Study.isin(["COAD", "READ"])].copy()
rz["patient"] = "TCGA-" + rz["Sample ID"]
rz = rz[rz["Tumor MTDNA Copy Number"].notna()]
rz = rz.rename(columns={
    "Study": "reznik_study", "Data Type": "reznik_seq", "Log2 Fold Change": "mtDNA_log2FC_tumour_vs_normal",
    "Tumor MTDNA Copy Number": "mtDNA_CN_tumour", "Normal MTDNA Copy Number": "mtDNA_CN_normal",
    "Log10 Corrected Tumor": "mtDNA_log10_corrected_tumour", "Log10 Corrected Normal": "mtDNA_log10_corrected_normal"})
rz = rz[["patient", "reznik_study", "reznik_seq", "mtDNA_CN_tumour", "mtDNA_CN_normal",
         "mtDNA_log10_corrected_tumour", "mtDNA_log10_corrected_normal", "mtDNA_log2FC_tumour_vs_normal"]]
n_dup = rz.patient.duplicated().sum()
rz = rz.drop_duplicates("patient")

# 2. cBioPortal PanCancer Atlas: sample lists + clinical data
def ids(name):
    return set(pid(pd.Series(json.load(open(RAW / f"cbioportal/list_{name}.json"))["sampleIds"])))

all_pat = ids("all")
rna, cna, mut, meth = ids("rna_seq_v2_mrna"), ids("cna"), ids("sequenced"), ids("methylation_hm450")

cs = pd.DataFrame(json.load(open(RAW / "cbioportal/clinical_sample.json")))
cs = cs[cs.sampleId.str.endswith("-01")]  # primary tumour
cs = cs.pivot(index="patientId", columns="clinicalAttributeId", values="value")
cp = pd.DataFrame(json.load(open(RAW / "cbioportal/clinical_patient.json")))
cp = cp.pivot(index="patientId", columns="clinicalAttributeId", values="value")
clin = cs[["CANCER_TYPE_ACRONYM" if "CANCER_TYPE_ACRONYM" in cs else "ONCOTREE_CODE",
           "ANEUPLOIDY_SCORE", "FRACTION_GENOME_ALTERED", "MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE",
           "TMB_NONSYNONYMOUS"]].join(
    cp[["CANCER_TYPE_ACRONYM", "SUBTYPE", "AJCC_PATHOLOGIC_TUMOR_STAGE", "AGE", "SEX",
        "OS_MONTHS", "OS_STATUS", "DSS_MONTHS", "DSS_STATUS", "PFS_MONTHS", "PFS_STATUS"]], how="outer")
clin = clin.loc[:, ~clin.columns.duplicated()]
for c in ["ANEUPLOIDY_SCORE", "FRACTION_GENOME_ALTERED", "MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE",
          "TMB_NONSYNONYMOUS", "AGE", "OS_MONTHS", "DSS_MONTHS", "PFS_MONTHS"]:
    clin[c] = pd.to_numeric(clin[c], errors="coerce")
# MANTIS > 0.4 = MSI-high (Bonneville et al. 2017)
clin["MSI_status"] = pd.cut(clin.MSI_SCORE_MANTIS, [-1, 0.4, 10], labels=["MSS/MSI-L", "MSI-H"])
clin.index.name = "patient"

# 3. ABSOLUTE purity / ploidy / genome doublings (PanCanAtlas)
ab = pd.read_csv(RAW / "absolute/abs_purity_ploidy.txt", sep="\t")
ab = ab[ab.array.str.endswith("-01") & (ab["call status"] == "called")].copy()
ab["patient"] = pid(ab.array)
ab = ab[ab.patient.isin(all_pat)].drop_duplicates("patient")
ab = ab.rename(columns={"purity": "purity_ABSOLUTE", "ploidy": "ploidy_ABSOLUTE",
                        "Genome doublings": "genome_doublings"})
ab["WGD"] = ab.genome_doublings >= 1
ab = ab.set_index("patient")[["purity_ABSOLUTE", "ploidy_ABSOLUTE", "genome_doublings", "WGD"]]

# 4. TP53 mutation status (mutation calls for sequenced samples)
mf = RAW / "cbioportal/tp53_mutations.json"
tp53 = pd.DataFrame(json.load(open(mf)))
tp53_mut = set(pid(tp53[tp53.sampleId.str.endswith("-01")].sampleId))

# 5. H&E slides on GDC (FFPE diagnostic slides are the ones usable for nuclear morphometry)
gs = pd.read_csv(RAW / "gdc_slides/gdc_slide_files.tsv", sep="\t")
gs = gs[gs["cases.0.samples.0.sample_type"] == "Primary Tumor"]
dx = gs[gs.experimental_strategy == "Diagnostic Slide"]
frozen = gs[gs.experimental_strategy == "Tissue Slide"]
dx_n = dx.groupby("cases.0.submitter_id").size()

# 6. Pan-Cancer-Nuclei-Seg (IDC) patients
seg = pd.read_csv(RAW / "nuclei_seg/pcns_coadread_patients.csv")
seg_pat = set(seg.PatientID)

# Master table: one row per TCGA CRC patient
everyone = sorted(all_pat | set(rz.patient) | set(dx_n.index) | seg_pat)
m = pd.DataFrame(index=pd.Index(everyone, name="patient"))
m["has_mtDNA_CN"] = m.index.isin(rz.patient)
m["has_RNAseq"] = m.index.isin(rna)
m["has_CNA"] = m.index.isin(cna)
m["has_ploidy_WGD"] = m.index.isin(ab.index)
m["has_mutations"] = m.index.isin(mut)
m["has_methylation"] = m.index.isin(meth)
m["has_DX_slide"] = m.index.isin(dx_n.index)
m["n_DX_slides"] = dx_n.reindex(m.index).fillna(0).astype(int)
m["has_frozen_slide"] = m.index.isin(set(frozen["cases.0.submitter_id"]))
m["has_nuclei_seg"] = m.index.isin(seg_pat)
m["TP53_mutated"] = pd.Series(m.index.isin(tp53_mut), index=m.index).where(m.has_mutations)
m = m.join(rz.set_index("patient")).join(ab).join(clin)
m.to_csv(OUT / "master_table_TCGA_CRC.csv")

# Overlap counts
combos = {
    "All TCGA CRC patients (cBioPortal + slides)": pd.Series(True, index=m.index),
    "mtDNA CN (Reznik 2016)": m.has_mtDNA_CN,
    "RNA-seq": m.has_RNAseq,
    "Aneuploidy / CNA": m.has_CNA,
    "Ploidy + WGD (ABSOLUTE)": m.has_ploidy_WGD,
    "H&E diagnostic slide (GDC)": m.has_DX_slide,
    "Segmented nuclei (Pan-Cancer-Nuclei-Seg)": m.has_nuclei_seg,
    "mtDNA + RNA-seq": m.has_mtDNA_CN & m.has_RNAseq,
    "mtDNA + ploidy/WGD": m.has_mtDNA_CN & m.has_ploidy_WGD,
    "mtDNA + RNA-seq + ploidy/WGD  (WP1-2)": m.has_mtDNA_CN & m.has_RNAseq & m.has_ploidy_WGD,
    "mtDNA + H&E slide": m.has_mtDNA_CN & m.has_DX_slide,
    "mtDNA + segmented nuclei  (WP3)": m.has_mtDNA_CN & m.has_nuclei_seg,
    "mtDNA + RNA + ploidy + segmented nuclei  (all)": m.has_mtDNA_CN & m.has_RNAseq & m.has_ploidy_WGD & m.has_nuclei_seg,
}
counts = pd.DataFrame({"combination": list(combos), "n_patients": [int(v.sum()) for v in combos.values()]})
full = m[combos["mtDNA + RNA + ploidy + segmented nuclei  (all)"]]
counts.to_csv(OUT / "overlap_counts.csv", index=False)

# Breakdown of the fully matched cohort (and the mtDNA cohort) by key clinical groups
def breakdown(df, label):
    rows = []
    for col in ["CANCER_TYPE_ACRONYM", "MSI_status", "WGD", "TP53_mutated", "AJCC_PATHOLOGIC_TUMOR_STAGE"]:
        for k, v in df[col].astype("string").fillna("NA").value_counts().items():
            rows.append({"cohort": label, "variable": col, "level": k, "n": v})
    return rows

bd = pd.DataFrame(breakdown(m[m.has_mtDNA_CN], "mtDNA CN cohort") + breakdown(full, "fully matched cohort"))
bd.to_csv(OUT / "cohort_breakdown.csv", index=False)

# Figure: horizontal bars, Nature-ish style
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5})
fig, ax = plt.subplots(figsize=(183 / 25.4, 3.2))
y = range(len(counts))[::-1]
col = ["#9e9e9e"] * 7 + ["#2b6cb0"] * 5 + ["#c0392b"]
ax.barh(list(y), counts.n_patients, color=col, height=0.7)
for yi, n in zip(y, counts.n_patients):
    ax.text(n + 5, yi, str(n), va="center", fontsize=6)
ax.set_yticks(list(y)); ax.set_yticklabels(counts.combination)
ax.axhline(5.5, color="k", lw=0.4, ls=":")
ax.set_xlabel("Patients (TCGA COAD + READ)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"overlap_counts.{ext}", dpi=600)

print(f"Reznik duplicate patients dropped: {n_dup}")
print(counts.to_string(index=False))
print(bd[bd.cohort == "fully matched cohort"].to_string(index=False))
