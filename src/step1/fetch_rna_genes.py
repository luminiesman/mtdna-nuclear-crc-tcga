"""Fetch RNA-seq (RSEM, cBioPortal PanCancer Atlas CRC) for the candidate genes.
Run: .venv/bin/python -I fetch_rna_genes.py <project folder>"""
import json, sys
from pathlib import Path
import pandas as pd, requests

ROOT = Path(sys.argv[1]); OUT = ROOT / "raw_data/cbioportal_rna"
API = "https://www.cbioportal.org/api"
GENES = {
 "proliferation": ["MKI67", "PCNA", "TOP2A", "CCNB1", "CDK1", "MCM2", "BUB1", "AURKA", "CCNA2", "CDC20", "TYMS"],
 "nuclear_lamina": ["LMNA", "LMNB1", "LMNB2", "EMD", "LBR"],
 "LINC": ["SUN1", "SUN2", "SYNE1", "SYNE2", "SYNE3"],
 "nuclear_envelope": ["BANF1", "TMPO", "LEMD2"],
 "chromatin_remodelling": ["SMARCA4", "SMARCA2", "ARID1A", "CHD4"],
 "heterochromatin": ["CBX1", "CBX3", "CBX5", "SUV39H1", "SUV39H2"],
 "histone_modification": ["EZH2", "SETDB1", "HDAC1", "HDAC2", "SIRT1"],
 "DNA_methylation": ["DNMT1", "DNMT3A", "DNMT3B", "TET1", "TET2"],
 "cell_cycle_control": ["CDKN1A"],
 "mtDNA_maintenance": ["TFAM", "POLG", "POLG2", "TWNK", "SSBP1", "TOP1MT", "PPARGC1A"],
}
sym = sorted({g for v in GENES.values() for g in v})
g = requests.post(f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", json=sym, timeout=60).json()
ent = {x["entrezGeneId"]: x["hugoGeneSymbol"] for x in g}
missing = set(sym) - set(ent.values())
r = requests.post(f"{API}/molecular-profiles/coadread_tcga_pan_can_atlas_2018_rna_seq_v2_mrna/molecular-data/fetch",
                  json={"entrezGeneIds": list(ent), "sampleListId": "coadread_tcga_pan_can_atlas_2018_rna_seq_v2_mrna"},
                  timeout=300).json()
d = pd.DataFrame(r)
d["gene"] = d.entrezGeneId.map(ent)
w = d.pivot(index="sampleId", columns="gene", values="value")
w.to_csv(OUT / "rna_rsem_candidate_genes.csv")
pd.DataFrame([(k, x) for k, v in GENES.items() for x in v], columns=["group", "gene"]).to_csv(OUT / "gene_groups.csv", index=False)
print(w.shape, "missing:", missing)
