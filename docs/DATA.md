# Input data

Everything here is open access; no dbGaP authorisation is needed. Place the files under `<project>/raw_data/` using the paths shown.

| Path under `raw_data/` | Content | Source | Citation |
|---|---|---|---|
| `reznik2016/Supplementary_file_1.csv` | mtDNA copy number per TCGA sample, purity/ploidy corrected and plate corrected (column "Log10 Corrected Tumor") | Supplementary file 1 of the paper (eLife), saved as CSV | Reznik E. et al. 2016, *eLife* 5:e10769 |
| `absolute/abs_purity_ploidy.txt` | ABSOLUTE purity, ploidy, genome doublings | GDC PanCanAtlas publication page: `TCGA_mastercalls.abs_tables_JSedit.fixed.txt` | Carter S.L. et al. 2012, *Nat Biotechnol*; TCGA PanCanAtlas |
| `cbioportal/*.json` | Sample lists, clinical patient/sample attributes (aneuploidy score, fraction genome altered, MANTIS MSI score, stage, survival), TP53 mutations | cBioPortal REST API, study `coadread_tcga_pan_can_atlas_2018` | Taylor A.M. et al. 2018, *Cancer Cell*; Bonneville R. et al. 2017, *JCO Precis Oncol* |
| `cbioportal_rna/` | RSEM expression for candidate genes | Written by `src/step1/fetch_rna_genes.py` | as above |
| `pancan_rna/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv` | Batch-corrected PanCanAtlas RNA-seq | GDC PanCanAtlas publication page | Hoadley K.A. et al. 2018, *Cell* |
| `msigdb/h.all.v2024.1.Hs.symbols.gmt`, `c5.go.v2024.1.Hs.symbols.gmt`, `c2.cp.reactome.v2024.1.Hs.symbols.gmt` | Gene sets | MSigDB v2024.1 (free registration) | Liberzon A. et al. 2015, *Cell Syst*; Subramanian A. et al. 2005, *PNAS* |
| `gdc_slides/gdc_slide_files.tsv` | Index of COAD/READ slide images (`file_id`, `file_name`, `experimental_strategy`) | GDC files endpoint, filtered to projects TCGA-COAD/READ and data type "Slide Image" | TCGA Research Network |
| `gdc_slides/pilot_svs/*.svs` | Diagnostic (FFPE, `DX`) H&E whole-slide images of the 15 pilot patients in `config/pilot_patients.csv` | GDC data endpoint or `gdc-client download <file_id>` | TCGA Research Network |
| `nuclei_seg/` (optional) | Pan-Cancer-Nuclei-Seg-DICOM manifests and pilot annotations; used only by the superseded scripts | NCI Imaging Data Commons (`idc-index`); Zenodo record 14009675 | Hou L. et al. 2020, *Sci Data* |
| `rath2024/pnas.2402291121.sd01.xlsx` (WP4, planned) | mtDNA copy number of CCLE cell lines | Dataset S1 of the paper | Rath S.P. et al. 2024, *PNAS* |

## Pretrained models

Both are downloaded automatically by TIAToolbox on first use.

- Tissue classifier: `resnet18-kather100k`, trained on NCT-CRC-HE-100K. Kather J.N. et al. 2019, *PLoS Med*.
- Nucleus segmentation and typing: `hovernet_fast-pannuke`. Graham S. et al. 2019, *Med Image Anal*; Gamper J. et al. 2020, PanNuke.
- Toolbox: Pocock J. et al. 2022, *Commun Med*.

## Notes

- The diagnostic slides total about 140 GB for the full cohort. The WP3 scripts process slides one at a time, so slides can be deleted after processing.
- Reznik et al. provide mtDNA CN for only part of TCGA CRC: 238 patients after excluding the whole-genome-sequenced sample. Extending it would require the controlled-access BAM files.
