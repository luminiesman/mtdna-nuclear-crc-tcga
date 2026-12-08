# Mitochondrial DNA copy number and nuclear genome architecture in colorectal cancer (TCGA)

Analysis code for a bachelor's thesis project. It asks whether the amount of mitochondrial DNA (mtDNA) in a colorectal tumour is linked to the state of its nuclear genome. The three angles are:

- **WP1, genome:** ploidy, whole-genome doubling, aneuploidy, microsatellite instability.
- **WP2, gene expression:** nuclear-lamina, chromatin and other pathways.
- **WP3, histology:** nuclear size and shape in tumour cells on H&E slides.

All inputs are open-access TCGA data and published supplementary tables. This repository holds code only: no data, no results.

## Analysis outline

| Step | What it does | Main methods |
|---|---|---|
| Step 1 | Patient-level master table for TCGA COAD/READ (631 patients), data-type overlap | mtDNA CN from Reznik et al. 2016; ABSOLUTE purity/ploidy; cBioPortal clinical, MSI (MANTIS) and TP53 |
| WP1 | mtDNA CN vs ploidy, WGD, aneuploidy, fraction genome altered, MSI, proliferation genes | Spearman, Mann–Whitney, multivariable OLS with HC3 errors, partial rank correlation, BH-FDR |
| WP2 | mtDNA CN vs pathway activity | Genome-wide partial correlations; ssGSEA of targeted gene sets; preranked GSEA (Hallmark, GO BP); MSS-only sensitivity analysis |
| WP3 (pilot, n = 15) | Tumour-nucleus morphometry from diagnostic H&E slides | Tissue classification (Kather 2019 ResNet-18, TIAToolbox), pen/ink/blur QC, HoVer-Net (PanNuke) segmentation and typing of 300 random clean tumour tiles per slide, per-patient size/shape/heterogeneity features, split-half reliability |

mtDNA copy number is z-scored within colon and rectum separately, because the published values are on different scales for the two tumour types. The one whole-genome-sequenced sample is excluded.

## Repository layout

```
src/step1/   build_master_table.py, fetch_rna_genes.py
src/wp1/     wp1_mtdna_genome.py
src/wp2/     wp2_pathways.py
src/wp3/     tissue classification, HoVer-Net features, QC figures, pilot summary
src/report/  report_figures.py (assembles summary figures)
config/      pilot_patients.csv (the 15 WP3 pilot patients, chosen by mtDNA tertile)
docs/        DATA.md (how to obtain every input), METHODS.md (pipeline details and QC)
```

Every script takes the project folder as its only argument. It reads from `<project>/raw_data/` and writes to `<project>/results/`.

## Running

Two Python environments are used: a light one for statistics and a GPU one for whole-slide images.

```bash
python -m venv .venv    && .venv/bin/pip install -r requirements.txt
python -m venv .venv-dl && .venv-dl/bin/pip install -r requirements-dl.txt   # needs CUDA PyTorch + OpenSlide

P=/path/to/project      # contains raw_data/ as described in docs/DATA.md

.venv/bin/python src/step1/build_master_table.py $P
.venv/bin/python src/step1/fetch_rna_genes.py    $P
.venv/bin/python src/wp1/wp1_mtdna_genome.py     $P
.venv/bin/python src/wp2/wp2_pathways.py         $P

mkdir -p $P/results/WP3_pilot && cp config/pilot_patients.csv $P/results/WP3_pilot/
.venv-dl/bin/python src/wp3/wp3_tissue_classify.py      $P
.venv-dl/bin/python src/wp3/wp3_hovernet_features.py    $P
.venv/bin/python    src/wp3/wp3_pilot_summary.py        $P
.venv/bin/python    src/wp3/wp3_between_region_check.py $P
.venv-dl/bin/python src/wp3/wp3_tissue_map_figures.py   $P   # QC figures
.venv-dl/bin/python src/wp3/wp3_review_pages.py         $P   # segmentation review pages
```

`wp3_nuclear_features.py`, `wp3_tumour_features.py` and `wp3_qc_overlays.py` belong to an earlier approach that used the public Pan-Cancer-Nuclei-Seg segmentations. It was dropped because that segmentation misses many large, pale tumour nuclei. They are kept for transparency; see `docs/METHODS.md`.

## Status

- Step 1, WP1, WP2 and the WP3 pilot are complete.
- Pending: pathologist review of the tissue maps and segmentations, then the full WP3 cohort (about 230 patients). WP4, cell-line mtDNA (CCLE), is planned.
- Results are unpublished and not included here.

## Data and acknowledgements

The analysis uses data from The Cancer Genome Atlas (TCGA) Research Network, the NCI Genomic Data Commons, cBioPortal and MSigDB, plus published tables from Reznik et al. 2016 (*eLife* 5:e10769). Pretrained models come from TIAToolbox: the Kather et al. 2019 tissue classifier and HoVer-Net trained on PanNuke. Full sources and citations are in `docs/DATA.md`.

## License

The code is under the MIT License (see `LICENSE`). Data obtained through `docs/DATA.md` remains under its providers' terms.
