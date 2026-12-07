# Methods

## Cohort and mtDNA copy number (Step 1)

- **Cohort:** TCGA colon (COAD) and rectal (READ) adenocarcinoma, 631 patients (cBioPortal PanCancer Atlas study).
- **mtDNA copy number:** taken from Reznik et al. 2016. It is estimated from off-target exome reads as

  m = (r_mt / r_nuc) · R, where R = [purity · ploidy + (1 − purity) · 2] / 2 (ASCAT),

  with a correction for sequencing-plate effects.
- **Scaling:** values are z-scored within COAD and within READ, because the two cohorts were corrected separately and differ in level. The single whole-genome-sequenced sample is excluded.
- **Ploidy:** ABSOLUTE ploidy is used as the independent measure, because Reznik's estimate already uses ASCAT ploidy.

## WP1: mtDNA vs nuclear genome state

- **Single-variable tests** against ploidy, whole-genome doubling (WGD), aneuploidy score, fraction genome altered, MSI-H (MANTIS > 0.4), TP53 status, stage and proliferation genes: Spearman correlation or Mann–Whitney test.
- **Multivariable model:** OLS with HC3 robust errors, with mtDNA modelled on WGD, aneuploidy score, proliferation, purity, MSI-H, TP53 mutation, stage III/IV and site (colon or rectum).
- **Candidate genes:** partial Spearman correlations, adjusted for proliferation, purity, ploidy, site and MSI, with degrees of freedom n − 2 − k.
- **Multiple testing:** Benjamini–Hochberg FDR within each analysis family.

## WP2: mtDNA vs pathway expression

The data are batch-corrected PanCanAtlas RNA-seq, log2(x + 1), restricted to patients with all covariates.

- **Targeted analysis:** ssGSEA scores for lamina, LINC, chromatin, heterochromatin, DNA-methylation, OXPHOS, mtDNA-maintenance and proliferation gene sets. Each score gets a partial correlation with mtDNA, adjusted for proliferation, purity, ploidy, site and MSI. Proliferation is dropped as a covariate for cell-cycle sets.
- **Unbiased analysis:** each gene's partial correlation with mtDNA, using the same adjustment, ranks the genome for preranked GSEA (Hallmark, GO BP; 2000 permutations).
- **Sensitivity analysis:** the analyses are repeated in microsatellite-stable tumours only.

## WP3: tumour nuclear morphometry from H&E (pilot)

1. **Tissue map:** the diagnostic slide is tiled at 0.5 µm/px in 112 µm tiles, and each tile is classified with the Kather 2019 ResNet-18 (9 tissue classes, inputs scaled 0–1).
2. **Tile QC:** a tumour tile needs tumour probability ≥ 0.5. Tiles fail QC for:
   - pen marks, with pen fraction ≥ 0.2 (HSV rule);
   - black ink, with ink fraction ≥ 0.05;
   - blur, with Laplacian variance ≤ max(150, the 5th percentile of the slide's tumour tiles).
3. **Sampling:** 300 clean tumour tiles per slide are picked at random (fixed seed).
4. **Nuclei:** HoVer-Net (PanNuke weights) segments and types nuclei at full resolution, with a 64-px margin. Only nuclei whose centroid lies inside the tile are kept. Only *neoplastic* nuclei of 10–300 µm² are analysed.
5. **Per-patient features:**
   - nuclear area: median, coefficient of variation (CV), IQR/median, entropy of the log-area histogram, fraction of nuclei above the cohort 95th percentile;
   - between-region CV of per-tile median area;
   - circularity, eccentricity, solidity;
   - haematoxylin intensity and texture entropy, from colour deconvolution.
6. **Reliability:** split-half (odd vs even tiles) Pearson r, with the Spearman–Brown correction.
7. **Sampling-noise check:** per-tile medians from tiles with few nuclei are noisy. The between-region CV is therefore also computed after subtracting the expected sampling variance of each tile's median, and with adjustment for nuclei per tile.
8. **Visual QC:** tissue maps (smoothed for display, pen masked) and per-patient pages of segmentation outlines, prepared for pathologist review.

The pilot of 15 patients (five per mtDNA tertile) tests feasibility and reliability only; it is not powered for association testing.

### Superseded approach

The first version used the public Pan-Cancer-Nuclei-Seg segmentations (Hou et al. 2020); see `src/wp3/wp3_nuclear_features.py`, `src/wp3/wp3_tumour_features.py` and `src/wp3/wp3_qc_overlays.py`. Overlays showed that this segmentation misses many large, pale tumour nuclei and over-represents small stromal and immune nuclei. The miss rate varies by slide, which would bias per-patient nuclear size, so HoVer-Net replaced it.

## Known limitations

- mtDNA was measured on a frozen tumour piece, while the H&E slide comes from a different FFPE block. The two are therefore linked at patient level only.
- Bulk measurements include stromal and immune cells; purity adjustment is partial.
- The tissue classifier and HoVer-Net are used without stain normalisation and without a quantitative validation on TCGA CRC. Haematoxylin-based features need tissue source site as a covariate.
