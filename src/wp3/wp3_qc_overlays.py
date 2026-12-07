"""WP3 pilot: visual QC of Pan-Cancer-Nuclei-Seg outlines on the TCGA H&E slide.
For each slide in raw_data/gdc_slides/pilot_svs, crop 3 regions (dense tumour-like area,
area rich in large nuclei, random area) and draw the segmentation outlines.

Run: .venv/bin/python -I wp3_qc_overlays.py <project folder>
"""
import sys
from pathlib import Path

import highdicom as hd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
import pydicom

ROOT = Path(sys.argv[1])
OUT = ROOT / "results/WP3_pilot/qc_overlays"
OUT.mkdir(parents=True, exist_ok=True)
W = 700  # crop size in base-level pixels (~180 um)
rng = np.random.default_rng(7)

for svs in sorted((ROOT / "raw_data/gdc_slides/pilot_svs").glob("*.svs")):
    patient = svs.name[:12]
    sl = openslide.OpenSlide(str(svs))
    ann = next((ROOT / "raw_data/nuclei_seg/pilot_ann" / patient).glob("*.dcm"))
    a = hd.ann.MicroscopyBulkSimpleAnnotations.from_dataset(pydicom.dcmread(ann))
    g = [x for x in a.get_annotation_groups() if x.label == "Nuclei"][0]
    polys = [np.asarray(p, float) for p in g.get_graphic_data(coordinate_type=a.AnnotationCoordinateType)]
    nuc = pd.read_parquet(ROOT / "results/WP3_pilot/nuclei" / f"{patient}.parquet")
    cx, cy = nuc.x_px.to_numpy(), nuc.y_px.to_numpy()
    maxx, maxy = max(p[:, 0].max() for p in polys[::500]), max(p[:, 1].max() for p in polys[::500])
    print(patient, "slide dims", sl.dimensions, "max ann coord ~", (int(maxx), int(maxy)))

    # candidate windows on a coarse grid
    gx, gy = (cx // W).astype(int), (cy // W).astype(int)
    cell = pd.DataFrame({"gx": gx, "gy": gy, "big": nuc.area_um2 > 100})
    stats = cell.groupby(["gx", "gy"]).agg(n=("big", "size"), big=("big", "mean"))
    dense = stats.n.idxmax()
    bigrich = stats[stats.n > stats.n.quantile(0.5)].big.idxmax()
    rand = stats[stats.n > stats.n.quantile(0.25)].sample(1, random_state=int(rng.integers(1e6))).index[0]

    fig, axs = plt.subplots(3, 2, figsize=(7, 10.5))
    for row, (lab, (ix, iy)) in enumerate([("densest area", dense), ("most large nuclei", bigrich), ("random area", rand)]):
        x0, y0 = ix * W, iy * W
        img = np.asarray(sl.read_region((x0, y0), 0, (W, W)).convert("RGB"))
        for col in (0, 1):
            ax = axs[row, col]
            ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        sel = np.where((cx >= x0 - 20) & (cx < x0 + W + 20) & (cy >= y0 - 20) & (cy < y0 + W + 20))[0]
        for i in sel:
            p = polys[i]
            axs[row, 1].plot(np.r_[p[:, 0], p[0, 0]] - x0, np.r_[p[:, 1], p[0, 1]] - y0, lw=0.5, color="#00e5ff")
        axs[row, 1].set_xlim(0, W); axs[row, 1].set_ylim(W, 0)
        axs[row, 0].set_ylabel(f"{lab}\n({x0}, {y0})", fontsize=7)
    axs[0, 0].set_title("H&E", fontsize=8); axs[0, 1].set_title(f"segmentation ({len(sel)} outlines in last crop)", fontsize=8)
    fig.suptitle(f"{patient}  -  crops {W} px (~{W * 0.26:.0f} um)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"{patient}_qc.png", dpi=150)
    plt.close(fig)
