"""WP3: classify each 224 x 224 tile (0.5 um/px, ~112 um) of a TCGA H&E slide into tissue
classes with the TIAToolbox ResNet18 trained on NCT-CRC-HE-100K (Kather et al. 2019), and
flag artifact tiles (marking ink, blur).

Run (GPU env): .venv-dl/bin/python -I wp3_tissue_classify.py <project folder> [patient ...]
Output: results/WP3_pilot/tiles/<patient>.parquet, results/WP3_pilot/tissue_maps/<patient>.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
import torch
from tiatoolbox.models.architecture import get_pretrained_model

ROOT = Path(sys.argv[1])
SVS = ROOT / "raw_data/gdc_slides/pilot_svs"
OUT = ROOT / "results/WP3_pilot"
(OUT / "tiles").mkdir(parents=True, exist_ok=True)
(OUT / "tissue_maps").mkdir(parents=True, exist_ok=True)
CLASSES = ["BACK", "NORM", "DEB", "TUM", "ADI", "MUC", "MUS", "STR", "LYM"]  # TIAToolbox kather100k order
COLORS = {"BACK": "#ffffff", "NORM": "#2ca02c", "DEB": "#8c564b", "TUM": "#d62728", "ADI": "#ffdd57",
          "MUC": "#17becf", "MUS": "#9467bd", "STR": "#ff7f0e", "LYM": "#1f77b4"}
TARGET_MPP, T = 0.5, 224

model, _ = get_pretrained_model("resnet18-kather100k")
model = model.to("cuda").eval()


def classify(svs):
    sl = openslide.OpenSlide(str(svs))
    mpp = float(sl.properties.get(openslide.PROPERTY_NAME_MPP_X, 0.25))
    ds = TARGET_MPP / mpp                     # base pixels per target pixel
    W0, H0 = sl.dimensions
    step0 = int(round(T * ds))                # tile size in base pixels
    # tissue mask from a thumbnail: not white background and some stain saturation
    # (fixed thresholds; Otsu fails when saturated pen marks dominate the histogram)
    thumb = np.asarray(sl.get_thumbnail((W0 // 64, H0 // 64)).convert("RGB"))
    hsv_t = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    gray_t = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    mask = ((gray_t < 215) & (hsv_t[..., 1] > 20)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sx, sy = thumb.shape[1] / W0, thumb.shape[0] / H0
    coords = []
    for y in range(0, H0 - step0 + 1, step0):
        for x in range(0, W0 - step0 + 1, step0):
            m = mask[int(y * sy):int((y + step0) * sy) + 1, int(x * sx):int((x + step0) * sx) + 1]
            if m.size and (m > 0).mean() > 0.5:
                coords.append((x, y))
    # read level closest to target resolution, then resize
    lvl = sl.get_best_level_for_downsample(ds)
    lds = sl.level_downsamples[lvl]
    rsz = int(round(step0 / lds))
    rows, batch, bxy = [], [], []

    def flush():
        x = torch.from_numpy(np.stack(batch)).to("cuda", dtype=torch.float32).permute(0, 3, 1, 2) / 255.0  # model trained on [0,1] RGB (verified on known LYM/TUM tiles)
        with torch.inference_mode():
            p = model(x).cpu().numpy()
        for (cx, cy, ink, blur, dark), pr in zip(bxy, p):
            rows.append([cx, cy, ink, blur, dark, *pr])
        batch.clear(); bxy.clear()

    for x, y in coords:
        img = np.asarray(sl.read_region((x, y), lvl, (rsz, rsz)).convert("RGB"))
        if img.shape[0] != T:
            img = cv2.resize(img, (T, T), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        ink = float(((img.max(axis=2) < 60)).mean())            # near-black pixels (marking ink, folds)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        # pen marker: very saturated pixels (H&E stains rarely exceed S~170) or green/blue hues
        h, sat_, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        dark = float(((sat_ > 180) | ((h > 35) & (h < 115) & (sat_ > 60))).mean())
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())       # low = out of focus
        batch.append(img); bxy.append((x, y, ink, blur, dark))
        if len(batch) == 256:
            flush()
    if batch:
        flush()
    df = pd.DataFrame(rows, columns=["x0", "y0", "ink_frac", "laplace_var", "pen_frac"] + [f"p_{c}" for c in CLASSES])
    df["tile_px"] = step0
    df["cls"] = np.array(CLASSES)[df[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(1)]
    return df, thumb, (W0, H0)


def plot_map(df, thumb, dims, patient):
    W0, H0 = dims
    step0 = df.tile_px.iloc[0]
    nx, ny = W0 // step0 + 1, H0 // step0 + 1
    grid = np.ones((ny, nx, 3))
    for c, col in COLORS.items():
        sel = df[df.cls == c]
        rgb = matplotlib.colors.to_rgb(col)
        grid[(sel.y0 // step0).astype(int), (sel.x0 // step0).astype(int)] = rgb
    fig, axs = plt.subplots(1, 2, figsize=(10, 5 * H0 / W0 + 0.8))
    axs[0].imshow(thumb); axs[1].imshow(grid, interpolation="nearest")
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    frac = df.cls.value_counts(normalize=True)
    axs[1].set_title("  ".join(f"{c} {frac.get(c, 0):.0%}" for c in CLASSES if frac.get(c, 0) > 0.01), fontsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in CLASSES]
    fig.legend(handles, CLASSES, ncol=9, fontsize=7, loc="lower center", frameon=False)
    fig.suptitle(patient, fontsize=9)
    fig.savefig(OUT / "tissue_maps" / f"{patient}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    want = set(sys.argv[2:])
    for svs in sorted(SVS.glob("*.svs")):
        patient = svs.name[:12]
        if want and patient not in want:
            continue
        if (OUT / "tiles" / f"{patient}.parquet").exists() and not want:
            continue
        df, thumb, dims = classify(svs)
        df.to_parquet(OUT / "tiles" / f"{patient}.parquet")
        plot_map(df, thumb, dims, patient)
        print(patient, len(df), "tiles;", df.cls.value_counts(normalize=True).round(3).to_dict(), flush=True)
