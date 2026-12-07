"""Publication-style tissue maps for the WP3 pilot slides (display only; the analysis uses the raw tile calls).
a  H&E thumbnail, cropped to tissue
b  tissue classes overlaid on the H&E, clipped to the tissue outline; class probabilities averaged over each
   tile's 3x3 neighbourhood before choosing the class (removes isolated single-tile calls)
c  tiles used for nuclear analysis: sampled clean tumour tiles, other clean tumour tiles, tumour tiles excluded for pen/ink/blur
Run (DL env): .venv-dl/bin/python -I wp3_tissue_map_figures.py <project folder>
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
from matplotlib.patches import Patch

ROOT = Path(sys.argv[1]); P = ROOT / "results/WP3_pilot"; OUT = P / "tissue_maps_v2"; OUT.mkdir(exist_ok=True)
DS = 32
CLS = ["TUM", "NORM", "STR", "MUS", "DEB", "MUC", "LYM", "ADI"]
NAME = {"TUM": "Tumour epithelium", "NORM": "Normal mucosa", "STR": "Stroma", "MUS": "Smooth muscle",
        "DEB": "Necrosis / debris", "MUC": "Mucus", "LYM": "Lymphocytes", "ADI": "Fat"}
COL = {"TUM": "#c0392b", "NORM": "#2b6cb0", "STR": "#f0a64a", "MUS": "#8e6bbf", "DEB": "#5d4037",
       "MUC": "#5fc4c9", "LYM": "#f2d43d", "ADI": "#c8c8c8"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "pdf.fonttype": 42})
pil = pd.read_csv(P / "pilot_patients.csv").sort_values("mt_z")


def hex2rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def selection(t):
    tum = t[t.p_TUM >= 0.5]
    cut = max(150.0, tum.laplace_var.quantile(0.05))
    ok = tum[(tum.pen_frac < 0.2) & (tum.ink_frac < 0.05) & (tum.laplace_var > cut)]
    pick = ok.sample(min(300, len(ok)), random_state=7)
    return tum, ok, pick


for p, tert in zip(pil.patient, pil.tertile):
    sl = openslide.OpenSlide(str(next((ROOT / "raw_data/gdc_slides/pilot_svs").glob(f"{p}*.svs"))))
    W0, H0 = sl.dimensions
    th = np.asarray(sl.get_thumbnail((W0 // DS, H0 // DS)).convert("RGB")).astype(float) / 255
    sx, sy = th.shape[1] / W0, th.shape[0] / H0
    hsv = cv2.cvtColor((th * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor((th * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    tissue = ((gray < 215) & (hsv[..., 1] > 20)).astype(np.uint8)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    H_, S_ = hsv[..., 0].astype(int), hsv[..., 1].astype(int)  # same pen/ink rules as the tile filter (OpenCV hue 0-180)
    pen = (S_ > 180) | ((H_ >= 35) & (H_ <= 115) & (S_ > 60)) | ((th * 255).max(-1) < 60)
    pen = cv2.dilate(cv2.morphologyEx(pen.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), np.ones((7, 7), np.uint8)).astype(bool) & tissue

    t = pd.read_parquet(P / "tiles" / f"{p}.parquet"); step = int(t.tile_px.iloc[0])
    gx, gy = (t.x0 // step).astype(int), (t.y0 // step).astype(int)
    nx, ny = int(np.ceil(W0 / step)), int(np.ceil(H0 / step))
    prob = np.zeros((ny, nx, len(CLS)), np.float32); have = np.zeros((ny, nx), np.float32)
    prob[gy, gx] = t[[f"p_{c}" for c in CLS]].to_numpy(np.float32); have[gy, gx] = 1
    # 3x3 neighbourhood average over tissue tiles only, then smooth upsampling to the thumbnail grid
    k = np.ones((3, 3), np.float32)
    num = np.stack([cv2.filter2D(prob[..., i], -1, k, borderType=cv2.BORDER_CONSTANT) for i in range(len(CLS))], -1)
    den = cv2.filter2D(have, -1, k, borderType=cv2.BORDER_CONSTANT)[..., None]
    sm = num / np.maximum(den, 1e-6)
    tw, thh = int(round(nx * step * sx)), int(round(ny * step * sy))
    up = np.stack([cv2.resize(sm[..., i], (tw, thh), interpolation=cv2.INTER_CUBIC) for i in range(len(CLS))], -1)
    up = up[:th.shape[0], :th.shape[1]]
    pad_h, pad_w = th.shape[0] - up.shape[0], th.shape[1] - up.shape[1]
    up = np.pad(up, ((0, max(pad_h, 0)), (0, max(pad_w, 0)), (0, 0)), mode="edge")
    cls_img = up.argmax(-1); cls_img[~tissue] = -1; cls_img[pen] = -2
    tum, ok, pick = selection(t)

    def zone(d):
        z = np.zeros((ny, nx), np.float32); z[(d.y0 // step).astype(int), (d.x0 // step).astype(int)] = 1
        z = cv2.GaussianBlur(z, (3, 3), 0.7)
        z = cv2.resize(z, (tw, thh), interpolation=cv2.INTER_CUBIC)[:th.shape[0], :th.shape[1]]
        z = np.pad(z, ((0, max(pad_h, 0)), (0, max(pad_w, 0))), mode="edge")
        return (z > 0.45) & tissue & ~pen
    z_ok, z_tum = zone(ok), zone(tum)

    ov = th.copy()
    for i, c in enumerate(CLS):
        m = cls_img == i
        ov[m] = 0.35 * th[m] + 0.65 * hex2rgb(COL[c])
    ov[pen] = hex2rgb("#e9e9e9")
    g = np.repeat(cv2.cvtColor((th * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)[..., None], 3, 2) / 255
    g = 0.55 + 0.45 * g  # faded grey H&E
    sel = g.copy()
    for m, h in ((z_tum & ~z_ok, "#7f8c8d"), (z_ok, "#f1948a")):
        sel[m] = 0.35 * g[m] + 0.65 * hex2rgb(h)
    sel[pen] = hex2rgb("#f2f2f2")
    dots = ((pick.x0 + step / 2) * sx, (pick.y0 + step / 2) * sy)
    clean = ((t.pen_frac < 0.2) & (t.ink_frac < 0.05)).to_numpy()  # percentages over pen/ink-free tissue tiles
    frac = pd.Series([CLS[i] for i in prob[gy, gx][clean].argmax(1)]).value_counts(normalize=True)
    ys, xs = np.where(tissue)
    pad = 10
    yA, yB, xA, xB = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    crop = lambda a: a[yA:yB, xA:xB]
    Wf = 183 / 25.4; pw = (Wf - 0.3) / 3; ph = min(pw * (yB - yA) / (xB - xA), 120 / 25.4)
    top_in, leg_in = 0.32, 0.62
    Hf = top_in + ph + leg_in
    fig = plt.figure(figsize=(Wf, Hf))
    axs = [fig.add_axes([(0.1 + i * (pw + 0.05)) / Wf, leg_in / Hf, pw / Wf, ph / Hf]) for i in range(3)]
    for a, im, ttl in zip(axs, (th, ov, sel), ("H&E", "Tissue classes", "Tiles used for nuclei")):
        a.imshow(crop(im), interpolation="lanczos"); a.set_axis_off(); a.text(0.05, 1.012, ttl, transform=a.transAxes, fontsize=7, va="bottom")
    for a in axs:
        a.set_xlim(-0.5, xB - xA - 0.5); a.set_ylim(yB - yA - 0.5, -0.5)
    axs[2].scatter(dots[0] - xA, dots[1] - yA, s=0.6, c="#7b241c", lw=0)
    for a, l in zip(axs, "abc"):
        a.text(0.0, 1.005, l, transform=a.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")
    mm = 5000 / float(sl.properties[openslide.PROPERTY_NAME_MPP_X]) * sx  # 5 mm scale bar
    axs[0].plot([(xB - xA) - 8 - mm, (xB - xA) - 8], [(yB - yA) - 8] * 2, color="k", lw=1.5)
    axs[0].text((xB - xA) - 8 - mm / 2, (yB - yA) - 8 - 0.025 * (yB - yA), "5 mm", ha="center", va="bottom", fontsize=6)
    h1 = [Patch(color=COL[c], label=f"{NAME[c]} {100 * frac.get(c, 0):.0f}%") for c in CLS if frac.get(c, 0) >= 0.005]
    if pen.mean() / max(tissue.mean(), 1e-9) > 0.005:
        h1.append(Patch(facecolor="#e6e6e6", edgecolor="#999999", lw=0.4, label="Pen marks / ink (masked)"))
    h2 = [plt.Line2D([], [], ls="", marker="o", ms=2, color="#7b241c", label=f"Sampled tiles ({len(pick)})"),
          Patch(color="#f1948a", label=f"Clean tumour area ({len(ok)} tiles)"),
          Patch(color="#7f8c8d", label=f"Tumour excluded: pen/ink/blur ({len(tum) - len(ok)})")]
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False, fontsize=6, handlelength=1, columnspacing=1)
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.665, 0.0), ncol=1, frameon=False, fontsize=6, handlelength=1)
    fig.suptitle(f"{p}  ·  tumour mtDNA {tert}", fontsize=7, x=0.02, y=0.995, ha="left", va="top")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{p}.{ext}", dpi=400)
    plt.close(fig)
    print("ok", p, flush=True)
