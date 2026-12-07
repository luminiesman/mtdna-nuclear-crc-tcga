"""Pathologist review sheet: 2 random clean tumour tiles per pilot slide with HoVer-Net outlines by type.
Run (GPU env): .venv-dl/bin/python -I wp3_review_sheet.py <project folder>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, openslide, pandas as pd
from hovernet_region import segment
ROOT = Path(sys.argv[1]); P = ROOT / "results/WP3_pilot"
COL = {0: "#bbbbbb", 1: "#ff2d2d", 2: "#2d7dff", 3: "#2dff5a", 4: "#ffd000", 5: "#ff8c00"}
pil = pd.read_csv(P / "pilot_patients.csv").sort_values("mt_z")
fig, axs = plt.subplots(6, 10, figsize=(20, 13))
for k, p in enumerate(pil.patient):
    sl = openslide.OpenSlide(str(next((ROOT / "raw_data/gdc_slides/pilot_svs").glob(f"{p}*.svs"))))
    t = pd.read_parquet(P / "tiles" / f"{p}.parquet"); step = int(t.tile_px.iloc[0]); M = 64
    tt = t[t.p_TUM >= 0.5]
    ok = tt[(tt.pen_frac < 0.2) & (tt.ink_frac < 0.05) & (tt.laplace_var > max(150.0, tt.laplace_var.quantile(0.05)))]
    for j, (_, r) in enumerate(ok.sample(2, random_state=11).iterrows()):
        big = np.asarray(sl.read_region((int(r.x0) - M, int(r.y0) - M), 0, (step + 2 * M,) * 2).convert("RGB"))
        row, col = (2 * k + j) // 5, (2 * k + j) % 5
        a0, a1 = axs[row, 2 * col], axs[row, 2 * col + 1]
        for a in (a0, a1):
            a.imshow(big[M:M + step, M:M + step]); a.set_xticks([]); a.set_yticks([])
        for n in segment(big):
            cx, cy = n["centroid"]
            if M <= cx < M + step and M <= cy < M + step:
                c = n["contour"] - M
                a1.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], lw=0.6, color=COL[n["type"]])
        a0.set_title(f"{p[5:]} ({int(r.x0)},{int(r.y0)})", fontsize=7)
        a1.set_title("HoVer-Net", fontsize=7)
h = [plt.Line2D([], [], color=v, lw=2) for v in COL.values()]
fig.legend(h, ["Unlabelled", "Neoplastic", "Inflammatory", "Connective", "Dead", "Non-neoplastic epithelial"], ncol=6, loc="lower center", frameon=False, fontsize=9)
fig.suptitle("WP3 pilot review: 2 random tumour tiles per slide (~112 um), patients ordered by tumour mtDNA (low to high)", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 0.97)); fig.savefig(P / "qc_overlays/hovernet_review_sheet.png", dpi=110)
print("ok")
