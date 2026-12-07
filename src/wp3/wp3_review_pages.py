"""Pathologist review pages: one page per pilot patient, 2 clean tumour tiles (same tiles as the overview sheet),
shown at native resolution: plain H&E | thin HoVer-Net outlines by type. Saves a multi-page PDF + one PNG per patient.
Run (GPU env): .venv-dl/bin/python -I wp3_review_pages.py <project folder>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np, openslide, pandas as pd
from hovernet_region import segment
ROOT = Path(sys.argv[1]); P = ROOT / "results/WP3_pilot"; OUT = P / "qc_overlays/review_pages"; OUT.mkdir(exist_ok=True)
COL = {0: "#9e9e9e", 1: "#ff2020", 2: "#00b4ff", 3: "#39e639", 4: "#ffd000", 5: "#ff8c00"}
NAMES = ["Unlabelled", "Neoplastic", "Inflammatory", "Connective", "Dead", "Non-neoplastic epithelial"]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8})
pil = pd.read_csv(P / "pilot_patients.csv").sort_values("mt_z")
with PdfPages(P / "qc_overlays/hovernet_review_pages.pdf") as pdf:
    for p, tert in zip(pil.patient, pil.tertile):
        sl = openslide.OpenSlide(str(next((ROOT / "raw_data/gdc_slides/pilot_svs").glob(f"{p}*.svs"))))
        mpp = float(sl.properties[openslide.PROPERTY_NAME_MPP_X])
        t = pd.read_parquet(P / "tiles" / f"{p}.parquet"); step = int(t.tile_px.iloc[0]); M = 64
        tt = t[t.p_TUM >= 0.5]
        ok = tt[(tt.pen_frac < 0.2) & (tt.ink_frac < 0.05) & (tt.laplace_var > max(150.0, tt.laplace_var.quantile(0.05)))]
        fig, axs = plt.subplots(2, 2, figsize=(10, 11.2), gridspec_kw={"hspace": 0.12})
        for j, (_, r) in enumerate(ok.sample(2, random_state=11).iterrows()):
            big = np.asarray(sl.read_region((int(r.x0) - M, int(r.y0) - M), 0, (step + 2 * M,) * 2).convert("RGB"))
            tile = big[M:M + step, M:M + step]
            for a in axs[j]:
                a.imshow(tile, interpolation="nearest"); a.set_xlim(-0.5, step - 0.5); a.set_ylim(step - 0.5, -0.5)
                a.set_xticks([]); a.set_yticks([])
            for n in segment(big):
                cx, cy = n["centroid"]
                if M <= cx < M + step and M <= cy < M + step:
                    c = n["contour"] - M
                    axs[j, 1].plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], lw=0.5, color=COL[n["type"]], alpha=0.9)
            sb = 20 / mpp  # 20 um scale bar
            axs[j, 0].plot([step - 15 - sb, step - 15], [step - 15] * 2, color="k", lw=2)
            axs[j, 0].text(step - 15 - sb / 2, step - 22, "20 µm", ha="center", fontsize=7)
            axs[j, 0].set_title(f"H&E  (x={int(r.x0)}, y={int(r.y0)})"); axs[j, 1].set_title("HoVer-Net nuclei")
        h = [plt.Line2D([], [], color=v, lw=2) for v in COL.values()]
        fig.legend(h, NAMES, ncol=6, loc="lower center", frameon=False)
        fig.suptitle(f"{p}  |  mtDNA {tert}  |  please mark: tumour region correct? neoplastic labels correct?", fontsize=9)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.05, wspace=0.06, hspace=0.12)
        fig.savefig(OUT / f"{p}.png", dpi=200); pdf.savefig(fig); plt.close(fig)
        print("ok", p, flush=True)
