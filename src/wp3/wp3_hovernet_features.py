"""WP3: HoVer-Net nuclei in a random sample of clean tumour tiles per slide -> per-nucleus features.

Tiles: tumour (TUM p >= 0.5, NCT-CRC-HE-100K classifier), pen < 0.2, black ink < 0.05,
in focus (Laplacian variance > max(150, slide's 5th percentile among tumour tiles)). N_TILES sampled at random (seed 7).
Per nucleus: HoVer-Net type, area, perimeter, circularity, eccentricity (area moments), solidity,
haematoxylin (colour deconvolution) mean intensity and texture entropy inside the nucleus.

Run (GPU env): .venv-dl/bin/python -I wp3_hovernet_features.py <project folder> [patient ...]
Output: results/WP3_pilot/hovernet/<patient>.parquet
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
from skimage.color import rgb2hed

sys.path.insert(0, str(Path(__file__).parent))
from hovernet_region import segment  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = ROOT / "results/WP3_pilot/hovernet"
OUT.mkdir(parents=True, exist_ok=True)
SVS = ROOT / "raw_data/gdc_slides/pilot_svs"
N_TILES, MARGIN = 300, 64
TYPES = {0: "unlabelled", 1: "neoplastic", 2: "inflammatory", 3: "connective", 4: "dead", 5: "non_neoplastic_epithelial"}


def shape(c):
    x, y = c[:, 0], c[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    a = x * y1 - x1 * y
    A = 0.5 * a.sum()
    if abs(A) < 1e-9:
        return None
    cx, cy = ((x + x1) * a).sum() / (6 * A), ((y + y1) * a).sum() / (6 * A)
    mu20 = ((x * x + x * x1 + x1 * x1) * a).sum() / 12 / A - cx ** 2
    mu02 = ((y * y + y * y1 + y1 * y1) * a).sum() / 12 / A - cy ** 2
    mu11 = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * a).sum() / 24 / A - cx * cy
    tr, det = mu20 + mu02, mu20 * mu02 - mu11 ** 2
    disc = np.sqrt(max(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    ecc = np.sqrt(max(0.0, 1 - l2 / l1)) if l1 > 0 else np.nan
    per = np.hypot(x1 - x, y1 - y).sum()
    hull = cv2.contourArea(cv2.convexHull(c.astype(np.float32)))
    return abs(A), per, ecc, abs(A) / hull if hull > 0 else np.nan


def run(patient):
    svs = next(SVS.glob(f"{patient}*.svs"))
    sl = openslide.OpenSlide(str(svs))
    mpp = float(sl.properties[openslide.PROPERTY_NAME_MPP_X])
    t = pd.read_parquet(ROOT / f"results/WP3_pilot/tiles/{patient}.parquet")
    step = int(t.tile_px.iloc[0])
    # focus: absolute cut (blurred tiles score ~10, sharp tumour tiles 500-2000) plus the slide's 5% blurriest tumour tiles
    tum_t = t[t.p_TUM >= 0.5]
    blur_cut = max(150.0, tum_t.laplace_var.quantile(0.05))
    ok = tum_t[(tum_t.pen_frac < 0.2) & (tum_t.ink_frac < 0.05) & (tum_t.laplace_var > blur_cut)]
    pick = ok.sample(min(N_TILES, len(ok)), random_state=7)
    rows = []
    for ti, (_, r) in enumerate(pick.iterrows()):
        x0, y0 = int(r.x0), int(r.y0)
        big = np.asarray(sl.read_region((x0 - MARGIN, y0 - MARGIN), 0, (step + 2 * MARGIN,) * 2).convert("RGB"))
        hema = rgb2hed(big)[..., 0]
        for n in segment(big):
            cxl, cyl = n["centroid"]
            if not (MARGIN <= cxl < MARGIN + step and MARGIN <= cyl < MARGIN + step):
                continue
            s = shape(n["contour"])
            if s is None:
                continue
            A, per, ecc, sol = s
            mask = np.zeros(big.shape[:2], np.uint8)
            cv2.fillPoly(mask, [n["contour"].astype(np.int32)], 1)
            hv = hema[mask > 0]
            if hv.size < 5:
                continue
            h, _ = np.histogram(hv, bins=32, range=(0, 0.3))
            p = h[h > 0] / h.sum()
            rows.append({"patient": patient, "tile": ti, "tile_x0": x0, "tile_y0": y0, "x": x0 + cxl - MARGIN, "y": y0 + cyl - MARGIN,
                         "type": TYPES.get(n["type"], "unlabelled"), "type_prob": n["prob"],
                         "area_um2": A * mpp ** 2, "perimeter_um": per * mpp,
                         "circularity": 4 * np.pi * A / per ** 2 if per > 0 else np.nan,
                         "eccentricity": ecc, "solidity": sol,
                         "hema_mean": float(hv.mean()), "hema_texture_entropy": float(-(p * np.log2(p)).sum())})
    df = pd.DataFrame(rows)
    df["n_clean_tumour_tiles"] = len(ok)
    df["n_tiles_sampled"] = len(pick)
    df.to_parquet(OUT / f"{patient}.parquet")
    print(patient, f"tiles {len(pick)}/{len(ok)} clean tumour;", df.type.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    pats = sys.argv[2:] or sorted(p.stem for p in (ROOT / "results/WP3_pilot/tiles").glob("*.parquet"))
    for p in pats:
        if not (OUT / f"{p}.parquet").exists() or sys.argv[2:]:
            run(p)
