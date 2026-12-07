"""WP3: tumour-restricted nuclear morphology per patient.

Keeps nuclei whose centroid lies in a tile classified as tumour (TUM, p >= 0.5) that is free of
pen marks / black ink and in focus, and with a plausible nuclear area (10-300 um2).
Computes per-nucleus shape from the polygon (exact area moments) and per-patient summaries.

Run: .venv/bin/python -I wp3_tumour_features.py <project folder>
Needs: results/WP3_pilot/tiles/*.parquet (wp3_tissue_classify.py), raw_data/nuclei_seg/pilot_ann
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import highdicom as hd
import numpy as np
import pandas as pd
import pydicom

ROOT = Path(sys.argv[1])
OUT = ROOT / "results/WP3_pilot"
ANN = ROOT / "raw_data/nuclei_seg/pilot_ann"
P_TUM, MAX_PEN, MAX_INK, AREA_MIN, AREA_MAX = 0.5, 0.20, 0.05, 10.0, 300.0  # pen cut calibrated on flagged tiles (dense haematoxylin reaches ~0.1)
BINS = np.linspace(np.log10(AREA_MIN), np.log10(AREA_MAX), 41)


def polygon_shape(polys):
    """Exact area, perimeter, centroid, eccentricity, solidity for ragged polygon list (pixel units)."""
    import shapely
    n = np.array([len(p) for p in polys])
    xy = np.concatenate(polys)
    nxt = np.concatenate([np.r_[np.arange(1, k), 0] + s for k, s in zip(n, np.r_[0, np.cumsum(n)[:-1]])])
    x, y, x1, y1 = xy[:, 0], xy[:, 1], xy[nxt, 0], xy[nxt, 1]
    a = x * y1 - x1 * y
    st = np.r_[0, np.cumsum(n)[:-1]]
    S = lambda v: np.add.reduceat(v, st)
    A = 0.5 * S(a)
    cx, cy = S((x + x1) * a) / (6 * A), S((y + y1) * a) / (6 * A)
    ixx = S((x * x + x * x1 + x1 * x1) * a) / 12
    iyy = S((y * y + y * y1 + y1 * y1) * a) / 12
    ixy = S((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * a) / 24
    mu20, mu02, mu11 = ixx / A - cx ** 2, iyy / A - cy ** 2, ixy / A - cx * cy
    tr, det = mu20 + mu02, mu20 * mu02 - mu11 ** 2
    disc = np.sqrt(np.clip(tr ** 2 / 4 - det, 0, None))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    ecc = np.sqrt(np.clip(1 - l2 / np.where(l1 > 0, l1, np.nan), 0, 1))
    per = S(np.hypot(x1 - x, y1 - y))
    rings = shapely.linearrings(xy, indices=np.repeat(np.arange(len(n)), n))
    hull = shapely.area(shapely.convex_hull(shapely.polygons(rings)))
    return np.abs(A), per, cx, cy, ecc, np.abs(A) / np.where(hull > 0, hull, np.nan)


def entropy(a):
    h, _ = np.histogram(np.clip(np.log10(a), BINS[0], BINS[-1]), bins=BINS)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def one(patient):
    f = next((ANN / patient).glob("*.dcm"))
    a = hd.ann.MicroscopyBulkSimpleAnnotations.from_dataset(pydicom.dcmread(f))
    g = [x for x in a.get_annotation_groups() if x.label == "Nuclei"][0]
    names, vals, _ = g.get_measurements()
    area_um2 = vals[:, [m.meaning for m in names].index("Area")]
    polys = [np.asarray(p, float) for p in g.get_graphic_data(coordinate_type=a.AnnotationCoordinateType)]
    keep = np.array([len(p) >= 3 for p in polys])
    polys = [p for p, k in zip(polys, keep) if k]
    area_um2 = area_um2[keep]
    A_px, per_px, cx, cy, ecc, sol = polygon_shape(polys)
    upp = np.sqrt(np.median(area_um2 / A_px))
    nuc = pd.DataFrame({"area_um2": area_um2, "perimeter_um": per_px * upp, "cx": cx, "cy": cy,
                        "eccentricity": ecc, "solidity": sol})
    nuc["circularity"] = 4 * np.pi * nuc.area_um2 / nuc.perimeter_um ** 2

    t = pd.read_parquet(OUT / "tiles" / f"{patient}.parquet")
    step = int(t.tile_px.iloc[0])
    blur_cut = t.laplace_var.quantile(0.05)          # drop the 5% blurriest tiles of the slide
    t["clean"] = (t.pen_frac < MAX_PEN) & (t.ink_frac < MAX_INK) & (t.laplace_var > blur_cut)
    t["tumour"] = (t.p_TUM >= P_TUM) & t.clean
    # tile grid origin is (0,0) with stride = step, so tile index = floor(coord / step)
    t["key"] = (t.y0 // step).astype(np.int64) * 10 ** 6 + (t.x0 // step).astype(np.int64)
    nuc["key"] = (nuc.cy // step).astype(np.int64) * 10 ** 6 + (nuc.cx // step).astype(np.int64)
    nuc = nuc.merge(t[["key", "cls", "tumour", "clean"]], on="key", how="left")
    nuc["tumour"] = nuc.tumour.fillna(False).astype(bool)
    flow = {"all_nuclei": len(nuc),
            "in_classified_tissue": int(nuc.cls.notna().sum()),
            "in_clean_tumour_tiles": int(nuc.tumour.sum())}
    tum = nuc[nuc.tumour & nuc.area_um2.between(AREA_MIN, AREA_MAX)].copy()
    flow["after_area_filter"] = len(tum)
    flow["n_tumour_tiles"] = int(t.tumour.sum())
    flow["tumour_area_mm2"] = t.tumour.sum() * (step * upp / 1000) ** 2
    flow["frac_tiles_pen_or_ink"] = float(((t.pen_frac >= MAX_PEN) | (t.ink_frac >= MAX_INK)).mean())
    tum.to_parquet(OUT / "nuclei" / f"{patient}_tumour.parquet")
    return patient, flow


if __name__ == "__main__":
    pilot = pd.read_csv(OUT / "pilot_patients.csv")
    pats = [p for p in pilot.patient if (OUT / "tiles" / f"{p}.parquet").exists()]
    with ProcessPoolExecutor(3) as ex:
        flows = dict(ex.map(one, pats))
    tum = {p: pd.read_parquet(OUT / "nuclei" / f"{p}_tumour.parquet") for p in pats}
    large_cut = pd.concat(tum.values()).area_um2.quantile(0.95)
    rows = []
    for p, df in tum.items():
        a = df.area_um2
        rows.append({"patient": p, **flows[p],
                     "area_mean": a.mean(), "area_median": a.median(), "area_CV": a.std() / a.mean(),
                     "area_entropy_bits": entropy(a), "frac_large_nuclei": (a > large_cut).mean(),
                     "circularity_median": df.circularity.median(), "eccentricity_median": df.eccentricity.median(),
                     "solidity_median": df.solidity.median(), "frac_irregular_solidity_lt_0.9": (df.solidity < 0.9).mean()})
    feat = pilot[["patient", "tertile", "reznik_study", "mt_z", "WGD", "ploidy_ABSOLUTE"]].merge(pd.DataFrame(rows), on="patient")
    feat = feat.sort_values("mt_z")
    feat.to_csv(OUT / "pilot_tumour_nuclear_features.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"large-nucleus cut (pooled tumour nuclei, 95th pct): {large_cut:.1f} um2")
    print(feat.round(3).to_string(index=False))
