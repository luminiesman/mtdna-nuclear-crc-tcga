"""WP3 pilot: per-nucleus morphology from Pan-Cancer-Nuclei-Seg DICOM annotations
(Microscopy Bulk Simple Annotations) and per-patient summaries.

Run: .venv/bin/python -I wp3_nuclear_features.py <project folder>
Input: raw_data/nuclei_seg/pilot_ann/<patient>/*.dcm, results/WP3_pilot/pilot_patients.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import highdicom as hd
import numpy as np
import pandas as pd
import pydicom
import shapely

ROOT = Path(sys.argv[1])
ANN = ROOT / "raw_data/nuclei_seg/pilot_ann"
OUT = ROOT / "results/WP3_pilot"
MIN_AREA = 20.0     # um2; below this = debris / fragments (sensitivity filter only)
BINS = np.linspace(np.log10(5), np.log10(300), 41)  # fixed log-area bins for entropy


def nuclei(path):
    a = hd.ann.MicroscopyBulkSimpleAnnotations.from_dataset(pydicom.dcmread(path))
    g = [x for x in a.get_annotation_groups() if x.label == "Nuclei"][0]
    names, vals, units = g.get_measurements()
    area_um2 = vals[:, [n.meaning for n in names].index("Area")]
    gd = [np.asarray(p, float) for p in g.get_graphic_data(coordinate_type=a.AnnotationCoordinateType)]
    lens = np.array([len(p) for p in gd])
    keep = lens >= 3
    gd = [p for p, k in zip(gd, keep) if k]
    area_um2 = area_um2[keep]
    rings = shapely.linearrings(np.concatenate(gd), indices=np.repeat(np.arange(len(gd)), [len(p) for p in gd]))
    polys = shapely.make_valid(shapely.polygons(rings))
    area_px = shapely.area(polys)
    ok = area_px > 0
    um_per_px = np.sqrt(np.median(area_um2[ok] / area_px[ok]))
    per = shapely.length(polys) * um_per_px
    hull = shapely.area(shapely.convex_hull(polys))
    # eccentricity from the polygon vertices' second moments (approximation)
    ecc = np.full(len(polys), np.nan)
    for i, p in enumerate(gd):
        if len(p) >= 5:
            ev = np.sort(np.linalg.eigvalsh(np.cov(p.T)))
            if ev[1] > 0:
                ecc[i] = np.sqrt(max(0.0, 1 - ev[0] / ev[1]))
    c = shapely.centroid(polys)
    return pd.DataFrame({
        "area_um2": area_um2, "perimeter_um": per,
        "circularity": 4 * np.pi * area_um2 / np.where(per > 0, per ** 2, np.nan),
        "solidity": np.where(hull > 0, area_px / hull, np.nan), "eccentricity": ecc,
        "x_px": shapely.get_x(c), "y_px": shapely.get_y(c)}), um_per_px


def entropy(x):
    h, _ = np.histogram(np.clip(np.log10(x), BINS[0], BINS[-1]), bins=BINS)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def summarise(df, large_cut):
    a = df.area_um2
    return {"n_nuclei": len(df), "area_mean": a.mean(), "area_median": a.median(),
            "area_CV": a.std() / a.mean(), "area_IQR_over_median": (a.quantile(.75) - a.quantile(.25)) / a.median(),
            "area_entropy_bits": entropy(a), "frac_large_nuclei": (a > large_cut).mean(),
            "circularity_median": df.circularity.median(), "solidity_median": df.solidity.median(),
            "eccentricity_median": df.eccentricity.median(), "perimeter_median": df.perimeter_um.median()}


def one(patient):
    f = next((ANN / patient).glob("*.dcm"))
    df, upp = nuclei(f)
    df.to_parquet(OUT / "nuclei" / f"{patient}.parquet")
    return patient, upp


if __name__ == "__main__":
    pilot = pd.read_csv(OUT / "pilot_patients.csv")
    (OUT / "nuclei").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        upp = dict(ex.map(one, pilot.patient))
    allnuc = {p: pd.read_parquet(OUT / "nuclei" / f"{p}.parquet") for p in pilot.patient}
    pooled = pd.concat(allnuc.values())
    large_cut = pooled.area_um2[pooled.area_um2 >= MIN_AREA].quantile(0.95)
    rows = []
    for p, df in allnuc.items():
        r = {"patient": p, "um_per_px": upp[p]}
        r.update({f"all_{k}": v for k, v in summarise(df, large_cut).items()})
        r.update({f"ge{int(MIN_AREA)}_{k}": v for k, v in summarise(df[df.area_um2 >= MIN_AREA], large_cut).items()})
        rows.append(r)
    feat = pilot.merge(pd.DataFrame(rows), on="patient").sort_values("mt_z")
    feat.to_csv(OUT / "pilot_nuclear_features.csv", index=False)
    print(f"large-nucleus cut (pooled 95th pct, >= {MIN_AREA} um2): {large_cut:.1f} um2")
    cols = ["patient", "tertile", "mt_z", "um_per_px", "all_n_nuclei", "ge20_area_median", "ge20_area_CV",
            "ge20_area_entropy_bits", "ge20_frac_large_nuclei", "ge20_circularity_median", "ge20_solidity_median",
            "ge20_eccentricity_median"]
    print(feat[cols].round(3).to_string(index=False))
