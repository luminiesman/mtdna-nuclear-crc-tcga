"""HoVer-Net (PanNuke, TIAToolbox 'hovernet_fast-pannuke') on an RGB region at ~0.25 um/px.
Sliding 256 px windows with 164 px output stride, maps stitched, then the model's own post-processing.
Returns a list of nuclei: contour (region pixel coords), centroid, type (1 Neoplastic, 2 Inflammatory,
3 Connective, 4 Dead, 5 Non-neoplastic epithelial), type probability.
"""
import numpy as np
import torch
from tiatoolbox.models.architecture import get_pretrained_model

_M = None
IN, OUTS = 256, 164
PAD = (IN - OUTS) // 2


def model():
    global _M
    if _M is None:
        _M, _ = get_pretrained_model("hovernet_fast-pannuke")
        _M = _M.to("cuda").eval()
    return _M


def segment(img, batch=32):
    m = model()
    H, W = img.shape[:2]
    ny, nx = int(np.ceil(H / OUTS)), int(np.ceil(W / OUTS))
    padded = np.pad(img, ((PAD, ny * OUTS - H + PAD), (PAD, nx * OUTS - W + PAD), (0, 0)), mode="reflect")
    npm = np.zeros((ny * OUTS, nx * OUTS, 1), np.float32)
    hvm = np.zeros((ny * OUTS, nx * OUTS, 2), np.float32)
    tpm = np.zeros((ny * OUTS, nx * OUTS, 1), np.float32)
    coords = [(iy, ix) for iy in range(ny) for ix in range(nx)]
    for s in range(0, len(coords), batch):
        cs = coords[s:s + batch]
        b = np.stack([padded[iy * OUTS:iy * OUTS + IN, ix * OUTS:ix * OUTS + IN] for iy, ix in cs])
        p_np, p_hv, p_tp = m.infer_batch(m, torch.from_numpy(b), device="cuda")
        for k, (iy, ix) in enumerate(cs):
            sl = (slice(iy * OUTS, (iy + 1) * OUTS), slice(ix * OUTS, (ix + 1) * OUTS))
            npm[sl], hvm[sl], tpm[sl] = p_np[k], p_hv[k], p_tp[k]
    out = m.postproc([npm[:H, :W], hvm[:H, :W], tpm[:H, :W]])[0]["info_dict"]
    nuclei = []
    for i in range(len(out["type"])):
        c = np.asarray(out["contours"][i], float)
        c = c[(c > -1e6).all(axis=1)]  # TIAToolbox pads ragged contours with INT32_MIN
        if len(c) < 3:
            continue
        nuclei.append({"contour": c, "centroid": np.asarray(out["centroid"][i], float),
                       "type": int(out["type"][i]), "prob": float(out["prob"][i])})
    return nuclei
