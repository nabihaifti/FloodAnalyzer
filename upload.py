"""Analyse satellite images supplied by the user with the trained models."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy import ndimage

import extras as ex

MODELS = Path(__file__).parent / "models"
MAX_PIXELS = 3000 * 3000


def read_tif(data, bands, what):
    from rasterio.io import MemoryFile
    try:
        with MemoryFile(data) as mem, mem.open() as f:
            if f.count != bands:
                raise ValueError(f"The {what} file has {f.count} band(s); it needs exactly {bands}.")
            if f.width * f.height > MAX_PIXELS:
                raise ValueError(f"The {what} image is too large. Crop it to at most 3000 x 3000 pixels.")
            arr = f.read().astype(np.float32)
            if f.nodata is not None:
                arr[arr == f.nodata] = np.nan
            return arr, dict(transform=f.transform, crs=f.crs, shape=(f.height, f.width))
    except ValueError:
        raise
    except Exception as err:
        raise ValueError(f"Could not read the {what} file as a GeoTIFF ({err}).")


def prep_radar(a):
    """Same preprocessing as training: decibels clipped to [-50, 1]."""
    valid = np.isfinite(a).all(0)
    notes = []
    if valid.any() and np.nanmin(a) >= 0:
        a = 10 * np.log10(np.maximum(a, 1e-5))
        notes.append("Radar values were all positive, so they were treated as linear power and converted to dB.")
    a = np.clip(np.nan_to_num(a, nan=-50, posinf=1, neginf=-50), -50, 1)
    return a, valid, notes


def prep_optical(a):
    valid = np.isfinite(a).all(0) & (np.nan_to_num(a).max(0) > 0)
    a = np.nan_to_num(a)
    if a.max() > 2:
        a = a / 10000.0
    return np.clip(a, 0, 2), valid


@st.cache_resource
def load_model(mode, folder):
    import segmentation_models_pytorch as smp
    import torch
    cfg = json.loads((Path(folder) / "model_config.json").read_text())
    channels = {"radar": 2, "optical": 13, "fused": 15}[mode]
    model = smp.Unet(cfg["encoder"], encoder_weights=None, in_channels=channels, classes=1)
    model.load_state_dict(torch.load(Path(folder) / f"unet_{mode}.pt", map_location="cpu"))
    return model.eval(), cfg


def predict(mode, parts, folder=MODELS, tile=512):
    """parts: dict with 's1' and/or 's2' arrays. Returns calibrated water probability."""
    import torch
    model, cfg = load_model(mode, str(folder))
    keys = {"radar": ["s1"], "optical": ["s2"], "fused": ["s1", "s2"]}[mode]
    x = np.concatenate([
        (parts[k] - np.array(cfg["stats"][k][0], np.float32)[:, None, None])
        / np.array(cfg["stats"][k][1], np.float32)[:, None, None] for k in keys])
    _, H, W = x.shape
    ph, pw = max(tile, -(-H // 32) * 32), max(tile, -(-W // 32) * 32)
    x = np.pad(x, ((0, 0), (0, ph - H), (0, pw - W)), mode="reflect" if min(H, W) > max(ph - H, pw - W) else "edge")
    starts = lambda n: sorted(set(list(range(0, n - tile, 384)) + [n - tile]))
    ramp = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1)).clip(max=64) / 64
    w = np.outer(ramp, ramp).astype(np.float32)
    total, weight = np.zeros((ph, pw), np.float32), np.zeros((ph, pw), np.float32)
    with torch.no_grad():
        for r in starts(ph):
            for c in starts(pw):
                z = model(torch.from_numpy(x[:, r:r+tile, c:c+tile].astype(np.float32))[None])[0, 0]
                total[r:r+tile, c:c+tile] += torch.sigmoid(z / cfg["temperature"][mode]).numpy() * w
                weight[r:r+tile, c:c+tile] += w
    return (total / weight)[:H, :W], cfg


def pixel_areas_km2(info, pixel_m):
    H, W = info["shape"]
    tf, crs = info["transform"], info["crs"]
    if crs is None:
        return np.full((H, W), pixel_m ** 2 / 1e6)
    if crs.is_projected:
        factor = crs.linear_units_factor[1]
        return np.full((H, W), abs(tf.a * tf.e - tf.b * tf.d) * factor ** 2 / 1e6)
    phi = np.radians(tf.f + tf.e * (np.arange(H) + 0.5))
    m_lat = 111132.92 - 559.82 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
    m_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi)
    return np.repeat((abs(tf.e) * m_lat * abs(tf.a) * m_lon / 1e6)[:, None], W, axis=1)


def accuracy(pred, label):
    v = label >= 0
    p, t = pred[v], label[v] == 1
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    div = lambda a, b: float(a / b) if b else float("nan")
    return dict(IoU=div(tp, tp + fp + fn), Dice=div(2 * tp, 2 * tp + fp + fn),
                precision=div(tp, tp + fp), recall=div(tp, tp + fn))


def analyse(s1_bytes, s2_bytes, before_bytes, label_bytes, pixel_m, min_px=20, folder=MODELS):
    parts, infos, notes, valids = {}, {}, [], []
    if s1_bytes:
        a, infos["s1"] = read_tif(s1_bytes, 2, "radar")
        parts["s1"], v, n = prep_radar(a); valids.append(v); notes += n
    if s2_bytes:
        a, infos["s2"] = read_tif(s2_bytes, 13, "optical")
        parts["s2"], v = prep_optical(a); valids.append(v)
    if not parts:
        raise ValueError("Upload a radar image, an optical image, or both.")
    info = next(iter(infos.values()))

    def same_grid(other, what):
        if (other["shape"] != info["shape"] or other["crs"] != info["crs"]
                or not other["transform"].almost_equals(info["transform"], precision=1e-7)):
            raise ValueError(f"The {what} image does not cover exactly the same pixels as the main image.")

    if len(infos) == 2:
        same_grid(infos["s2"], "optical")
    mode = "fused" if len(parts) == 2 else "radar" if "s1" in parts else "optical"
    prob, cfg = predict(mode, parts, folder)
    valid = np.logical_and.reduce(valids)
    water = (prob > 0.5) & valid

    if before_bytes:
        a, binfo = read_tif(before_bytes, 2, "earlier radar")
        same_grid(binfo, "earlier radar")
        before, bvalid, n = prep_radar(a); notes += n
        pre_prob, _ = predict("radar", {"s1": before}, folder)
        valid &= bvalid
        water = water & valid & ~(pre_prob > 0.5)
        if mode != "radar":
            notes.append("Earlier water comes from the radar model, while the main image used the "
                         f"{mode} model, so some difference may come from the models themselves.")

    min_px = cfg.get("min_region_px", min_px)
    lab, _ = ndimage.label(water, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px; keep[0] = False
    water = keep[lab]
    lab, n_regions = ndimage.label(water, structure=np.ones((3, 3)))
    areas = pixel_areas_km2(info, pixel_m)
    km2 = np.bincount(lab.ravel(), weights=areas.ravel(), minlength=n_regions + 1)[1:]
    regions = pd.DataFrame(dict(area_km2=np.sort(km2)[::-1]))
    regions.insert(0, "rank", np.arange(1, n_regions + 1))

    score = None
    if label_bytes:
        a, linfo = read_tif(label_bytes, 1, "label")
        same_grid(linfo, "label")
        if before_bytes:
            notes.append("Accuracy was skipped: labels mark all water, but an earlier image was subtracted.")
        else:
            y = np.where(np.isfinite(a[0]), a[0], -1)
            y[~valid] = -1
            score = accuracy(water, y)

    q = np.clip(prob, 1e-6, 1 - 1e-6)
    entropy = -(q * np.log2(q) + (1 - q) * np.log2(1 - q)) * valid
    return dict(mode=mode, parts=parts, valid=valid, water=water, entropy=entropy, regions=regions,
                water_km2=float(areas[water].sum()), image_km2=float(areas[valid].sum()),
                confidence=float(np.maximum(prob, 1 - prob)[water].mean()) if water.any() else None,
                score=score, notes=notes, info=info, is_change=bool(before_bytes))


def mask_geotiff(result):
    from rasterio.io import MemoryFile
    info = result["info"]
    out = np.where(result["valid"], result["water"], 255).astype(np.uint8)
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", height=out.shape[0], width=out.shape[1], count=1, dtype="uint8",
                      crs=info["crs"], transform=info["transform"], nodata=255) as f:
            f.write(out, 1)
        return mem.read()


def render():
    st.write("Upload your own satellite images and the trained model maps the water in them.")
    st.info("Accepts GeoTIFF files only. **Radar**: Sentinel-1, 2 bands in the order VV, VH, in dB. "
            "**Optical**: Sentinel-2 L1C, all 13 bands. About 10 m pixels. Ordinary photos and "
            "map screenshots will not work.")
    missing = [f for f in ("model_config.json", "unet_radar.pt", "unet_optical.pt", "unet_fused.pt")
               if not (MODELS / f).exists()]
    if missing:
        st.warning("To use this tab, put these files in a folder named `models` next to app.py: "
                   + ", ".join(missing))
        return
    try:
        import rasterio, segmentation_models_pytorch, torch  # noqa: F401
    except ImportError as err:
        st.warning(f"Install the extra libraries: `pip install -r requirements-upload.txt` ({err}).")
        return

    with st.form("upload"):
        a, b = st.columns(2)
        s1 = a.file_uploader("Radar image (Sentinel-1)", type=["tif", "tiff"])
        s2 = b.file_uploader("Optical image (Sentinel-2). Add both to use the fused model",
                             type=["tif", "tiff"])
        before = a.file_uploader("Optional: earlier radar image, to show only new water", type=["tif", "tiff"])
        label = b.file_uploader("Optional: water label, to measure accuracy", type=["tif", "tiff"])
        pixel_m = st.number_input("Pixel size in metres (used only if the file has no map information)",
                                  1.0, 1000.0, 10.0)
        go = st.form_submit_button("Analyse")
    if go:
        data = [f.getvalue() if f else None for f in (s1, s2, before, label)]
        try:
            with st.spinner("Running the model..."):
                st.session_state["upload_result"] = analyse(*data, pixel_m)
        except ValueError as err:
            st.session_state.pop("upload_result", None)
            st.error(str(err))
    r = st.session_state.get("upload_result")
    if not r:
        return

    what = "New water" if r["is_change"] else "Detected water"
    st.subheader(f"Results ({r['mode']} model)")
    c = st.columns(4)
    c[0].metric(what, f"{r['water_km2']:,.3f} km²")
    c[1].metric("Share of image", f"{100 * r['water_km2'] / max(r['image_km2'], 1e-9):.1f}%")
    c[2].metric("Water regions", f"{len(r['regions']):,}")
    c[3].metric("Mean model confidence", "n/a" if r["confidence"] is None else f"{100 * r['confidence']:.1f}%")
    for note in r["notes"]:
        st.caption(note)
    if not r["is_change"]:
        st.caption("A single image shows all water, including rivers and lakes that are always there.")

    if "s2" in r["parts"]:
        base = np.clip(r["parts"]["s2"][[3, 2, 1]].transpose(1, 2, 0) * 3.5 * 255, 0, 255).astype(np.uint8)
    else:
        g = np.clip((r["parts"]["s1"][1] + 30) / 25 * 255, 0, 255).astype(np.uint8)
        base = np.dstack([g, g, g])
    i1, i2, i3 = st.columns(3)
    i1.image(base, caption="Input")
    i2.image(ex.paint(base, r["water"], (220, 30, 40)), caption=f"{what} (red)")
    i3.image(np.clip(r["entropy"] * 255, 0, 255).astype(np.uint8), caption="Uncertainty (brighter = less sure)")

    if r["score"]:
        st.subheader("Accuracy against your label")
        st.dataframe(pd.DataFrame([r["score"]]).round(3), hide_index=True)
    st.dataframe(r["regions"].head(20).round(4), hide_index=True)
    stats = pd.DataFrame([dict(model=r["mode"], water_km2=r["water_km2"], image_km2=r["image_km2"],
                               regions=len(r["regions"]), confidence=r["confidence"], **(r["score"] or {}))])
    d1, d2 = st.columns(2)
    d1.download_button("Download stats (CSV)", stats.to_csv(index=False), "image_stats.csv")
    d2.download_button("Download water mask (GeoTIFF)", mask_geotiff(r), "water_mask.tif")
