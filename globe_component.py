"""The 3D globe and results map (a MapLibre front end in globe/index.html) plus its overlay images."""
import hashlib
import os
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components
from PIL import Image, ImageFilter

import analysis as an

HERE = Path(__file__).parent / "globe"
OVERLAYS = HERE / "overlays"
_component = components.declare_component("flood_globe", path=str(HERE))

WATER = (62, 142, 222)
FLOOD = (240, 96, 93)
HIGH = (245, 130, 30)
MODERATE = (250, 205, 60)
SAFE = (53, 199, 124)
RADAR = (255, 255, 255)
UNSURE = (170, 90, 230)


def globe(key=None, **args):
    """Renders the component and returns the latest message from the browser (or None)."""
    base = os.environ.get("FLOOD_TILE_TEST")          # used only by the automated tests (fake tile server)
    if base:
        args["tiles"] = {"satellite": [f"{base}/tiles/sat/{{z}}/{{x}}/{{y}}.png"], "labels": [f"{base}/tiles/lab/{{z}}/{{x}}/{{y}}.png"],
                         "dark": [f"{base}/tiles/dark/{{z}}/{{x}}/{{y}}.png"]}
    return _component(key=key, default=None, **args)


# ---------------------------------------------------------------- overlay images
def soft_alpha(field, up=2, blur=1.1, lo=0.30, hi=0.62):
    """Smooth, anti-aliased edges from a coarse 0..1 field: upsample, blur, then a soft threshold."""
    img = Image.fromarray(np.clip(field * 255, 0, 255).astype(np.uint8))
    img = img.resize((field.shape[1] * up, field.shape[0] * up), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(blur * up))
    v = np.asarray(img, np.float32) / 255
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def over(layers):
    """Composites [(alpha 0..1 array, (r, g, b), max_opacity)] bottom-to-top into one RGBA uint8 array."""
    h, w = layers[0][0].shape
    rgb, a = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for alpha, colour, top in layers:
        la = alpha * top
        out_a = la + a * (1 - la)
        safe = np.maximum(out_a, 1e-6)[..., None]
        rgb = (np.array(colour, np.float32) * la[..., None] + rgb * (a * (1 - la))[..., None]) / safe
        a = out_a
    return np.dstack([np.clip(rgb, 0, 255), a * 255]).astype(np.uint8)


def save_overlay(rgba, area_key, name):
    OVERLAYS.mkdir(exist_ok=True)
    digest = hashlib.md5(rgba.tobytes()).hexdigest()[:10]
    path = OVERLAYS / f"{area_key}_{name}_{digest}.png"
    if not path.exists():
        Image.fromarray(rgba, "RGBA").save(path)                      # no optimize: it is slow and tiny gain
        old = sorted(OVERLAYS.glob("*.png"), key=lambda p: p.stat().st_mtime)[:-80]   # keep the folder small
        for p in old:
            p.unlink(missing_ok=True)
    return f"overlays/{path.name}", digest


def overlay_entry(name, label, colour, rgba, area_key, visible=True, opacity=1.0):
    url, digest = save_overlay(rgba, area_key, name)
    return dict(id=name, label=label, color="#%02X%02X%02X" % colour, url=url, sig=digest,
                visible=visible, opacity=opacity)


def build_overlays(area_key, g, zone, safe_mask, key, show_safe, show_risk=True):
    valid = g["valid"] >= 0.5
    flood = soft_alpha(np.where(zone == an.FLOODED, 1.0, 0.0) * valid)
    water = soft_alpha(np.where(zone == an.WATER, 1.0, 0.0) * valid)
    items = []
    if show_risk:
        mod = soft_alpha(((zone == an.MODERATE) | (zone == an.HIGH)).astype(np.float32))
        high = soft_alpha((zone == an.HIGH).astype(np.float32))
        items.append(overlay_entry("risk", "Risk zones", HIGH, over([(mod, MODERATE, 0.55), (high, HIGH, 0.7)]),
                                   area_key))
    items.append(overlay_entry("water", "Water before flood", WATER, over([(water, WATER, 0.85)]), area_key))
    items.append(overlay_entry("flood", "New flood water", FLOOD, over([(flood, FLOOD, 0.88)]), area_key))
    if show_safe:
        safe = soft_alpha(safe_mask.astype(np.float32), blur=0.8, lo=0.25, hi=0.55)
        items.append(overlay_entry("safe", "Safer areas", SAFE, over([(safe, SAFE, 0.95)]), area_key))
    vh = np.clip((g["radar_vh"] + 30) / 25, 0, 1)
    radar = np.dstack([np.repeat((vh * 255).astype(np.uint8)[..., None], 3, 2),
                       (valid * 255).astype(np.uint8)])
    items.append(overlay_entry("radar", "Radar image", RADAR, radar, area_key, visible=False, opacity=0.9))
    unc = over([(np.clip(g["uncertainty"] * 1.6, 0, 1) * valid, UNSURE, 0.8)])
    items.append(overlay_entry("uncert", "Model uncertainty", UNSURE, unc, area_key, visible=False))
    return items


# ---------------------------------------------------------------- routes and markers
def _chaikin(points, rounds=2):
    for _ in range(rounds):
        out = [points[0]]
        for a, b in zip(points, points[1:]):
            out += [(0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]),
                    (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])]
        out.append(points[-1])
        points = out
    return points


def route_line(cells, bounds, shape):
    """A* cells -> smoothed [lon, lat] list for the map."""
    if not cells or len(cells) < 2:
        return []
    pts = [cells[i] for i in range(0, len(cells), max(1, len(cells) // 80))]
    if pts[-1] != cells[-1]:
        pts.append(cells[-1])
    ll = [(an.to_latlon(r, c, bounds, shape)) for r, c in pts]
    return [[lon, lat] for lat, lon in _chaikin(ll)]


def site_markers(sites, limit=8):
    out = []
    for _, r in sites.head(limit).iterrows():
        out.append(dict(n=int(r.site), lat=float(r.lat), lon=float(r.lon), popup=(
            f"<b>Safer area {int(r.site)}</b><br>{r.area_km2:.2f} km²<br>"
            f"{r.height_above_water_m:+.1f} m above nearby water<br>{r.km_to_water:.1f} km from water<br>"
            f"about {r.estimated_residents:,.0f} residents")))
    return out


def priority_markers(blocks, limit=6):
    out = []
    for _, r in blocks.head(limit).iterrows():
        out.append(dict(n=int(r.priority), lat=float(r.lat), lon=float(r.lon), popup=(
            f"<b>Priority block {int(r.priority)}</b><br>{r.people_in_flood:,.0f} people in flood water<br>"
            f"{r.people_high_risk:,.0f} in high-risk cells")))
    return out
