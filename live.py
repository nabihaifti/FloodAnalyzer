"""Live analysis of any area: find the most recent flood from Sentinel-1 radar, then map it.

How it works
1. Earth Engine lists every Sentinel-1 pass over the chosen box (same satellite track each time).
2. For each pass the radar image is compared with the *normal* image of that box (the per-pixel
   median of all passes). Pixels that are normally land but are now very dark are "new water".
   The area of new water on each date forms a timeline.
3. `detect_events` looks for dates where that area rises well above its usual level and reports
   the most recent flood: first seen, peak, end (or ongoing) and a confidence rating.
4. For the peak date the trained U-Nets (radar, and fused with Sentinel-2 where the sky is clear)
   map the flood at 10 m, and the result is saved in the same bundle format as the case studies,
   so risk zones, safer areas, routes and reports all work unchanged.

Everything that talks to Earth Engine lives in `EESource`; the rest is plain numpy so that it can be
tested without a network connection (see `FakeSource` in the tests).
"""
import datetime as dt
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

PROJECT = "floodanalyzer"
PX_Y = 8.983e-5                 # degrees of latitude per 10 m pixel
TILE = 512
PIXEL_KM2 = 1e-4                # one 10 m x 10 m pixel
LIVE_DIR = Path(__file__).parent / "live_results"
MODELS = Path(__file__).parent / "models"
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]


# ---------------------------------------------------------------- the chosen box
class Aoi:
    """A square of `tiles` x 512 pixels at 10 m, centred on (lat, lon). Same maths as the globe box."""

    def __init__(self, lat, lon, tiles, res=10):
        self.lat, self.lon, self.tiles, self.res = round(float(lat), 4), round(float(lon), 4), int(tiles), int(res)
        if self.res not in (10, 20, 40):
            raise ValueError("Pixel size must be 10, 20 or 40 m.")
        if not 1 <= self.tiles <= 4:
            raise ValueError("The box must be 1 to 4 tiles wide (5 to 20 km).")
        if abs(self.lat) > 80:
            raise ValueError("Pick an area between 80 degrees north and south.")
        self.size = TILE * self.tiles
        self.px_y = PX_Y * self.res / 10
        self.px_x = self.px_y / math.cos(math.radians(self.lat))
        d_lat, d_lon = self.size * self.px_y / 2, self.size * self.px_x / 2
        self.bounds = [self.lon - d_lon, self.lat - d_lat, self.lon + d_lon, self.lat + d_lat]  # w s e n
        self.km = self.size * self.res / 1000
        self.pixel_km2 = (self.res / 1000) ** 2
        self.scale = max(40, 2 * self.res)          # metres used when measuring areas on the timeline
        self.area_km2 = self.km ** 2

    @property
    def key(self):
        ns, ew = ("n" if self.lat >= 0 else "s"), ("e" if self.lon >= 0 else "w")
        return f"{ns}{abs(self.lat):.4f}_{ew}{abs(self.lon):.4f}_{self.tiles}" + ("" if self.res == 10 else f"r{self.res}")

    def tile_grids(self):
        """(row, col, affine) for each 512 px tile, north-west corner first."""
        w, _, _, n = self.bounds
        out = []
        for i in range(self.tiles):
            for j in range(self.tiles):
                out.append((i, j, dict(scaleX=self.px_x, shearX=0, translateX=w + j * TILE * self.px_x,
                                       shearY=0, scaleY=-self.px_y, translateY=n - i * TILE * self.px_y)))
        return out


# ---------------------------------------------------------------- event detection (pure numpy)
def detect_events(series, aoi_km2, asof=None, min_valid=0.6, k=4.0, floor_km2=None,
                  min_passes=2, strong_ratio=3.0, min_ratio=1.4, low_k=2.0):
    """Find floods in a timeline of 'new water' area.

    series: DataFrame with columns date, track, area_km2, valid (share of the box the pass covers).
    Each track has a usual level (median) and a robust spread. A pass is a *seed* when it exceeds the
    usual level by k spreads and by at least `floor_km2`. Neighbouring passes that are still clearly
    raised (low_k spreads) are added, because the water of a big flood is still there at the next pass.
    An event needs 2+ raised passes or one very strong pass, and its peak must be at least `min_ratio`
    times the seed threshold, which filters out noise that only just crosses the line.

    Returns dict(events=[...], used=DataFrame with thr/above columns, floor).
    """
    s = series.copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s[s["valid"] >= min_valid].sort_values("date").reset_index(drop=True)
    s["area_km2"] = s["area_km2"] / s["valid"].clip(upper=1.0)       # passes that miss an edge of the box are scaled up
    floor = max(0.5, 0.003 * aoi_km2) if floor_km2 is None else float(floor_km2)
    if s.empty:
        return dict(events=[], used=s.assign(thr=[], above=[]), floor=floor)
    med, thr, low = {}, {}, {}
    for track, g in s.groupby("track"):
        m = float(g["area_km2"].median())
        sigma = 1.4826 * float(np.median(np.abs(g["area_km2"] - m)))
        med[track], thr[track] = m, m + max(k * sigma, floor)
        low[track] = m + max(low_k * sigma, 0.5 * floor)
    s["median"] = s["track"].map(med)
    s["thr"] = s["track"].map(thr)
    s["seed"] = s["area_km2"] > s["thr"]
    s["raised"] = s["area_km2"] > s["track"].map(low)
    s["above"] = False

    events, i, n = [], 0, len(s)
    while i < n:
        if not s.loc[i, "raised"]:
            i += 1
            continue
        j = i
        while j + 1 < n and s.loc[j + 1, "raised"]:
            j += 1
        run = list(range(i, j + 1))
        part = s.loc[run]
        if part["seed"].any():
            excess = part["area_km2"] - part["median"]
            ratio = (excess / (part["thr"] - part["median"])).clip(lower=0)
            peak_i = excess.idxmax()
            peak_ratio = float(ratio.loc[peak_i])
            if (len(run) >= min_passes or peak_ratio >= strong_ratio) and peak_ratio >= min_ratio:
                s.loc[run, "above"] = True
                score = min(len(run), 3) + (peak_ratio >= 3) + (peak_ratio >= 6)
                events.append(dict(
                    start=s.loc[i, "date"], before=s.loc[i - 1, "date"] if i > 0 else None,
                    peak=s.loc[peak_i, "date"], peak_km2=float(s.loc[peak_i, "area_km2"]),
                    peak_track=s.loc[peak_i, "track"], baseline_km2=float(s.loc[peak_i, "median"]),
                    end=s.loc[j, "date"], after=s.loc[j + 1, "date"] if j + 1 < n else None,
                    ongoing=bool(j == n - 1), n_passes=len(run), strength=peak_ratio,
                    confidence="High" if score >= 5 else "Medium" if score >= 4 else "Low"))
        i = j + 1
    return dict(events=events, used=s, floor=floor)


def pick_pre_date(used, event):
    """A normal-state reference pass for comparison: the latest clear pass before the event on the same
    track as the peak pass (same viewing angle). Falls back to any track, then to the first clear pass
    after the event, when the event is at the very start of the record."""
    clear = used[~used["above"]]
    same = clear[clear["track"] == event["peak_track"]]
    for pool, before in ((same, True), (clear, True), (same, False), (clear, False)):
        part = pool[pool["date"] < event["start"]] if before else pool[pool["date"] > event["end"]]
        if not part.empty:
            row = part.iloc[-1] if before else part.iloc[0]
            return row["date"], row["track"]
    return None


# ---------------------------------------------------------------- Earth Engine access
def _retry(fn, tries=4, wait=1.5):
    for attempt in range(tries):
        try:
            return fn()
        except Exception:                     # network blips and quota hiccups
            if attempt == tries - 1:
                raise
            time.sleep(wait * (attempt + 1))


def init_ee(project=PROJECT):
    """Returns None when ready, otherwise a plain-language message for the user."""
    try:
        import ee
    except ImportError:
        return "Earth Engine is not installed. Run:  pip install earthengine-api"
    try:
        ee.Initialize(project=project)
        return None
    except Exception as err:
        text = str(err).lower()
        if any(w in text for w in ("authenticate", "credentials", "token", "auth")):
            return ("Earth Engine needs a one-time sign-in. In the terminal run:\n"
                    "python -c \"import ee; ee.Authenticate()\"\nthen restart the app.")
        return f"Could not start Earth Engine for project '{project}': {err}"


class EESource:
    """All Sentinel / terrain data access. Only this class touches Earth Engine."""

    def __init__(self, project=PROJECT, workers=10):
        import ee
        self.ee, self.workers = ee, workers
        ee.Initialize(project=project)

    # -- helpers
    def _geom(self, aoi):
        w, s, e, n = aoi.bounds
        return self.ee.Geometry.Rectangle([w, s, e, n], proj="EPSG:4326", geodesic=False)

    def _s1(self, aoi):
        ee = self.ee
        return (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(self._geom(aoi))
                .filter(ee.Filter.eq("instrumentMode", "IW"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))

    def _track(self, aoi, track):
        ee = self.ee
        orbit, direction = track.split("-")
        return (self._s1(aoi).filter(ee.Filter.eq("relativeOrbitNumber_start", int(orbit)))
                .filter(ee.Filter.eq("orbitProperties_pass", direction)))

    # -- 1. which passes exist
    def passes(self, aoi, start, end):
        ee = self.ee
        col = self._s1(aoi).filterDate(start.isoformat(), (end + dt.timedelta(days=1)).isoformat())
        feats = col.map(lambda im: ee.Feature(None, {"t": im.get("system:time_start"),
                                                     "o": im.get("relativeOrbitNumber_start"),
                                                     "p": im.get("orbitProperties_pass")}))
        info = _retry(lambda: ee.FeatureCollection(feats).getInfo())
        rows = [dict(date=pd.to_datetime(f["properties"]["t"], unit="ms").normalize(),
                     track=f"{f['properties']['o']}-{f['properties']['p']}") for f in info["features"]]
        return pd.DataFrame(rows, columns=["date", "track"]).drop_duplicates().sort_values("date")

    # -- 2. timeline of new-water area
    def series(self, aoi, passes, tracks, progress=lambda text, frac: None):
        ee = self.ee
        geom = self._geom(aoi)
        dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
        flat = ee.Terrain.slope(dem_col.mosaic().setDefaultProjection(dem_col.first().projection())).lt(5)  # radar shadow lives on slopes
        jobs = []
        for track in tracks:
            col = self._track(aoi, track).select(["VH"])
            base = col.median()
            dates = list(passes.loc[passes["track"] == track, "date"])
            for i in range(0, len(dates), 10):
                jobs.append((track, col, base, dates[i:i + 10]))

        def run(job):
            track, col, base, dates = job
            feats = []
            for d in dates:
                d0 = ee.Date(d.strftime("%Y-%m-%d"))
                day = col.filterDate(d0, d0.advance(1, "day")).mosaic()
                new = day.lt(-21).And(base.gt(-18)).And(day.subtract(base).lt(-3)).And(flat)
                px = ee.Image.pixelArea()
                both = new.unmask(0).multiply(px).rename("a").addBands(day.mask().unmask(0).multiply(px).rename("v"))
                sums = both.reduceRegion(ee.Reducer.sum(), geom, aoi.scale, maxPixels=1e9)       # one request gives area and coverage
                feats.append(ee.Feature(None, {"d": d.strftime("%Y-%m-%d"), "a": sums.get("a"), "v": sums.get("v")}))
            info = _retry(lambda: ee.FeatureCollection(feats).getInfo())
            return [dict(date=pd.Timestamp(f["properties"]["d"]), track=track,
                         area_km2=(f["properties"].get("a") or 0.0) / 1e6,
                         valid=min(1.0, (f["properties"].get("v") or 0.0) / 1e6 / aoi.area_km2)) for f in info["features"]]

        rows, done = [], 0
        with ThreadPoolExecutor(self.workers) as pool:
            for part in pool.map(run, jobs):
                rows += part
                done += 1
                progress(f"Comparing radar passes with normal ({done}/{len(jobs)})", done / len(jobs))
        return pd.DataFrame(rows, columns=["date", "track", "area_km2", "valid"]).sort_values("date")

    # -- 3. pixels for the full analysis
    def _fetch(self, aoi, image, bands, progress=lambda text, frac: None, label="data"):
        ee = self.ee
        image = image.select(bands).toFloat().unmask(-9999)
        out = np.zeros((len(bands), aoi.size, aoi.size), np.float32)

        def one(job):
            i, j, affine = job
            req = dict(expression=image, fileFormat="NUMPY_NDARRAY", bandIds=bands,
                       grid=dict(dimensions=dict(width=TILE, height=TILE), affineTransform=affine,
                                 crsCode="EPSG:4326"))
            arr = _retry(lambda: ee.data.computePixels(req))
            return i, j, np.stack([arr[b] for b in bands]).astype(np.float32)

        jobs = aoi.tile_grids()
        with ThreadPoolExecutor(self.workers) as pool:
            for n, (i, j, a) in enumerate(pool.map(one, jobs), start=1):
                out[:, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = a
                progress(f"Downloading {label} ({n}/{len(jobs)})", n / len(jobs))
        out[out == -9999] = np.nan
        return out

    def s1_day(self, aoi, track, date, progress=lambda text, frac: None):
        ee = self.ee
        d0 = ee.Date(pd.Timestamp(date).strftime("%Y-%m-%d"))
        img = self._track(aoi, track).filterDate(d0, d0.advance(1, "day")).select(["VV", "VH"]).mosaic()
        return self._fetch(aoi, img, ["VV", "VH"], progress, f"radar {pd.Timestamp(date):%d %b %Y}")

    def s2_around(self, aoi, date, days=5, progress=lambda text, frac: None):
        """Least cloudy Sentinel-2 pixels within +-days of the flood date. Returns (13 bands, clear mask)."""
        ee = self.ee
        d = pd.Timestamp(date)
        geom = self._geom(aoi)
        s2 = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geom)
              .filterDate((d - pd.Timedelta(days=days)).strftime("%Y-%m-%d"),
                          (d + pd.Timedelta(days=days + 1)).strftime("%Y-%m-%d")))
        if _retry(lambda: s2.size().getInfo()) == 0:
            return None, None
        csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        mos = s2.linkCollection(csp, ["cs"]).qualityMosaic("cs")
        arr = self._fetch(aoi, mos, S2_BANDS + ["cs"], progress, "optical image")
        return arr[:13], np.nan_to_num(arr[13], nan=0) >= 0.6

    def static(self, aoi, progress=lambda text, frac: None):
        """Elevation, slope, land cover, population (people per 100 m pixel) on the 10 m grid."""
        ee = self.ee
        geom = self._geom(aoi)
        dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
        dem = dem_col.mosaic().setDefaultProjection(dem_col.first().projection())
        slope = ee.Terrain.slope(dem).rename("slope")
        cover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("cover")
        pop_col = (ee.ImageCollection("WorldPop/GP/100m/pop").filterBounds(geom)
                   .filterDate("2020-01-01", "2021-01-01").select("population"))
        pop = pop_col.mosaic().setDefaultProjection(ee.Projection("EPSG:4326").atScale(100)).rename("pop")
        stack = (dem.resample("bilinear").rename("dem").addBands(slope.resample("bilinear"))
                 .addBands(cover).addBands(pop))
        a = self._fetch(aoi, stack, ["dem", "slope", "cover", "pop"], progress, "terrain and population")
        return dict(dem=a[0], slope=a[1], cover=np.nan_to_num(a[2], nan=0).astype(np.uint8),
                    pop=np.nan_to_num(a[3], nan=0))


def choose_tracks(passes, keep=2, share=0.5):
    """The satellite tracks (orbit + direction) that see the box most often, best first."""
    counts = passes.groupby("track").size().sort_values(ascending=False)
    if counts.empty:
        return []
    return [t for t in counts.index[:keep] if counts[t] >= share * counts.iloc[0]]


# ---------------------------------------------------------------- mapping the flood
def block_mean(a, f):
    if f == 1:
        return a.astype(np.float32)
    h, w = a.shape
    return a.reshape(h // f, f, w // f, f).mean((1, 3), dtype=np.float32)


def block_sum(a, f):
    if f == 1:
        return a.astype(np.float32)
    h, w = a.shape
    return a.reshape(h // f, f, w // f, f).sum((1, 3), dtype=np.float32)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _clean(mask, min_px):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask, lab, 0
    keep = np.bincount(lab.ravel()) >= min_px
    keep[0] = False
    mask = keep[lab]
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    return mask, lab, n


def _region_table(method, lab, n, aoi, top=60):
    if n == 0:
        return pd.DataFrame(columns=["method", "rank", "km2", "lat", "lon"])
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    order = np.argsort(sizes)[::-1][:top]
    cy, cx = zip(*ndimage.center_of_mass(np.ones_like(lab), lab, [int(i) + 1 for i in order]))
    w, _, _, north = aoi.bounds
    return pd.DataFrame(dict(method=method, rank=np.arange(1, len(order) + 1), km2=sizes[order] * aoi.pixel_km2,
                             lat=north - (np.array(cy) + 0.5) * aoi.px_y, lon=w + (np.array(cx) + 0.5) * aoi.px_x))


def map_flood(aoi, data, predict_fn, cfg, progress=lambda text, frac: None, quick=False):
    """data: s1_flood (2,H,W) dB, s1_pre (2,H,W) dB, s2 (13,H,W) or None, clear (H,W) or None, dem, slope,
    cover, pop. predict_fn(mode, parts) -> probability array. Returns the analysis-grid arrays and stats."""
    f = aoi.tiles
    s1_new, s1_old = data["s1_flood"], data["s1_pre"]
    valid = np.isfinite(s1_new).all(0) & np.isfinite(s1_old).all(0)
    prep = lambda a: np.clip(np.nan_to_num(a, nan=-50, posinf=1, neginf=-50), -50, 1).astype(np.float32)
    progress("Mapping water with the radar model (flood date)", 0.15)
    p_r = predict_fn("radar", {"s1": prep(s1_new)})
    clear = data.get("clear")
    if quick:      # fast mode: water before the flood from a simple radar threshold, and no fused model
        progress("Finding water that was already there", 0.6)
        vh_old = ndimage.median_filter(np.nan_to_num(s1_old[1], nan=-30), size=3)
        p_pre = np.where(vh_old < -20.0, 1.0, 0.0).astype(np.float32)
        use_optical = False
    else:
        progress("Mapping water with the radar model (before the flood)", 0.45)
        p_pre = predict_fn("radar", {"s1": prep(s1_old)})
        use_optical = data.get("s2") is not None and clear is not None and clear.mean() >= 0.15
    if use_optical:
        progress("Combining radar and optical with the fused model", 0.7)
        s2 = np.clip(np.nan_to_num(data["s2"]) / 10000.0, 0, 2).astype(np.float32)
        p_f = predict_fn("fused", {"s1": prep(s1_new), "s2": s2})
        p_best = np.where(clear, p_f, p_r)
    else:
        p_best = p_r
    progress("Combining evidence and grouping flood regions", 0.92)

    slope = np.nan_to_num(data["slope"])
    terrain = -np.clip(0.35 * np.maximum(slope - 2.0, 0), 0, 3.0)          # steep ground rarely floods
    p_bayes = 1 / (1 + np.exp(-(_logit(p_best) + terrain)))
    water_before = (p_pre > 0.5) & valid
    min_px = cfg.get("min_region_px", 20)
    radar_new, lab_r, n_r = _clean((p_r > 0.5) & valid & ~water_before, min_px)
    bayes_new, lab_b, n_b = _clean((p_bayes > 0.5) & valid & ~water_before, min_px)

    q = np.clip(p_best, 1e-6, 1 - 1e-6)
    entropy = (-(q * np.log2(q) + (1 - q) * np.log2(1 - q)) * valid).astype(np.float32)
    cover, pop = data["cover"], np.nan_to_num(data["pop"]) * (aoi.res ** 2 / 1e4)     # people per 100 m pixel -> per pixel of this grid

    grid = dict(flood_radar=block_mean(radar_new, f), flood_bayes=block_mean(bayes_new, f),
                pre=block_mean(water_before, f), valid=block_mean(valid, f),
                uncertainty=block_mean(entropy, f), radar_vh=block_mean(np.nan_to_num(s1_new[1], nan=-30), f),
                elev=block_mean(np.nan_to_num(data["dem"]), f), slope=block_mean(slope, f),
                pop=block_sum(pop, f))
    km2 = lambda m: float(m.sum() * aoi.pixel_km2)
    methods = dict(
        radar=dict(flood_km2=km2(radar_new), n_regions=int(n_r), cropland_km2=km2(radar_new & (cover == 40)),
                   builtup_km2=km2(radar_new & (cover == 50)), people=float(pop[radar_new].sum())),
        bayes=dict(flood_km2=km2(bayes_new), n_regions=int(n_b), cropland_km2=km2(bayes_new & (cover == 40)),
                   builtup_km2=km2(bayes_new & (cover == 50)), people=float(pop[bayes_new].sum())))
    regions = pd.concat([_region_table("radar", lab_r, n_r, aoi), _region_table("bayes", lab_b, n_b, aoi)],
                        ignore_index=True)
    info = dict(mapped_km2=km2(valid), optical_clear_fraction=float(clear.mean()) if clear is not None else 0.0,
                optical_used=bool(use_optical), methods=methods)
    return grid, regions, info


# ---------------------------------------------------------------- saving and loading
def _iso(x):
    return None if x is None or pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def event_to_json(ev):
    if ev is None:
        return None
    out = dict(ev)
    for k in ("start", "before", "peak", "end", "after"):
        out[k] = _iso(ev.get(k))
    return out


def save_bundle(folder, aoi, grid, regions, info, meta_extra, timeline):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "grid.npz", **{k: v.astype(np.float16) for k, v in grid.items()})
    regions.to_csv(folder / "regions.csv", index=False)
    timeline.to_csv(folder / "timeline.csv", index=False)
    meta = {"name": "Live analysis", "origin": "live", "bounds": aoi.bounds, **info, **meta_extra}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


def load_bundle(folder):
    folder = Path(folder)
    g = np.load(folder / "grid.npz")
    grid = {k: g[k].astype(np.float32) for k in g.files}
    meta = json.loads((folder / "meta.json").read_text())
    regions = pd.read_csv(folder / "regions.csv") if (folder / "regions.csv").exists() else pd.DataFrame()
    tl = folder / "timeline.csv"
    timeline = pd.read_csv(tl, parse_dates=["date"]) if tl.exists() else None
    return grid, meta, regions, timeline


def list_saved(root=LIVE_DIR):
    rows = []
    for m in sorted(Path(root).glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(m.read_text())
        except Exception:
            continue
        rows.append(dict(slug=m.parent.name, name=meta.get("name", m.parent.name), meta=meta))
    return rows


def default_predict(mode, parts):
    import upload
    return upload.predict(mode, parts, MODELS)[0]


def analyse_area(lat, lon, tiles, res=10, source=None, predict_fn=None, progress=lambda text, frac: None,
                 today=None, lookback_months=36, root=LIVE_DIR, force=False, name=None, quick=True, sensitive=True):
    """Full pipeline. Returns dict(status, folder, event, timeline). status: 'flood' or 'none'."""
    aoi = Aoi(lat, lon, tiles, res)
    today = pd.Timestamp(today or dt.date.today()).normalize()
    folder = Path(root) / f"{aoi.key}_{lookback_months}m_{'q' if quick else 'd'}{'s' if sensitive else 'n'}_{today:%Y%m%d}"
    if folder.exists() and not force and (folder / "meta.json").exists():
        meta = json.loads((folder / "meta.json").read_text())
        return dict(status="flood" if meta.get("event") else "none", folder=folder, cached=True, meta=meta)

    source = source or EESource()
    start = (today - pd.DateOffset(months=lookback_months)).date()
    progress("Finding radar passes over this area", 0.02)
    passes = source.passes(aoi, start, today.date())
    tracks = choose_tracks(passes, keep=2)
    if not tracks or len(passes[passes["track"].isin(tracks)]) < 8:
        raise ValueError("Sentinel-1 has too few passes over this spot to find floods. Try another area.")
    series = source.series(aoi, passes, tracks, lambda t, fr: progress(t, 0.05 + 0.4 * fr))
    kw = dict(k=3.0, min_ratio=1.15, floor_km2=max(0.3, 0.002 * aoi.area_km2)) if sensitive else {}
    det = detect_events(series, aoi.area_km2, asof=today, **kw)
    events = det["events"]
    timeline = det["used"][["date", "track", "area_km2", "valid", "thr", "above"]]
    used = det["used"]
    strongest = None
    if len(used):
        sc = (used["area_km2"] - used["median"]) / (used["thr"] - used["median"]).clip(lower=1e-6)
        top = used.loc[sc.idxmax()]
        strongest = dict(date=_iso(top["date"]), area_km2=float(top["area_km2"]), threshold_km2=float(top["thr"]), ratio=float(sc.max()))
    common = dict(strongest=strongest, sensitive=bool(sensitive), name=name or f"Area at {abs(aoi.lat):.2f}°{'N' if aoi.lat >= 0 else 'S'}, {abs(aoi.lon):.2f}°{'E' if aoi.lon >= 0 else 'W'}", analysed_on=_iso(today), tracks=tracks,
                  lookback_months=lookback_months, n_passes=int(len(timeline)),
                  timeline_floor_km2=det["floor"], all_events=[event_to_json(e) for e in events],
                  box_km=aoi.km, tiles=aoi.tiles, res=aoi.res, quick=bool(quick))
    if not events:
        grid = {k: np.zeros((TILE,) * 2, np.float32) for k in
                ("flood_radar", "flood_bayes", "pre", "valid", "uncertainty", "radar_vh", "elev", "slope", "pop")}
        meta = save_bundle(folder, aoi, grid, pd.DataFrame(columns=["method", "rank", "km2", "lat", "lon"]),
                           dict(mapped_km2=aoi.area_km2, optical_clear_fraction=0.0, optical_used=False,
                                methods=dict(radar=dict(flood_km2=0.0, n_regions=0, cropland_km2=0.0, builtup_km2=0.0, people=0.0),
                                             bayes=dict(flood_km2=0.0, n_regions=0, cropland_km2=0.0, builtup_km2=0.0, people=0.0))),
                           dict(common, event=None), timeline)
        return dict(status="none", folder=folder, cached=False, meta=meta)

    ev = events[-1]
    pre = pick_pre_date(det["used"], ev)
    if pre is None:
        raise ValueError("Found a flood, but no clear earlier pass to compare it with.")
    progress("Downloading the flood-date radar image", 0.46)
    s1_flood = source.s1_day(aoi, ev["peak_track"], ev["peak"], lambda t, fr: progress(t, 0.46 + 0.05 * fr))
    s1_pre = source.s1_day(aoi, pre[1], pre[0], lambda t, fr: progress(t, 0.51 + 0.05 * fr))
    s2, clear = source.s2_around(aoi, ev["peak"], progress=lambda t, fr: progress(t, 0.56 + 0.06 * fr))
    st = source.static(aoi, lambda t, fr: progress(t, 0.62 + 0.04 * fr))
    data = dict(s1_flood=s1_flood, s1_pre=s1_pre, s2=s2, clear=clear, **st)
    cfg = json.loads((MODELS / "model_config.json").read_text()) if (MODELS / "model_config.json").exists() else {}
    grid, regions, info = map_flood(aoi, data, predict_fn or default_predict, cfg,
                                    lambda t, fr: progress(t, 0.66 + 0.32 * fr), quick)
    meta = save_bundle(folder, aoi, grid, regions, info,
                       dict(common, event=event_to_json(ev), pre_date=_iso(pre[0]), pre_track=pre[1]), timeline)
    progress("Done", 1.0)
    return dict(status="flood", folder=folder, cached=False, meta=meta)
