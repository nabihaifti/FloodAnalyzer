import json
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

import analysis as an
import extras as ex
import upload

DATA = Path(__file__).parent / "app_data"
st.set_page_config(page_title="Flood Analyzer", layout="wide")


@st.cache_data
def load_area(slug):
    folder = DATA / "areas" / slug
    meta = json.loads((folder / "meta.json").read_text())
    grid = {k: v.astype(np.float32) for k, v in np.load(folder / "grid.npz").items()}
    return meta, grid, pd.read_csv(folder / "regions.csv")


@st.cache_data
def analyse(slug, key, near_km, far_km, low_m, min_dist, min_height):
    meta, g, _ = load_area(slug)
    flood = g[f"flood_{key}"]
    zone, dist, height = an.risk_zones(flood, g["pre"], g["valid"], g["elev"], meta["bounds"],
                                       near_km, far_km, low_m)
    mask, sites = an.safer_sites(zone, dist, height, g["slope"], g["pop"], meta["bounds"],
                                 min_dist, min_height)
    blocks = an.priority_blocks(zone, flood, g["pop"], meta["bounds"])
    return zone, dist, height, mask, sites, blocks


def show_html(code, height):
    if hasattr(st, "iframe"):
        st.iframe(code, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(code, height=height)


def exposure(g, zone, key):
    return (float((g["pop"] * g[f"flood_{key}"] * (g["valid"] >= 0.5)).sum()),
            float(g["pop"][zone == an.HIGH].sum()))


def overlay(rgba, bounds, name, show, fmap):
    west, south, east, north = bounds
    group = folium.FeatureGroup(name=name, show=show)
    folium.raster_layers.ImageOverlay(rgba.astype(np.uint8), bounds=[[south, west], [north, east]],
                                      mercator_project=True).add_to(group)
    group.add_to(fmap)


slugs = json.loads((DATA / "areas.json").read_text())
names = {s: load_area(s)[0]["name"] for s in slugs}

with st.sidebar:
    st.header("Flood Analyzer")
    slug = st.selectbox("Area", slugs, format_func=names.get)
    method = st.radio("Flood detection method", ["U-Net on radar", "Bayesian fusion"])
    key = "radar" if method.startswith("U-Net") else "bayes"
    with st.expander("Risk zone settings"):
        near_km = st.slider("High-risk distance from water (km)", 0.1, 2.0, 0.5, 0.1)
        far_km = st.slider("Moderate-risk distance (km)", 0.5, 5.0, 2.0, 0.5)
        low_m = st.slider("Low ground: less than this above water (m)", 0.5, 5.0, 2.0, 0.5)
        min_dist = st.slider("Safer area: minimum distance from water (km)", 0.5, 5.0, 1.0, 0.5)
        min_height = st.slider("Safer area: minimum height above water (m)", 0.0, 5.0, 1.0, 0.5)

meta, g, regions = load_area(slug)
bounds, shape = meta["bounds"], g["valid"].shape
settings = (key, near_km, far_km, low_m, min_dist, min_height)
zone, dist, height, safe_mask, sites, blocks = analyse(slug, *settings)
m = meta["methods"][key]
people_flood, people_high = exposure(g, zone, key)

st.title(f"Flood Analyzer: {meta['name']}")
st.warning("Student research project based on 2022 satellite images. It is not a live warning or "
           "evacuation service. In an emergency, follow NDMA, PDMA and local authorities.")

row1 = st.columns(3)
row1[0].metric("New flood water", f"{m['flood_km2']:,.1f} km²")
row1[1].metric("Flooded cropland", f"{m['cropland_km2']:,.1f} km²")
row1[2].metric("Flooded built-up land", f"{m['builtup_km2']:,.2f} km²")
row2 = st.columns(3)
row2[0].metric("Estimated people in flood water", f"{people_flood:,.0f}")
row2[1].metric("Estimated people in high-risk zones", f"{people_high:,.0f}")
row2[2].metric("Candidate safer areas", f"{len(sites):,}")

terrain = ex.hillshade(g["elev"], g["valid"])
pre_wet = (g["pre"] >= 0.5) & (g["valid"] >= 0.5)
before_img = ex.paint(terrain, pre_wet, (30, 100, 240))
after_img = ex.paint(before_img, zone == an.FLOODED, (220, 30, 40))

notes = ["Student research project based on 2022 satellite images; not a live warning or evacuation service.",
         "No pixel-level ground truth exists for this area.",
         "Population figures are 2020 modelled estimates.",
         "Safer areas are candidates: access, shelter, water and roads are not checked.",
         "Risk zones use distance and height thresholds, not a hydrological forecast."]
report = ex.report_html(
    f"Flood Analyzer report: {meta['name']}",
    [("Detection method", method),
     ("Flood image dates (end exclusive)", " to ".join(meta["flood_dates"])),
     ("New flood water", f"{m['flood_km2']:,.1f} km²"),
     ("Flooded cropland", f"{m['cropland_km2']:,.1f} km²"),
     ("Flooded built-up land", f"{m['builtup_km2']:,.2f} km²"),
     ("Estimated people in flood water", f"{people_flood:,.0f}"),
     ("Estimated people in high-risk zones", f"{people_high:,.0f}"),
     ("Risk settings", f"high risk within {near_km} km, moderate within {far_km} km, low ground under {low_m} m")],
    after_img,
    [("Priority blocks (about 5 km)", blocks.head(10)), ("Candidate safer areas", sites.head(10))],
    notes)
st.sidebar.download_button("Download area report", report, f"flood_report_{slug}.html", "text/html")

t_map, t_upload, t_swipe, t_danger, t_safe, t_compare, t_model, t_method = st.tabs(
    ["Map and route finder", "Analyse your image", "Before and after", "Danger zones", "Safer areas",
     "Compare areas", "Model performance", "Method and limitations"])

west, south, east, north = bounds
lat_key, lon_key = f"lat_{slug}", f"lon_{slug}"
if f"pending_{slug}" in st.session_state:          # a map click from the previous run
    st.session_state[lat_key], st.session_state[lon_key] = st.session_state.pop(f"pending_{slug}")
st.session_state.setdefault(lat_key, round((south + north) / 2, 4))
st.session_state.setdefault(lon_key, round((west + east) / 2, 4))

with t_map:
    st.write("Click the map (or type coordinates) to check a location, then find a route.")
    a, b, c, d = st.columns(4)
    lat = a.number_input("Latitude", south, north, step=0.005, format="%.4f", key=lat_key)
    lon = b.number_input("Longitude", west, east, step=0.005, format="%.4f", key=lon_key)
    show_route = c.checkbox("Find route to a safer area")
    boat = d.checkbox("Allow crossing flood water (boat)")

    cell = an.to_cell(lat, lon, bounds, shape)
    route = None
    if cell is None:
        st.info("This point is outside the mapped area.")
    else:
        z = int(zone[cell])
        text = f"**This location: {an.ZONE_NAMES[z]}.**"
        if z in (an.LOWER, an.MODERATE, an.HIGH) and np.isfinite(dist[cell]):
            text += f" Nearest water: {dist[cell]:.2f} km. Height relative to it: {height[cell]:+.1f} m."
        st.markdown(text)
        if show_route:
            if z == an.FLOODED and not boat:
                st.error("This point is in flood water. Tick the boat option to plan a way out.")
            else:
                route = an.astar(zone, safe_mask, cell, bounds, allow_flood=boat)
                if route is None:
                    st.error("No route found. Try the boat option or relax the safer-area settings.")
                else:
                    plain = an.astar(zone, safe_mask, cell, bounds, allow_flood=boat, use_heuristic=False)
                    st.success(f"Route length {route['km']:.1f} km. Flooded cells crossed: "
                               f"{route['flooded_cells']}.")
                    st.caption(f"Search effort: A* expanded {route['expanded']:,} cells, Dijkstra "
                               f"{plain['expanded']:,}. Both give cost {route['cost']:.2f}. "
                               "The route follows terrain and flood risk, not known roads or bridges.")

    fmap = folium.Map(location=[(south + north) / 2, (west + east) / 2], zoom_start=10)
    vh = np.clip((g["radar_vh"] + 30) / 25 * 255, 0, 255)
    overlay(np.dstack([vh, vh, vh, np.where(g["valid"] >= 0.5, 255, 0)]), bounds,
            "Radar image (flood)", False, fmap)
    overlay(np.array(an.ZONE_COLOURS)[zone], bounds, "Risk zones", True, fmap)
    safe = np.zeros(shape + (4,))
    safe[safe_mask] = (0, 90, 30, 230)
    overlay(safe, bounds, "Candidate safer areas", True, fmap)
    unc = np.zeros(shape + (4,))
    unc[..., :3] = (150, 0, 200)
    unc[..., 3] = np.clip(g["uncertainty"] * 400, 0, 255)
    overlay(unc, bounds, "Model uncertainty", False, fmap)
    folium.Marker([lat, lon], tooltip="Selected location", icon=folium.Icon(color="black")).add_to(fmap)
    if route:
        line = [list(an.to_latlon(r, c, bounds, shape)) for r, c in route["cells"]]
        if len(line) > 1:
            folium.PolyLine(line, color="black", weight=5).add_to(fmap)
        folium.Marker(line[-1], tooltip="Route end: safer area",
                      icon=folium.Icon(color="green")).add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    result = st_folium(fmap, height=620, use_container_width=True,
                       returned_objects=["last_clicked"], key=f"map_{slug}")
    click = (result or {}).get("last_clicked")
    if click and click != st.session_state.get(f"click_{slug}"):
        st.session_state[f"click_{slug}"] = click
        if an.to_cell(click["lat"], click["lng"], bounds, shape):
            st.session_state[f"pending_{slug}"] = (round(click["lat"], 4), round(click["lng"], 4))
            st.rerun()
    st.caption("Red: new flood. Blue: water before the flood. Orange: high risk. Yellow: moderate. "
               "Green: lower exposure. Dark green: candidate safer areas.")

with t_upload:
    upload.render()

with t_swipe:
    st.write("Drag the slider. Blue is water detected before the flood; red is new flood water. "
             "The grey background is terrain.")
    show_html(ex.slider_html(before_img, after_img), 700)

with t_danger:
    st.write("Blocks of about 5 km, ranked by estimated people in flood water or high-risk cells. "
             "This suggests where to look first.")
    if blocks.empty:
        st.info("No exposed population found.")
    else:
        top = blocks.head(10).assign(block=lambda d: d.priority.astype(str))
        st.plotly_chart(px.bar(top, x="block", y=["people_in_flood", "people_high_risk"],
                               labels={"value": "Estimated people", "block": "Priority rank"}))
        st.dataframe(blocks.head(30).round(4), hide_index=True)
        st.download_button("Download priority list (CSV)", blocks.to_csv(index=False), "priority.csv")
    st.subheader("Largest connected flood regions")
    st.dataframe(regions[regions.method == key].drop(columns="method").head(15).round(4), hide_index=True)

with t_safe:
    st.write("Patches that are away from water, slightly raised and not steep. They are candidates "
             "to verify on the ground: access, shelter, drinking water and land use are not checked.")
    if sites.empty:
        st.info("No area meets the current settings. Try lowering the minimum height or distance.")
    else:
        st.dataframe(sites.head(30).round(4), hide_index=True)
        st.download_button("Download safer areas (CSV)", sites.to_csv(index=False), "safer_areas.csv")

with t_compare:
    rows = []
    for s in slugs:
        mt, gr, _ = load_area(s)
        zn = analyse(s, *settings)[0]
        flood_p, high_p = exposure(gr, zn, key)
        x = mt["methods"][key]
        rows.append({"area": mt["name"], "flood km²": x["flood_km2"],
                     "flooded %": 100 * x["flood_km2"] / mt["mapped_km2"],
                     "cropland km²": x["cropland_km2"], "built-up km²": x["builtup_km2"],
                     "people in flood": flood_p, "people high risk": high_p})
    cmp = pd.DataFrame(rows)
    measure = st.selectbox("Compare by", list(cmp.columns[1:]))
    st.plotly_chart(px.bar(cmp.sort_values(measure, ascending=False), x="area", y=measure))
    st.dataframe(cmp.round(2), hide_index=True)
    if meta.get("reference"):
        st.subheader(f"Published map comparison: {meta['name']}")
        st.write(meta["reference"]["file"])
        st.dataframe(pd.DataFrame(meta["reference"]["rows"]), hide_index=True)

with t_model:
    st.subheader("Test results on flood events not used in training")
    st.dataframe(pd.read_csv(DATA / "test_results.csv", index_col=0).round(3))
    st.dataframe(pd.read_csv(DATA / "test_results_per_event.csv").round(3), hide_index=True)
    for file, caption in [("comparison.png", "Method comparison"), ("reliability.png", "Reliability diagram"),
                          ("worst_cases.png", "Worst test cases")]:
        if (DATA / file).exists():
            st.image(str(DATA / file), caption=caption)

with t_method:
    st.markdown(f"""
**AI components**
- U-Net segmentation of Sentinel-1 radar, with temperature-scaled confidence.
- Naive Bayes fusion of radar, optical (clear sky only) and terrain slope.
- Breadth-first search to form flood regions.
- A* search with an admissible straight-line heuristic for routes, compared with Dijkstra.
- Rule-based risk zones and safer-area selection, with adjustable thresholds.

**Data**: Sentinel-1 and Sentinel-2, Copernicus DEM (30 m), WorldPop 2020 population, ESA WorldCover 2021.
Flood images {meta['flood_dates'][0]} to {meta['flood_dates'][1]}; earlier images {meta['pre_dates'][0]} to
{meta['pre_dates'][1]} (end dates exclusive). Optical images were usable on
{100 * meta['optical_clear_fraction']:.0f}% of this area.

**Limitations**
- No pixel-level ground truth exists for these areas.
- Risk zones come from distance and height thresholds, not a hydrological flood forecast.
- The elevation data includes buildings and trees, and metre-level differences are uncertain.
- Population figures are 2020 modelled estimates and do not reflect displacement.
- Routes ignore roads, bridges, water depth and current, and cannot leave the mapped rectangle.
- Radar can miss water in towns or under crops and can mistake smooth dry ground for water.
""")
