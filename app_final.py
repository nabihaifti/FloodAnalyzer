"""Flood Analyzer: pick a place on a 3D globe, find its latest flood from satellite radar, and explore it."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis as an
import extras as ex
import globe_component as gc
import live
import theme
import upload

DATA = Path(__file__).parent / "app_data"
_V = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
W = {"width": "stretch"} if _V >= (1, 51) else {"use_container_width": True}      # name changed in newer Streamlit
st.set_page_config(page_title="Flood Analyzer", page_icon="🌊", layout="wide", initial_sidebar_state="collapsed")
theme.apply()

PAGES = ["Case studies", "Analyse a region", "Upload images"]
LEGEND = [("#F0605D", "New flood water"), ("#3E8EDE", "Water before flood"), ("#F5821E", "High risk"),
          ("#FACD3C", "Moderate risk"), ("#35C77C", "Safer area")]


# ---------------------------------------------------------------- loading and caching
def folder_of(area_id):
    kind, name = area_id.split("/", 1)
    return (DATA / "areas" / name) if kind == "case" else (live.LIVE_DIR / name)


@st.cache_data(show_spinner=False)
def load_area(area_id, stamp=0):
    grid, meta, regions, timeline = live.load_bundle(folder_of(area_id))
    return meta, grid, regions, timeline


@st.cache_data(show_spinner=False)
def analyse(area_id, key, near_km, far_km, low_m, min_dist, min_height):
    meta, g, _, _ = load_area(area_id)
    flood = g[f"flood_{key}"]
    zone, dist, height = an.risk_zones(flood, g["pre"], g["valid"], g["elev"], meta["bounds"], near_km, far_km, low_m)
    used = (min_dist, min_height)
    for md, mh in [(min_dist, min_height), (max(0.5, min_dist / 2), min_height / 2), (0.25, 0.0)]:     # relax if nothing fits
        mask, sites = an.safer_sites(zone, dist, height, g["slope"], g["pop"], meta["bounds"], md, mh)
        used = (md, mh)
        if len(sites):
            break
    block = max(16, min(50, flood.shape[0] // 8))
    blocks = an.priority_blocks(zone, flood, g["pop"], meta["bounds"], block)
    dy, dx = an.cell_size_km(meta["bounds"], flood.shape)
    return zone, dist, height, mask, sites, blocks, block * (dy + dx) / 2, used


@st.cache_data(show_spinner=False)
def overlays_for(area_id, settings, show_safe):
    meta, g, _, _ = load_area(area_id)
    zone, _, _, mask, *_ = analyse(area_id, *settings)
    return gc.build_overlays(area_id.replace("/", "_"), g, zone, mask, settings[0], show_safe)


@st.cache_data(show_spinner=False)
def route_for(area_id, settings, start, boat, heuristic=True):
    meta, g, _, _ = load_area(area_id)
    zone, _, _, mask, *_ = analyse(area_id, *settings)
    cell = an.to_cell(start[0], start[1], meta["bounds"], zone.shape)
    if cell is None:
        return None
    return an.astar(zone, mask, cell, meta["bounds"], allow_flood=boat, use_heuristic=heuristic)


@st.cache_resource(show_spinner=False)
def ee_source():
    return live.EESource()


def exposure(g, zone, key):
    return (float((g["pop"] * g[f"flood_{key}"] * (g["valid"] >= 0.5)).sum()),
            float(g["pop"][zone == an.HIGH].sum()))


def default_start(zone, pop, bounds):
    """The most populated cell that is not under water but is close to it."""
    exposed = ((zone == an.HIGH) | (zone == an.MODERATE)) & (pop > 0)
    cand = exposed if exposed.any() else ((zone > an.NODATA) & (zone != an.FLOODED) & (zone != an.WATER) & (pop > 0))
    if cand.any():
        r, c = np.unravel_index(np.argmax(np.where(cand, pop, -1)), pop.shape)
    else:
        r, c = pop.shape[0] // 2, pop.shape[1] // 2
    lat, lon = an.to_latlon(r, c, bounds, pop.shape)
    return round(lat, 5), round(lon, 5)


def show_html(code, height):
    if hasattr(st, "iframe"):
        st.iframe(code, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(code, height=height)


def segmented(label, options, key, default=None):
    if hasattr(st, "segmented_control"):
        if key in st.session_state:                      # the value already lives in session state
            return st.segmented_control(label, options, key=key, label_visibility="collapsed")
        return st.segmented_control(label, options, default=default or options[0], key=key, label_visibility="collapsed")
    return st.radio(label, options, key=key, horizontal=True, label_visibility="collapsed")


def fmt_date(s, with_year=True):
    if not s:
        return "n/a"
    t = pd.Timestamp(s)
    return f"{t.day} {t:%b %Y}" if with_year else f"{t.day} {t:%b}"


def days_ago(s):
    d = (pd.Timestamp.today().normalize() - pd.Timestamp(s)).days
    return "today" if d <= 0 else "yesterday" if d == 1 else f"{d} days ago" if d < 90 else f"{d / 30.4:.0f} months ago" if d < 700 else f"{d / 365:.1f} years ago"


# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("active", None)
ss.setdefault("starts", {})
if "_goto" in ss:
    ss["page"] = ss.pop("_goto")


def open_area(area_id):
    ss["active"] = area_id
    ss["_last_page"] = ss.get("page", PAGES[0])


# ---------------------------------------------------------------- header and navigation
ss.setdefault("page", PAGES[0])
compact = bool(ss["active"]) or ss["page"] != PAGES[0]
st.markdown(theme.hero("Flood Analyzer", "Spin the globe, pick any place and find out when it last flooded, "
                       "how far the water spread and where people can go.",
                       ["3 U-Net models", "Bayesian fusion", "A* safe routes", "Live Sentinel-1 search"], compact),
            unsafe_allow_html=True)
page = segmented("Mode", PAGES, "page", PAGES[0]) or PAGES[0]
if page != ss.get("_last_page"):
    ss["active"] = None
    ss["_last_page"] = page


# ---------------------------------------------------------------- pages
def case_cards():
    slugs = json.loads((DATA / "areas.json").read_text())
    st.markdown("### Case studies: Sindh, Pakistan, August 2022")
    st.caption("Four 56 km areas covering the 2022 monsoon floods, prepared in advance. Open one to explore it.")
    cols = st.columns(len(slugs))
    for col, slug in zip(cols, slugs):
        meta, g, _, _ = load_area(f"case/{slug}")
        m = meta["methods"]["bayes"]
        with col:
            st.markdown(
                f'<div class="case"><h3>{meta["name"]}</h3><div class="meta">{fmt_date(meta["flood_dates"][0])} to '
                f'{fmt_date(meta["flood_dates"][1])}</div><div class="num">{m["flood_km2"]:,.0f} km²</div>'
                f'<div class="meta">new flood water</div>{theme.pill(f"{m['cropland_km2']:,.0f} km² cropland", "gold")}'
                f'{theme.pill(f"{meta['mapped_km2']:,.0f} km² mapped", "grey")}</div>', unsafe_allow_html=True)
            if st.button("Open dashboard", key=f"open_{slug}", type="primary", **W):
                open_area(f"case/{slug}")
                st.rerun()
    st.markdown('<div class="wavebar"></div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    for col, (title, text, accent) in zip((a, b, c), [
            ("1. Pick a place", "Choose a case study, or use the globe to select any area on Earth.", theme.WATER),
            ("2. Find the last flood", "Radar passes are compared with the area's normal state to date the latest flood.", theme.GOLD),
            ("3. Plan the response", "See risk zones, safer areas, people exposed and a route to safety.", theme.GREEN)]):
        col.markdown(theme.card(f"<h3>{title}</h3><p>{text}</p>", accent), unsafe_allow_html=True)


def run_analysis(lat, lon, tiles, res=10, name=None, months=36, quick=True, sensitive=True):
    problem = live.init_ee()
    if problem:
        st.error(problem)
        return
    with st.status(f"Analysing a {tiles * 512 * res / 1000:.0f} km area around {lat:.3f}, {lon:.3f}", expanded=True) as status:
        bar, text = st.progress(0.0), st.empty()
        t0 = time.time()

        def progress(msg, frac):
            text.write(f"{msg}  ·  {time.time() - t0:.0f}s")
            bar.progress(float(min(max(frac, 0), 1)))
        try:
            res = live.analyse_area(lat, lon, tiles, res, source=ee_source(), progress=progress, name=name, lookback_months=months, quick=quick, sensitive=sensitive)
        except Exception as err:       # show a readable message instead of a stack trace
            status.update(label="Analysis stopped", state="error")
            st.error(str(err))
            return
        status.update(label="Analysis finished", state="complete", expanded=False)
    load_area.clear()
    open_area(f"live/{res['folder'].name}")
    st.rerun()


def globe_page():
    st.markdown("### Choose a region on the globe")
    st.caption("Drag to spin, scroll to zoom, then click to place the analysis box (5 to 80 km). The pins are case studies. "
               "Floods are rare, so a random place often has none: bigger boxes and longer search periods find more.")
    years = st.select_slider("Search back", options=[1, 2, 3, 5, 8], value=3, format_func=lambda y: f"{y} year" + ("s" if y > 1 else ""))
    months = years * 12
    sensitive = st.toggle("High sensitivity", value=True,
                          help="Finds weaker floods but may flag seasonal water or snowmelt. Results are always labelled with a confidence.")
    quick = st.toggle("Fast mode (recommended)", value=True,
                      help="Uses one satellite track and one radar model pass. Turn it off for the slower, more detailed analysis.")
    cases = []
    for slug in json.loads((DATA / "areas.json").read_text()):
        meta = load_area(f"case/{slug}")[0]
        w, s, e, n = meta["bounds"]
        cases.append(dict(slug=slug, name=meta["name"], lat=(s + n) / 2, lon=(w + e) / 2,
                          summary=f"Floods {fmt_date(meta['flood_dates'][0])} to {fmt_date(meta['flood_dates'][1])}"))
    msg = gc.globe(key="select_globe", mode="select", height=660, cases=cases, select_key=ss.get("select_key", "a"),
                   basemap="satellite")
    if msg and msg.get("nonce") != ss.get("_seen_select"):
        ss["_seen_select"] = msg["nonce"]
        if msg["type"] == "case":
            open_area(f"case/{msg['slug']}")
            st.rerun()
        if msg["type"] == "analyse":
            run_analysis(msg["lat"], msg["lon"], int(msg["tiles"]), int(msg.get("res", 10)), msg.get("name"), months, quick, sensitive)
    saved = live.list_saved()
    if saved:
        st.markdown("#### Earlier analyses")
        cols = st.columns(min(4, len(saved)))
        for col, item in zip(cols, saved[:4]):
            meta = item["meta"]
            ev = meta.get("event")
            label = f"Flood peaked {fmt_date(ev['peak'])}" if ev else "No flood found"
            col.markdown(theme.card(f"<h3>{item['name']}</h3><p>{label}</p><p>analysed {fmt_date(meta.get('analysed_on'))}</p>",
                                    theme.CORAL if ev else theme.DUSTY), unsafe_allow_html=True)
            if col.button("Open", key=f"saved_{item['slug']}", **W):
                open_area(f"live/{item['slug']}")
                st.rerun()


# ---------------------------------------------------------------- dashboard
def event_card(meta, vertical=False):
    ec = "event v" if vertical else "event"
    ev = meta.get("event")
    if meta.get("origin") != "live":
        d0, d1 = meta["flood_dates"]
        inner = (f'<div class="{ec}"><div><div class="lab">Case study</div><div class="big">{fmt_date(d0, False)} to {fmt_date(d1)}</div>'
                 f'<div>{theme.pill("2022 monsoon floods", "blue")}{theme.pill("Prepared in advance", "grey")}</div></div>'
                 f'<div><div class="lab">Earlier images</div><div class="val">{fmt_date(meta["pre_dates"][0])} to {fmt_date(meta["pre_dates"][1])}</div></div>'
                 f'<div><div class="lab">Mapped area</div><div class="val">{meta["mapped_km2"]:,.0f} km²</div></div>'
                 f'<div><div class="lab">Optical coverage</div><div class="val">{100 * meta["optical_clear_fraction"]:.0f}% clear</div></div></div>')
        st.markdown(theme.card(inner, theme.WATER), unsafe_allow_html=True)
        return
    if not ev:
        sg = meta.get("strongest")
        strong = (f'<div class="lab">Strongest signal: {fmt_date(sg["date"])}, {sg["area_km2"]:.1f} km² (needed {sg["threshold_km2"]:.1f})</div>' if sg else "")
        inner = (f'<div class="{ec}"><div><div class="lab">Last flood</div><div class="big">None detected</div>'
                 f'<div>{theme.pill("No flood in " + str(meta["lookback_months"]) + " months", "green")}</div>{strong}</div>'
                 f'<div><div class="lab">Radar passes checked</div><div class="val">{meta["n_passes"]}</div></div>'
                 f'<div><div class="lab">Analysed</div><div class="val">{fmt_date(meta["analysed_on"])}</div></div>'
                 f'<div><div class="lab">Box</div><div class="val">{meta["box_km"]:.1f} km wide</div></div></div>')
        st.markdown(theme.card(inner, theme.GREEN), unsafe_allow_html=True)
        return
    status = theme.pill("Ongoing", "red") if ev["ongoing"] else theme.pill("Water has receded", "green")
    if ev["n_passes"] >= 8:
        status += theme.pill("Long-lasting: maybe seasonal", "gold")
    conf = theme.pill(f"{ev['confidence']} confidence", {"High": "green", "Medium": "gold", "Low": "grey"}[ev["confidence"]])
    first = f"First seen {fmt_date(ev['start'])}" + (f" (clear on {fmt_date(ev['before'], False)})" if ev.get("before") else "")
    inner = (f'<div class="{ec}"><div><div class="lab">Last flood detected</div>'
             f'<div class="big">Peaked {fmt_date(ev["peak"])}</div><div>{status}{conf}{theme.pill(days_ago(ev["peak"]), "blue")}</div></div>'
             f'<div><div class="lab">Timeline</div><div class="val">{fmt_date(ev["start"], False)} to {fmt_date(ev["end"])}</div>'
             f'<div class="lab">{ev["n_passes"]} satellite passes</div></div>'
             f'<div><div class="lab">Radar screening peak</div><div class="val">{ev["peak_km2"]:,.1f} km²</div>'
             f'<div class="lab">usual level {ev["baseline_km2"]:.1f} km²</div></div>'
             f'<div><div class="lab">Dating accuracy</div><div class="val">about one revisit</div><div class="lab">{first}</div></div></div>')
    st.markdown(theme.card(inner, theme.CORAL if ev["ongoing"] else theme.GOLD), unsafe_allow_html=True)


def timeline_tab(meta, timeline):
    st.write("Each bar is one satellite pass. Its height is the area that is normally land but looked like water that day. "
             "A flood is a run of passes that rise clearly above the usual level.")
    if timeline is None or timeline.empty:
        st.info("No timeline was saved for this area.")
        return
    t = timeline.copy()
    fig = go.Figure()
    colours = np.where(t["above"], theme.CORAL, theme.DUSTY)
    fig.add_bar(x=t["date"], y=t["area_km2"], marker_color=colours, name="New-water area (km²)",
                hovertemplate="%{x|%d %b %Y}<br>%{y:.2f} km²<extra></extra>")
    fig.add_scatter(x=t["date"], y=t["thr"], mode="lines", line=dict(color=theme.GOLD, dash="dash", width=2, shape="hv"),
                    name="Flood threshold")
    ev = meta.get("event")
    if ev:
        end = ev["after"] or ev["end"]
        fig.add_vrect(x0=ev["before"] or ev["start"], x1=end, fillcolor=theme.CORAL, opacity=0.12, line_width=0)
        fig.add_annotation(x=ev["peak"], y=ev["peak_km2"], text="latest flood", showarrow=True, arrowcolor=theme.CORAL,
                           font=dict(color=theme.CORAL, size=13))
    fig.update_yaxes(title="km² that looks newly flooded")
    st.plotly_chart(theme.plotly_layout(fig, 380), **W)
    rows = [dict(first_seen=e["start"], peak=e["peak"], last_flooded_pass=e["end"], peak_km2=round(e["peak_km2"], 1),
                 passes=e["n_passes"], confidence=e["confidence"]) for e in meta.get("all_events", [])]
    if rows:
        st.markdown("**All floods found in this period**")
        st.dataframe(pd.DataFrame(rows).iloc[::-1], hide_index=True, **W)
    st.caption("Dates are accurate to about one satellite revisit (6 to 12 days). A flood that begins and ends between two "
               "passes is missed. Seasonal lakes and irrigated fields can look like flooding, so check unusual results.")


def impact_tab(meta, g, zone, key, regions):
    dy, dx = an.cell_size_km(meta["bounds"], zone.shape)
    names = [an.ZONE_NAMES[i] for i in (an.FLOODED, an.WATER, an.HIGH, an.MODERATE, an.LOWER)]
    km2 = [float((zone == i).sum() * dy * dx) for i in (an.FLOODED, an.WATER, an.HIGH, an.MODERATE, an.LOWER)]
    colours = [theme.CORAL, theme.WATER, "#F5821E", "#FACD3C", theme.GREEN]
    a, b = st.columns(2)
    fig = go.Figure(go.Bar(x=km2, y=names, orientation="h", marker_color=colours, hovertemplate="%{y}: %{x:,.1f} km²<extra></extra>"))
    fig.update_layout(title="Area by zone (km²)", yaxis=dict(autorange="reversed"))
    a.plotly_chart(theme.plotly_layout(fig, 330), **W)
    m = meta["methods"][key]
    fig2 = go.Figure(go.Bar(x=["Cropland", "Built-up"], y=[m["cropland_km2"], m["builtup_km2"]], marker_color=[theme.GOLD, theme.MIDNIGHT]))
    fig2.update_layout(title="Flooded land use (km²)")
    b.plotly_chart(theme.plotly_layout(fig2, 330), **W)
    st.markdown("**Largest connected flood regions**")
    if len(regions):
        st.dataframe(regions[regions.method == key].drop(columns="method").head(15).round(4), hide_index=True, **W)
    else:
        st.info("No flood regions to list.")


def compare_tab(settings, key):
    rows = []
    for slug in json.loads((DATA / "areas.json").read_text()):
        mt, gr, _, _ = load_area(f"case/{slug}")
        zn = analyse(f"case/{slug}", *settings)[0]
        fp, hp = exposure(gr, zn, key)
        x = mt["methods"][key]
        rows.append({"area": mt["name"], "flood km²": x["flood_km2"], "flooded %": 100 * x["flood_km2"] / mt["mapped_km2"],
                     "cropland km²": x["cropland_km2"], "built-up km²": x["builtup_km2"],
                     "people in flood": fp, "people high risk": hp})
    cmp = pd.DataFrame(rows)
    measure = st.selectbox("Compare by", list(cmp.columns[1:]))
    st.plotly_chart(theme.plotly_layout(px.bar(cmp.sort_values(measure, ascending=False), x="area", y=measure)), **W)
    st.dataframe(cmp.round(2), hide_index=True, **W)


def method_tab(meta):
    live_area = meta.get("origin") == "live"
    st.subheader("Test results on flood events not used in training")
    st.dataframe(pd.read_csv(DATA / "test_results.csv", index_col=0).round(3), **W)
    st.dataframe(pd.read_csv(DATA / "test_results_per_event.csv").round(3), hide_index=True, **W)
    for file, caption in [("comparison.png", "Method comparison"), ("reliability.png", "Reliability diagram"),
                          ("worst_cases.png", "Worst test cases")]:
        if (DATA / file).exists():
            st.image(str(DATA / file), caption=caption)
    st.markdown("""
**AI components**
- **Live flood dating**: Sentinel-1 radar passes are compared with the area's normal radar picture (per-pixel median); a robust
  statistical threshold (median plus 4 robust standard deviations) separates floods from normal variation.
- **U-Net segmentation** of Sentinel-1 radar, plus a fused radar and optical U-Net where the sky is clear, with temperature-scaled confidence.
- **Bayesian step**: the model probability is combined with a terrain prior (flooding is unlikely on steep slopes).
- **Connected regions**: flooded pixels are grouped into regions. The case-study notebook used breadth-first search; the live path uses
  the equivalent SciPy connected-component labelling because it is far faster on 4 million pixels.
- **A\\* search** with an admissible straight-line heuristic for routes, comparable with Dijkstra.
- **Rule-based risk zones** and safer-area selection with adjustable thresholds.

**Data**: Sentinel-1 and Sentinel-2 (Copernicus), Copernicus DEM 30 m, WorldPop 2020 population, ESA WorldCover 2021, all through Google Earth Engine.
""")
    if live_area:
        st.markdown(f"This analysis used satellite track(s) {', '.join(meta.get('tracks', []))} over the last {meta.get('lookback_months')} months, "
                    f"{meta.get('n_passes')} usable passes. Optical imagery was usable on {100 * meta['optical_clear_fraction']:.0f}% of the box"
                    f"{' and the fused model was used there' if meta.get('optical_used') else ' so only radar was used'}.")
    else:
        st.markdown(f"Flood images {meta['flood_dates'][0]} to {meta['flood_dates'][1]}; earlier images {meta['pre_dates'][0]} to "
                    f"{meta['pre_dates'][1]} (end dates exclusive). Optical images were usable on {100 * meta['optical_clear_fraction']:.0f}% of this area.")
    st.markdown("""
**Limitations**
- Radar passes come every 6 to 12 days, so dates are approximate and brief floods can be missed.
- No pixel-level ground truth exists for these areas, and live results are not verified against field data.
- Risk zones come from distance and height thresholds, not a hydrological flood forecast.
- Elevation data includes buildings and trees; metre-level differences are uncertain.
- Population figures are 2020 modelled estimates and do not reflect displacement.
- Routes ignore roads, bridges, water depth and current, and cannot leave the analysed box.
- Radar can miss water in towns or under crops and can mistake smooth dry ground for water.
- This is a student research project, not a warning or evacuation service. In an emergency follow the local authorities.
""")


def dashboard(area_id):
    meta, g, regions, timeline = load_area(area_id, folder_of(area_id).stat().st_mtime_ns)
    bounds, shape = meta["bounds"], g["valid"].shape
    is_live = meta.get("origin") == "live"
    ev = meta.get("event")

    top = st.columns([1, 5, 1.4])
    if top[0].button("← Back", **W):
        ss["active"] = None
        st.rerun()
    top[1].markdown(f"## {meta['name']}")
    if is_live and not ev:
        event_card(meta)
        st.success("No flood was detected here in the period checked. The timeline shows how the radar signal varied.")
        timeline_tab(meta, timeline)
        method_tab(meta)
        return

    # controls
    c = st.columns([2.3, 1.1, 1.4, 1.2, 1.4, 1.1])
    with c[0]:
        method = segmented("Method", ["Radar U-Net", "Bayesian fusion"], f"method_{area_id}", "Bayesian fusion")
    key = "radar" if method == "Radar U-Net" else "bayes"
    show_safe = c[1].toggle("Safer areas", value=True, key=f"safe_{area_id}")
    show_route = c[2].toggle("Route to safety", value=False, key=f"route_{area_id}")
    show_prio = c[3].toggle("Priority zones", value=False, key=f"prio_{area_id}")
    boat = c[4].toggle("Boat (cross water)", value=False, key=f"boat_{area_id}")
    with c[5].popover("Risk settings"):
        near_km = st.slider("High risk: within (km) of water", 0.1, 2.0, 0.5, 0.1)
        far_km = st.slider("Moderate risk: within (km)", 0.5, 5.0, 2.0, 0.5)
        low_m = st.slider("Low ground: below (m)", 0.5, 5.0, 2.0, 0.5)
        min_dist = st.slider("Safer area: at least (km) from water", 0.5, 5.0, 1.0, 0.5)
        min_height = st.slider("Safer area: at least (m) higher", 0.0, 5.0, 1.0, 0.5)
    settings = (key, near_km, far_km, low_m, min_dist, min_height)
    zone, dist, height, safe_mask, sites, blocks, block_km, used = analyse(area_id, *settings)
    relaxed = used != (min_dist, min_height)
    m = meta["methods"][key]
    people_flood, people_high = exposure(g, zone, key)
    pct = 100 * m["flood_km2"] / max(meta["mapped_km2"], 1e-9)

    # route
    starts = ss["starts"]
    start = starts.get(area_id) or default_start(zone, g["pop"], bounds)
    route = route_for(area_id, settings, start, boat) if show_route else None
    line = gc.route_line(route["cells"], bounds, shape) if route else []
    end_label = None
    if route and len(sites):
        end = an.to_latlon(*route["cells"][-1], bounds, shape)
        near = ((sites.lat - end[0]) ** 2 + (sites.lon - end[1]) ** 2).idxmin()
        end_label = f"Safer area {int(sites.loc[near, 'site'])}  ·  {route['km']:.1f} km"

    left, right = st.columns([3.1, 1.25])
    with left:
        msg = gc.globe(key=f"map_{area_id}", mode="results", height=720, bounds=bounds, area_key=area_id,
                       overlays=overlays_for(area_id, settings, show_safe), route=line, route_label=end_label,
                       start=[start[1], start[0]], show_sites=bool(show_safe), sites=gc.site_markers(sites),
                       show_prio=bool(show_prio), prio=gc.priority_markers(blocks), legend=LEGEND, basemap="satellite")
    if msg and msg.get("type") == "click" and msg.get("nonce") != ss.get(f"_seen_{area_id}"):
        ss[f"_seen_{area_id}"] = msg["nonce"]
        starts[area_id] = (msg["lat"], msg["lon"])
        st.rerun()

    with right:
        event_card(meta, vertical=True)
        safe_sub = f"relaxed to {used[0]:g} km and {used[1]:g} m" if relaxed else "candidate sites"
        st.markdown(theme.kpi_row([
            theme.kpi("New flood", f"{m['flood_km2']:,.1f}<small>km²</small>", f"{pct:.1f}% of area · {m['n_regions']:,} patches", theme.CORAL),
            theme.kpi("Cropland", f"{m['cropland_km2']:,.1f}<small>km²</small>", "flooded", theme.GOLD),
            theme.kpi("Built-up", f"{m['builtup_km2']:,.2f}<small>km²</small>", "flooded", theme.DUSTY),
            theme.kpi("People in flood", f"{people_flood:,.0f}", "2020 estimate", theme.MIDNIGHT),
            theme.kpi("People high risk", f"{people_high:,.0f}", "near water, low ground", "#F5821E"),
            theme.kpi("Safer areas", f"{len(sites):,}", safe_sub, theme.GREEN)], two=True), unsafe_allow_html=True)
        cell = an.to_cell(start[0], start[1], bounds, shape)
        z = int(zone[cell]) if cell else an.NODATA
        text = f"<h3>Start point</h3><p><b>{an.ZONE_NAMES[z]}</b></p>"
        if cell and z in (an.LOWER, an.MODERATE, an.HIGH) and np.isfinite(dist[cell]):
            text += f"<p>Nearest water {dist[cell]:.2f} km<br>{height[cell]:+.1f} m relative to it</p>"
        text += "<p>Click the map to move it.</p>"
        st.markdown(theme.card(text, theme.WATER), unsafe_allow_html=True)
        if st.button("Reset to most exposed area", **W):
            starts.pop(area_id, None)
            st.rerun()
        if show_route:
            if z == an.FLOODED and not boat:
                st.markdown(theme.card("<h3>Route</h3><p>The start point is in flood water. Turn on the boat option to plan a way out.</p>", theme.CORAL), unsafe_allow_html=True)
            elif route is None:
                st.markdown(theme.card("<h3>Route</h3><p>No route found. Try the boat option or relax the safer-area settings.</p>", theme.CORAL), unsafe_allow_html=True)
            else:
                st.markdown(theme.card(f"<h3>Route found</h3><p><b>{route['km']:.1f} km</b> to {end_label.split('·')[0].strip().lower()}</p>"
                                       f"<p>Flooded cells crossed: {route['flooded_cells']}</p>"
                                       f"<p>A* searched {route['expanded']:,} cells.</p>", theme.GOLD), unsafe_allow_html=True)
                if st.button("Compare with Dijkstra", **W):
                    plain = route_for(area_id, settings, start, boat, False)
                    st.caption(f"Dijkstra searched {plain['expanded']:,} cells for the same cost ({plain['cost']:.2f}).")

    # report
    pre_wet = (g["pre"] >= 0.5) & (g["valid"] >= 0.5)
    before_img = ex.paint(ex.hillshade(g["elev"], g["valid"]), pre_wet, (30, 100, 240))
    after_img = ex.paint(before_img, zone == an.FLOODED, (220, 30, 40))
    facts = [("Detection method", method)]
    if ev:
        facts += [("Latest flood first seen", fmt_date(ev["start"])), ("Peak", fmt_date(ev["peak"])),
                  ("Last flooded pass", fmt_date(ev["end"])), ("Confidence", ev["confidence"])]
    else:
        facts.append(("Flood image dates", " to ".join(meta["flood_dates"])))
    facts += [("New flood water", f"{m['flood_km2']:,.1f} km²"), ("Flooded cropland", f"{m['cropland_km2']:,.1f} km²"),
              ("Flooded built-up land", f"{m['builtup_km2']:,.2f} km²"), ("Estimated people in flood water", f"{people_flood:,.0f}"),
              ("Estimated people in high-risk zones", f"{people_high:,.0f}"),
              ("Risk settings", f"high risk within {near_km} km, moderate within {far_km} km, low ground under {low_m} m")]
    notes = ["Student research project; not a live warning or evacuation service.", "No pixel-level ground truth exists for this area.",
             "Population figures are 2020 modelled estimates.", "Safer areas are candidates: access, shelter and roads are not checked.",
             "Risk zones use distance and height thresholds, not a hydrological forecast."]
    report = ex.report_html(f"Flood Analyzer report: {meta['name']}", facts, after_img,
                            [("Priority blocks", blocks.head(10)), ("Candidate safer areas", sites.head(10))], notes)
    top[2].download_button("Download report", report, f"flood_report_{area_id.replace('/', '_')}.html", "text/html",
                           **W)

    names = (["Flood timeline"] if is_live else []) + ["Impact", "Safer areas", "Priority zones", "Before and after"] \
        + ([] if is_live else ["Compare areas"]) + ["Model and method"]
    tabs = dict(zip(names, st.tabs(names)))
    if is_live:
        with tabs["Flood timeline"]:
            timeline_tab(meta, timeline)
    with tabs["Impact"]:
        impact_tab(meta, g, zone, key, regions)
    with tabs["Safer areas"]:
        st.write("Patches away from water, slightly raised and not steep. They are candidates to verify on the ground; access, "
                 "shelter, drinking water and land use are not checked.")
        if sites.empty:
            st.info("No area meets the current settings. Try lowering the minimum height or distance.")
        else:
            st.dataframe(sites.head(30).round(4), hide_index=True, **W)
            st.download_button("Download safer areas (CSV)", sites.to_csv(index=False), "safer_areas.csv")
    with tabs["Priority zones"]:
        st.write(f"Blocks of about {block_km:.1f} km, ranked by estimated people in flood water or high-risk cells. "
                 "This suggests where to look first.")
        if blocks.empty:
            st.info("No exposed population found.")
        else:
            topb = blocks.head(10).assign(block=lambda d: d.priority.astype(str))
            fig = px.bar(topb, x="block", y=["people_in_flood", "people_high_risk"], labels={"value": "Estimated people", "block": "Priority rank"})
            st.plotly_chart(theme.plotly_layout(fig), **W)
            st.dataframe(blocks.head(30).round(4), hide_index=True, **W)
            st.download_button("Download priority list (CSV)", blocks.to_csv(index=False), "priority.csv")
    with tabs["Before and after"]:
        st.write("Drag the slider. Blue is water detected before the flood; red is new flood water. Grey is terrain.")
        show_html(ex.slider_html(before_img, after_img), 700)
    if "Compare areas" in tabs:
        with tabs["Compare areas"]:
            compare_tab(settings, key)
    with tabs["Model and method"]:
        method_tab(meta)


# ---------------------------------------------------------------- routing between pages
if ss["active"]:
    try:
        dashboard(ss["active"])
    except FileNotFoundError:
        ss["active"] = None
        st.warning("That analysis is no longer saved.")
elif page == "Case studies":
    case_cards()
elif page == "Analyse a region":
    globe_page()
else:
    st.markdown("### Analyse your own satellite images")
    upload.render()
st.caption("Flood Analyzer · student research project · Sentinel data © Copernicus · imagery © Esri")
