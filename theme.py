"""Look and feel: blue and grey palette, layered paper-cut waves, cards and pills."""
import html

import streamlit as st

MIDNIGHT, DUSTY, MIST, NAVY, CREAM = "#1C2E4A", "#52677D", "#BDC4D4", "#0F1A2B", "#D1CFC9"
PAGE, CARD = "#E6E4DE", "#F6F4EE"
WATER, GOLD, CORAL, GREEN = "#3E8EDE", "#E2B75B", "#E5484D", "#2FBF71"


def wave_path(y, amp, period, width=2880, bottom=260):
    d = f"M0,{y} Q{period / 4},{y - amp} {period / 2},{y}"
    x = period / 2
    while x < width:
        x += period / 2
        d += f" T{x},{y}"
    return d + f" V{bottom} H0 Z"


def _waves(colours, bottom_colour):
    layers = [(70, 26, 520, 38, 0.55), (96, 24, 440, 30, 0.8), (124, 22, 380, 24, 0.9),
              (152, 20, 340, 19, 1.0)]
    out = []
    for i, ((y, amp, period, dur, op), col) in enumerate(zip(layers, colours)):
        shift = period * round(1440 / period)
        direction = "normal" if i % 2 == 0 else "reverse"
        out.append(f'<g class="wv" style="animation-duration:{dur}s;animation-direction:{direction};'
                   f'--shift:-{shift}px"><path d="{wave_path(y, amp, period)}" fill="{col}" opacity="{op}"/></g>')
    out.append(f'<path d="{wave_path(186, 14, 300, width=1440)}" fill="{bottom_colour}"/>')
    return "".join(out)


BOAT = ('<g class="boat"><path d="M0,0 L0,-62 L34,-8 Z" fill="#F6F4EE"/><path d="M-4,-4 L-4,-48 L-26,-8 Z" '
        'fill="#BDC4D4"/><path d="M-30,2 L38,2 L28,16 L-20,16 Z" fill="#E2B75B"/><rect x="-1" y="-70" '
        'width="2" height="12" fill="#F6F4EE"/></g>')


def hero(title, tagline, chips=(), compact=False):
    chips_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    svg = (f'<svg class="waves" viewBox="0 0 1440 200" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">'
           f'{_waves(["#52677D", "#3B526F", "#2A4262", "#1C2E4A"], PAGE)}</svg>')
    boat = f'<svg class="sail" viewBox="-40 -80 90 110" xmlns="http://www.w3.org/2000/svg">{BOAT}</svg>'
    cls = "hero compact" if compact else "hero"
    return (f'<div class="{cls}"><div class="hero-in"><div class="eyebrow">Sentinel-1 radar &middot; Sentinel-2 optical &middot; U-Net</div>'
            f'<h1>{html.escape(title)}</h1><p>{html.escape(tagline)}</p><div class="chips">{chips_html}</div></div>'
            f'{svg}{boat}</div>')


def pill(text, kind="blue"):
    return f'<span class="pill {kind}">{html.escape(text)}</span>'


def kpi(label, value, sub="", accent=WATER):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{value}</div>{sub_html}</div>')


def kpi_row(items, two=False):
    return f'<div class="kpis{" two" if two else ""}">' + "".join(items) + "</div>"


def card(inner, accent=WATER, extra_class=""):
    return f'<div class="card {extra_class}" style="--accent:{accent}">{inner}</div>'


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea {{font-family:'Nunito','Segoe UI',system-ui,sans-serif !important;}}
.stApp {{background:{PAGE};}}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbar"] {{display:none !important;}}
header[data-testid="stHeader"] {{background:transparent;height:0;}}
.block-container {{padding-top:1.1rem !important; max-width:1480px; padding-bottom:3rem;}}
h1,h2,h3,h4 {{color:{NAVY}; letter-spacing:-0.01em; font-weight:800 !important;}}
p, li, label, .stMarkdown {{color:{NAVY};}}
a {{color:#2F6DB5;}}

/* hero */
.hero {{position:relative;overflow:hidden;border-radius:26px;min-height:260px;
  background:radial-gradient(120% 140% at 15% 0%,#2E4468 0%,{MIDNIGHT} 45%,{NAVY} 100%);
  box-shadow:0 18px 40px rgba(15,26,43,.25);margin-bottom:18px;}}
.hero-in {{position:relative;z-index:3;padding:34px 40px 0 40px;max-width:760px;}}
.hero .eyebrow {{color:{MIST};font-weight:800;font-size:12.5px;letter-spacing:.14em;text-transform:uppercase;opacity:.9}}
.hero h1 {{color:#F6F4EE !important;font-size:3.1rem;margin:.25rem 0 .2rem;line-height:1.05;font-weight:900 !important}}
.hero p {{color:{MIST};font-size:1.08rem;font-weight:600;max-width:620px;margin:0 0 .7rem;}}
.hero.compact {{min-height:120px}} .hero.compact h1 {{font-size:2.1rem}} .hero.compact p, .hero.compact .chips {{display:none}}
.hero.compact .hero-in {{padding:16px 36px 0}} .hero.compact .waves {{height:120px}} .hero.compact .sail {{bottom:22px;width:56px}}
.hero .chips {{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:58px}}
.hero .chip {{padding:5px 12px;border-radius:999px;background:rgba(246,244,238,.12);border:1px solid rgba(189,196,212,.3);color:#F6F4EE;font-weight:700;font-size:12.5px}}
.waves {{position:absolute;left:0;right:0;bottom:-1px;width:100%;height:200px;z-index:2;overflow:visible}}
.wv {{animation:drift linear infinite;filter:drop-shadow(0 -3px 4px rgba(0,0,0,.28));}}
@keyframes drift {{from{{transform:translateX(0)}}to{{transform:translateX(var(--shift))}}}}
.sail {{position:absolute;right:7%;bottom:62px;width:92px;z-index:2;animation:bob 5.5s ease-in-out infinite;filter:drop-shadow(0 6px 6px rgba(0,0,0,.35))}}
@keyframes bob {{0%,100%{{transform:translateY(0) rotate(-2.5deg)}}50%{{transform:translateY(7px) rotate(2.5deg)}}}}

/* cards, kpis, pills */
.card {{background:{CARD};border-radius:18px;padding:16px 20px;box-shadow:0 6px 20px rgba(15,26,43,.08);border-left:7px solid var(--accent,{WATER});margin-bottom:12px}}
.card h3 {{margin:.1rem 0 .3rem;font-size:1.25rem}} .card p {{margin:.2rem 0;color:{DUSTY};font-weight:600}}
.kpis {{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:6px 0 18px}}
.kpi {{background:{CARD};border-radius:16px;padding:14px 16px 12px;border-left:6px solid var(--accent);box-shadow:0 5px 16px rgba(15,26,43,.08);transition:transform .18s, box-shadow .18s}}
.kpi:hover {{transform:translateY(-3px);box-shadow:0 12px 26px rgba(15,26,43,.16)}}
.kpi-label {{font-size:12px;font-weight:800;color:{DUSTY};letter-spacing:.06em;text-transform:uppercase}}
.kpi-value {{font-size:1.85rem;font-weight:900;color:{NAVY};line-height:1.15;margin-top:2px}}
.kpi-value small {{font-size:.95rem;color:{DUSTY};font-weight:800;margin-left:3px}}
.kpi-sub {{font-size:12.5px;color:{DUSTY};font-weight:700;margin-top:2px}}
.pill {{display:inline-block;padding:3px 11px;border-radius:999px;font-weight:800;font-size:12px;margin-right:6px;letter-spacing:.02em}}
.pill.blue {{background:#DCE7F6;color:#1E4E8C}} .pill.red {{background:#FBDCDD;color:#A52328}}
.pill.green {{background:#D4F1E1;color:#16703F}} .pill.gold {{background:#F7EACB;color:#7A5A12}}
.pill.grey {{background:#E1E4EA;color:#3B4A5F}}
.event {{display:grid;grid-template-columns:1.3fr 1fr 1fr 1fr;gap:18px;align-items:center}}
.event .big {{font-size:1.7rem;font-weight:900;color:{NAVY};line-height:1.1}}
.event .lab {{font-size:11.5px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:{DUSTY}}}
.event .val {{font-size:1.1rem;font-weight:800;color:{NAVY}}}
.event.v {{grid-template-columns:1fr 1fr;gap:12px 14px}} .event.v > div:first-child {{grid-column:1/-1}}
.event.v .big {{font-size:1.35rem}} .event.v .val {{font-size:1rem}}
.kpis.two {{grid-template-columns:1fr 1fr;gap:10px;margin:2px 0 12px}} .kpis.two .kpi {{padding:10px 12px 9px}}
.kpis.two .kpi-value {{font-size:1.35rem}} .kpis.two .kpi-label {{font-size:11px}} .kpis.two .kpi-sub {{font-size:11.5px}}
@media (max-width:900px){{.event{{grid-template-columns:1fr 1fr}}.hero h1{{font-size:2.2rem}}.sail{{display:none}}}}

/* case cards */
.case {{min-height:215px;background:{CARD};border-radius:20px;overflow:hidden;box-shadow:0 8px 24px rgba(15,26,43,.1);border-left:7px solid {WATER};padding:16px 18px;height:100%}}
.case h3 {{margin:0 0 4px;font-size:1.2rem}} .case .meta {{color:{DUSTY};font-weight:700;font-size:13px;margin-bottom:8px}}
.case .num {{font-size:1.5rem;font-weight:900;color:{NAVY}}}

/* streamlit widgets */
[data-testid="stButtonGroup"] button {{font-weight:800 !important;font-size:15.5px !important;padding:8px 22px !important;border-radius:14px !important;
  background:{CARD} !important;color:{DUSTY} !important;border:1px solid #C9C7C0 !important;transition:all .15s}}
[data-testid="stButtonGroup"] button p {{color:inherit !important;font-weight:800 !important}}
[data-testid="stButtonGroup"] button:hover {{color:{NAVY} !important;border-color:{WATER} !important;transform:translateY(-1px)}}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"], [data-testid="stButtonGroup"] button[aria-checked="true"] {{
  background:linear-gradient(135deg,{MIDNIGHT},#2A4262) !important;color:#F6F4EE !important;border-color:{MIDNIGHT} !important;box-shadow:0 6px 16px rgba(28,46,74,.35)}}
div[data-testid="stTabs"] button[data-baseweb="tab"] {{font-weight:800;font-size:15px;color:{DUSTY};padding:10px 16px;border-radius:12px 12px 0 0}}
div[data-testid="stTabs"] button[aria-selected="true"] {{color:{NAVY}}}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{background:{WATER};height:4px;border-radius:4px}}
.stButton > button, .stDownloadButton > button {{border-radius:12px;font-weight:800;border:1px solid {DUSTY}55;background:{CARD};color:{NAVY};transition:transform .15s, box-shadow .15s, background .15s}}
.stButton > button:hover, .stDownloadButton > button:hover {{transform:translateY(-2px);box-shadow:0 8px 18px rgba(15,26,43,.18);border-color:{WATER};color:{NAVY};background:#fff}}
.stButton > button[kind="primary"] {{background:linear-gradient(135deg,#3E8EDE,#2F6DB5);color:#fff;border:0}}
.stButton > button[kind="primary"]:hover {{color:#fff;background:linear-gradient(135deg,#4F9BE8,#3A78C2)}}
div[data-testid="stMetric"] {{background:{CARD};border-radius:14px;padding:10px 14px;box-shadow:0 4px 14px rgba(15,26,43,.07)}}
div[data-testid="stExpander"], div[data-testid="stPopover"] > div {{border-radius:14px}}
div[data-testid="stDataFrame"] {{border-radius:14px;overflow:hidden;box-shadow:0 4px 14px rgba(15,26,43,.07)}}
div[data-testid="stAlert"] {{border-radius:14px}}
.stToggle label p, .stCheckbox label p {{font-weight:700}}
iframe[title*="flood_globe"] {{border-radius:18px;box-shadow:0 14px 34px rgba(15,26,43,.28);border:0}}
.wavebar {{height:22px;margin:4px 0 14px;border-radius:12px;background:linear-gradient(90deg,{MIDNIGHT},{DUSTY} 55%,{MIST});opacity:.9}}
"""


def apply():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def plotly_layout(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Nunito, Segoe UI, sans-serif", color=NAVY),
                      legend=dict(orientation="h", y=1.12, x=0), colorway=[WATER, CORAL, GOLD, DUSTY, GREEN])
    fig.update_xaxes(gridcolor="#D5D3CC", zeroline=False)
    fig.update_yaxes(gridcolor="#D5D3CC", zeroline=False)
    return fig
