"""Terrain background, before/after slider and the downloadable area report."""
import base64
import html
import io

import numpy as np
from PIL import Image


def hillshade(elev, valid):
    gy, gx = np.gradient(elev)
    shade = np.clip(205 - 22 * (gx + gy), 130, 245)
    rgb = np.dstack([shade, shade, shade * 0.95])
    rgb[valid < 0.5] = 90
    return rgb.astype(np.uint8)


def paint(base, mask, colour):
    out = base.copy()
    out[mask] = colour
    return out


def data_uri(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def slider_html(before, after, size=620):
    return f"""
<div style="font-family:sans-serif;max-width:{size}px;margin:auto">
 <div style="position:relative;line-height:0">
  <img src="{data_uri(before)}" style="width:100%">
  <img id="after" src="{data_uri(after)}"
       style="position:absolute;left:0;top:0;width:100%;clip-path:inset(0 0 0 50%)">
  <div id="bar" style="position:absolute;top:0;bottom:0;left:50%;width:3px;background:#111"></div>
 </div>
 <input type="range" min="0" max="100" value="50" style="width:100%" aria-label="Compare before and after"
  oninput="document.getElementById('after').style.clipPath='inset(0 0 0 '+this.value+'%)';
           document.getElementById('bar').style.left=this.value+'%'">
 <div style="display:flex;justify-content:space-between;color:#888"><span>Before</span><span>During flood</span></div>
</div>"""


def report_html(title, facts, image, tables, notes):
    """tables: list of (heading, DataFrame). Open the file in a browser and print to save a PDF."""
    esc = html.escape
    fact_rows = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in facts)
    body = "".join(
        f"<h2>{esc(h)}</h2>" + (t.to_html(index=False, border=0, float_format=lambda x: f"{x:,.3f}")
                                if len(t) else "<p>None found.</p>")
        for h, t in tables)
    items = "".join(f"<li>{esc(n)}</li>" for n in notes)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{esc(title)}</title>
<style>body{{font-family:Arial,sans-serif;max-width:850px;margin:30px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #ccc;padding:5px 8px;text-align:left}}
img{{max-width:100%}}h2{{margin-top:26px}}</style></head><body>
<h1>{esc(title)}</h1><table>{fact_rows}</table>
<h2>Map</h2><img src="{data_uri(image)}" alt="Flood map"><p>Blue: water before the flood. Red: new flood water.</p>
{body}<h2>Limitations</h2><ul>{items}</ul></body></html>"""
