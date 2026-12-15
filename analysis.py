"""Risk zones, candidate safer areas, priority blocks and A* routing on a ~100 m grid."""
import heapq
import math

import numpy as np
import pandas as pd
from scipy import ndimage

NODATA, LOWER, MODERATE, HIGH, FLOODED, WATER = range(6)
ZONE_NAMES = ["No data", "Lower exposure", "Moderate risk", "High risk", "New flood water",
              "Water before flood"]
ZONE_COLOURS = [(0, 0, 0, 0), (40, 170, 80, 110), (250, 210, 40, 140), (245, 130, 30, 170),
                (220, 30, 40, 200), (30, 100, 240, 200)]


def cell_size_km(bounds, shape):
    west, south, east, north = bounds
    lat = math.radians((south + north) / 2)
    dy = (north - south) / shape[0] * 110.8
    dx = (east - west) / shape[1] * 111.32 * math.cos(lat)
    return dy, dx


def to_cell(lat, lon, bounds, shape):
    west, south, east, north = bounds
    if not (south < lat < north and west < lon < east):
        return None
    return (min(int((north - lat) / (north - south) * shape[0]), shape[0] - 1),
            min(int((lon - west) / (east - west) * shape[1]), shape[1] - 1))


def to_latlon(r, c, bounds, shape):
    west, south, east, north = bounds
    return (north - (r + 0.5) / shape[0] * (north - south),
            west + (c + 0.5) / shape[1] * (east - west))


def risk_zones(flood, pre, valid, elev, bounds, near_km=0.5, far_km=2.0, low_m=2.0):
    """Returns zone classes, distance to nearest water (km) and height above that water (m)."""
    flooded = (flood >= 0.3) & (valid >= 0.5)
    water = (pre >= 0.5) & (valid >= 0.5) & ~flooded
    wet = flooded | water
    if wet.any():
        dist, (ir, ic) = ndimage.distance_transform_edt(
            ~wet, sampling=cell_size_km(bounds, flood.shape), return_indices=True)
        height = elev - elev[ir, ic]
    else:
        dist = np.full(flood.shape, np.inf)
        height = np.full(flood.shape, np.inf)
    zone = np.full(flood.shape, LOWER, np.uint8)
    zone[(dist <= near_km) | ((dist <= far_km) & (height < low_m))] = MODERATE
    zone[(dist <= near_km) & (height < low_m)] = HIGH
    zone[water] = WATER
    zone[flooded] = FLOODED
    zone[valid < 0.5] = NODATA
    return zone, dist, height


def safer_sites(zone, dist, height, slope, pop, bounds, min_dist=1.0, min_height=1.0,
                max_slope=5.0, min_km2=0.1):
    """Connected lower-exposure patches that are away from water, raised and not steep."""
    ok = (zone == LOWER) & (dist >= min_dist) & (height >= min_height) & (slope <= max_slope)
    lab, n = ndimage.label(ok, structure=np.ones((3, 3)))
    dy, dx = cell_size_km(bounds, zone.shape)
    keep = np.zeros(zone.shape, bool)
    rows = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        part = lab[sl] == i
        km2 = part.sum() * dy * dx
        if km2 < min_km2:
            continue
        keep[sl] |= part
        r, c = np.nonzero(part)
        r, c = r + sl[0].start, c + sl[1].start
        mid = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)   # a point inside the patch
        lat, lon = to_latlon(r[mid], c[mid], bounds, zone.shape)
        rows.append(dict(lat=lat, lon=lon, area_km2=km2,
                         height_above_water_m=float(np.median(height[r, c])),
                         km_to_water=float(np.median(dist[r, c])),
                         estimated_residents=float(pop[r, c].sum())))
    cols = ["lat", "lon", "area_km2", "height_above_water_m", "km_to_water", "estimated_residents"]
    table = pd.DataFrame(rows, columns=cols)
    table = table.sort_values(["area_km2", "height_above_water_m"], ascending=False).reset_index(drop=True)
    table.insert(0, "site", np.arange(1, len(table) + 1))
    return keep, table


def priority_blocks(zone, flood, pop, bounds, block=50):
    """Ranks blocks of about 5 km by the number of people in flooded or high-risk cells."""
    rows = []
    for r in range(0, zone.shape[0], block):
        for c in range(0, zone.shape[1], block):
            z, p = zone[r:r+block, c:c+block], pop[r:r+block, c:c+block]
            in_flood = float((p * flood[r:r+block, c:c+block]).sum())
            near = float(p[z == HIGH].sum())
            if in_flood + near < 1:
                continue
            lat, lon = to_latlon(r + z.shape[0] / 2 - 0.5, c + z.shape[1] / 2 - 0.5, bounds, zone.shape)
            rows.append(dict(lat=lat, lon=lon, people_in_flood=in_flood, people_high_risk=near,
                             flooded_share=float((z == FLOODED).mean())))
    cols = ["lat", "lon", "people_in_flood", "people_high_risk", "flooded_share"]
    t = pd.DataFrame(rows, columns=cols)
    t = t.assign(total=t.people_in_flood + t.people_high_risk).sort_values("total", ascending=False)
    t = t.drop(columns="total").reset_index(drop=True)
    t.insert(0, "priority", np.arange(1, len(t) + 1))
    return t


def astar(zone, goals, start, bounds, allow_flood=False, use_heuristic=True):
    """Cheapest route from start to the nearest goal cell.

    Cost = distance x risk multiplier. The heuristic is the straight-line distance to the
    nearest goal, which never overestimates because every multiplier is at least 1.
    With use_heuristic=False this is Dijkstra's algorithm.
    """
    mult = {LOWER: 1.0, MODERATE: 1.5, HIGH: 3.0}
    if allow_flood:
        mult[FLOODED] = 25.0
    cost = np.full(len(ZONE_NAMES), np.inf)
    for k, v in mult.items():
        cost[k] = v
    H, W = zone.shape
    if not goals.any() or not np.isfinite(cost[zone[start]]):
        return None
    dy, dx = cell_size_km(bounds, zone.shape)
    h = (ndimage.distance_transform_edt(~goals, sampling=(dy, dx)) if use_heuristic
         else np.zeros(zone.shape))
    step_cost = cost[zone].ravel().tolist()
    h, goal = h.ravel().tolist(), goals.ravel().tolist()
    moves = [(a, b, math.hypot(a * dy, b * dx)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    s = start[0] * W + start[1]
    best, parent, done = {s: 0.0}, {}, set()
    queue = [(h[s], s)]
    while queue:
        _, u = heapq.heappop(queue)
        if u in done:
            continue
        done.add(u)
        if goal[u]:
            path = [u]
            while path[-1] != s:
                path.append(parent[path[-1]])
            cells = [divmod(i, W) for i in reversed(path)]
            km = sum(math.hypot((a[0]-b[0]) * dy, (a[1]-b[1]) * dx) for a, b in zip(cells, cells[1:]))
            return dict(cells=cells, cost=best[u], km=km, expanded=len(done),
                        flooded_cells=sum(zone[x] == FLOODED for x in cells))
        r, c = divmod(u, W)
        for a, b, d in moves:
            nr, nc = r + a, c + b
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            v = nr * W + nc
            if step_cost[v] == math.inf:
                continue
            new = best[u] + d * step_cost[v]
            if new < best.get(v, math.inf):
                best[v], parent[v] = new, u
                heapq.heappush(queue, (new + h[v], v))
    return None
