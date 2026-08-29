"""
End-to-end AI floorplan generation pipeline.

Ports Cells E (rejection sampling + validity) and F (apartment-style layout)
from the Colab notebook to a local CPU/GPU-agnostic module. All heavy lifting
goes through torch; if torch isn't available or the weights aren't on disk
we raise — callers must check `is_ready()` first.
"""

from __future__ import annotations
import copy
import math
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ml_models import load_models, models_available
from .constants import (ROOM_SIZE_RANGES, CORRIDOR_WIDTH_MIN,
                        CORRIDOR_WIDTH_MAX, ROOM_MAX_AREA, ROOM_MIN_AREA)


# ── Domain constants ──────────────────────────────────────────────────────────

# Non-uniform setbacks per professor's spec:
#   road  side : 2.0 m (6.56 ft)
#   side  walls: 1.2 m (3.94 ft)  — the two edges parallel to the road axis
#   back  side : 1.0 m (3.28 ft)  — the edge opposite the road
# (north = top of the plot; road assumed on the south unless otherwise stated)
SETBACK_ROAD = 6.56   # 2.0 metres on the road-facing side
SETBACK_SIDE = 3.94   # 1.2 metres on the two side edges
SETBACK_BACK = 3.28   # 1.0 metre on the edge opposite the road
ROAD_SIDE = "S"   # 'S','N','E','W' — which side faces the road
OUTER_MARGIN = 1.0      # legacy alias kept for any external callers
DEFAULT_PLOT_W = 40.0
DEFAULT_PLOT_H = 60.0


def get_setbacks(road_side: str = ROAD_SIDE):
    """Return (left, right, bottom, top) setback distances in feet.

    Three distinct values are used: the road edge gets SETBACK_ROAD, the edge
    directly opposite the road (the "back") gets SETBACK_BACK, and the two
    remaining "side" edges get SETBACK_SIDE.
    """
    # default: everything is a side wall
    left = right = bottom = top = SETBACK_SIDE
    if road_side == "S":
        bottom, top = SETBACK_ROAD, SETBACK_BACK
    elif road_side == "N":
        top, bottom = SETBACK_ROAD, SETBACK_BACK
    elif road_side == "W":
        left, right = SETBACK_ROAD, SETBACK_BACK
    elif road_side == "E":
        right, left = SETBACK_ROAD, SETBACK_BACK
    return left, right, bottom, top

MIN_DIMS = {
    "external_staircase": (7, 8),
    "foyer":           (6, 6),
    "master_bedroom":  (12, 12),
    "attached_bathroom": (5, 7),
    "bedroom":         (10, 10),
    "bedroom_01":      (10, 10),
    "bedroom_02":      (10, 10),
    "bedroom_03":      (10, 10),
    "living_room":     (14, 12),
    "kitchen":         (8, 10),
    "dining_room":     (10, 10),
    "common_bathroom": (5, 7),
    "pooja_room":      (5, 5),
    "study":           (8, 9),
    "balcony":         (5, 7),
    "staircase":       (8, 12),
    "utility_area":    (4, 5),
    "lift":            (3.6, 3.3),
}
MIN_AREA = {k: w * h for k, (w, h) in MIN_DIMS.items()}

# Cap how many of each class show up in a single plan
ROOM_RULES_MAX = {
    "bedroom": 3, "balcony": 2, "common_bathroom": 2, "dining_room": 1,
    "pooja_room": 1, "study": 1, "staircase": 1, "utility_area": 1,
    "living_room": 1, "kitchen": 1, "master_bedroom": 1,
}

CRITICAL_EDGES = [
    ("kitchen", "dining_room"),
    ("dining_room", "living_room"),
    ("kitchen", "living_room"),
    ("living_room", "master_bedroom"),
    ("master_bedroom", "common_bathroom"),
    ("living_room", "bedroom"),
    ("living_room", "balcony"),
    ("living_room", "pooja_room"),
    ("living_room", "staircase"),
]

CRITICAL_ROOMS = ["living_room", "kitchen", "master_bedroom", "common_bathroom"]


# ── Lazy singleton for models ────────────────────────────────────────────────

@dataclass
class _ModelBundle:
    gcn: object
    geo: object
    classes: list
    class_to_id: dict
    device: str


_bundle: Optional[_ModelBundle] = None


def is_ready() -> bool:
    return models_available()


def get_models() -> _ModelBundle:
    global _bundle
    if _bundle is None:
        gcn, geo, classes, device = load_models()
        _bundle = _ModelBundle(
            gcn=gcn,
            geo=geo,
            classes=classes,
            class_to_id={c: i for i, c in enumerate(classes)},
            device=device,
        )
    return _bundle


# ── Graph generation (Cell E v2: enforces criticals + room caps) ──────────────

def generate_graph_v2(target_rooms: int = 8, top_k: int = 1,
                       edge_threshold: float = 0.55):
    import torch
    bundle = get_models()
    gcn = bundle.gcn
    ALL_CLASSES = bundle.classes
    class_to_id = bundle.class_to_id
    device = bundle.device

    with torch.no_grad():
        z = torch.randn(target_rooms * 3, 16, device=device)
        node_logits, _ = gcn.decode(z)
        probs = torch.softmax(node_logits, dim=1).cpu().numpy()

    selected, classes, counts = [], [], {c: 0 for c in ALL_CLASSES}

    # Force the 4 critical rooms first
    for cls in CRITICAL_ROOMS:
        if cls in class_to_id:
            cid = class_to_id[cls]
            nid = int(np.argmax(probs[:, cid]))
            selected.append(nid)
            classes.append(cls)
            counts[cls] = counts.get(cls, 0) + 1
            probs[nid] = -1

    # Fill remaining slots greedily, respecting per-class caps
    while len(classes) < target_rooms:
        flat = probs.copy()
        for c, cnt in counts.items():
            cap = ROOM_RULES_MAX.get(c, 99)
            if cnt >= cap and c in class_to_id:
                flat[:, class_to_id[c]] = -1
        bi = np.unravel_index(np.argmax(flat), flat.shape)
        nid, cid = int(bi[0]), int(bi[1])
        if flat[nid, cid] < 0:
            break
        cls = ALL_CLASSES[cid]
        selected.append(nid)
        classes.append(cls)
        counts[cls] = counts.get(cls, 0) + 1
        probs[nid] = -1

    n = len(classes)
    with torch.no_grad():
        z = torch.randn(n, 16, device=device)
        _, edge_logits = gcn.decode(z)
        ep = torch.sigmoid(edge_logits).cpu().numpy()

    adj = np.zeros((n, n), dtype=int)

    # Critical edges
    for a, b in CRITICAL_EDGES:
        if a in classes and b in classes:
            i, j = classes.index(a), classes.index(b)
            adj[i][j] = adj[j][i] = 1

    # Top-k learned edges
    for i in range(n):
        s = ep[i].copy()
        s[i] = -1
        for j in np.argsort(s)[::-1][:top_k]:
            if s[j] > edge_threshold:
                adj[i][j] = adj[j][i] = 1

    return classes, adj


def graph_is_feasible(adj: np.ndarray) -> bool:
    """Cheap pre-filter: no node with >4 neighbours, total edges ≤12, no isolates."""
    deg = adj.sum(axis=1)
    if (deg > 4).any():
        return False
    if (deg == 0).any():
        return False
    if int(adj.sum() // 2) > 12:
        return False
    return True


# ── Geometry inference + repair ──────────────────────────────────────────────

def _to_input(room_names, adj):
    import torch
    bundle = get_models()
    n = len(room_names)
    x = torch.zeros(n, len(bundle.classes), device=bundle.device)
    for i, r in enumerate(room_names):
        x[i, bundle.class_to_id.get(r, 0)] = 1.0
    A = torch.tensor(adj, dtype=torch.float32, device=bundle.device)
    return x, A


def predict_geometry(room_names, adj, plot_w: float, plot_h: float):
    import torch
    bundle = get_models()
    x, A = _to_input(room_names, adj)
    with torch.no_grad():
        pred = bundle.geo(x, A).cpu().numpy()
    boxes = []
    for i, name in enumerate(room_names):
        cx, cy, w, h = pred[i]
        mw, mh = MIN_DIMS.get(name, (6, 6))
        rw = max(mw, w * plot_w * 0.7)
        rh = max(mh, h * plot_h * 0.6)
        rx = cx * plot_w - rw / 2
        ry = cy * plot_h - rh / 2
        rx = max(0.5, min(rx, plot_w - rw - 0.5))
        ry = max(0.5, min(ry, plot_h - rh - 0.5))
        boxes.append({"name": name, "x": rx, "y": ry, "w": rw, "h": rh})
    return boxes


def _overlap(a, b):
    return not (a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"] or
                a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"])


def graph_guided_repair(boxes, adj, plot_w, plot_h, iters: int = 600):
    """Two-phase force-directed repair: (1) push apart overlaps,
    (2) pull connected rooms together. Mutates boxes in place."""
    n = len(boxes)
    for it in range(iters):
        moved = 0
        # Phase 1: push apart
        for i in range(n):
            for j in range(i + 1, n):
                a, b = boxes[i], boxes[j]
                if _overlap(a, b):
                    ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                    oy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                    if ox < oy:
                        push = ox / 2 + 0.5
                        if a["x"] < b["x"]:
                            a["x"] -= push; b["x"] += push
                        else:
                            a["x"] += push; b["x"] -= push
                    else:
                        push = oy / 2 + 0.5
                        if a["y"] < b["y"]:
                            a["y"] -= push; b["y"] += push
                        else:
                            a["y"] += push; b["y"] -= push
                    for r in (a, b):
                        r["x"] = max(0.3, min(r["x"], plot_w - r["w"] - 0.3))
                        r["y"] = max(0.3, min(r["y"], plot_h - r["h"] - 0.3))
                    moved += 1

        # Phase 2: pull connected pairs that are far apart
        if it % 5 == 0:
            for i in range(n):
                for j in range(i + 1, n):
                    if not adj[i][j]:
                        continue
                    a, b = boxes[i], boxes[j]
                    dx = (b["x"] + b["w"] / 2) - (a["x"] + a["w"] / 2)
                    dy = (b["y"] + b["h"] / 2) - (a["y"] + a["h"] / 2)
                    dist = math.hypot(dx, dy)
                    if dist > (a["w"] + b["w"]) / 2 + 4:
                        step = 0.3
                        a["x"] += step * dx / max(dist, 1e-3)
                        a["y"] += step * dy / max(dist, 1e-3)
                        b["x"] -= step * dx / max(dist, 1e-3)
                        b["y"] -= step * dy / max(dist, 1e-3)
                        for r in (a, b):
                            r["x"] = max(0.3, min(r["x"], plot_w - r["w"] - 0.3))
                            r["y"] = max(0.3, min(r["y"], plot_h - r["h"] - 0.3))

        # Shrink offenders periodically
        if moved > 0 and it % 30 == 29:
            for r in boxes:
                r["w"] *= 0.95
                r["h"] *= 0.95
                mw, mh = MIN_DIMS.get(r["name"], (5, 5))
                r["w"] = max(mw, r["w"])
                r["h"] = max(mh, r["h"])

        if moved == 0 and it > 5:
            break
    return boxes


def _adjacency_ok_pair(a, b, tol: float = 4.0) -> bool:
    dx = max(0, max(a["x"], b["x"]) - min(a["x"] + a["w"], b["x"] + b["w"]))
    dy = max(0, max(a["y"], b["y"]) - min(a["y"] + a["h"], b["y"] + b["h"]))
    return math.hypot(dx, dy) <= tol


def check_validity(boxes, adj, plot_w: float, plot_h: float) -> dict:
    n = len(boxes)
    overlaps = sum(1 for i in range(n) for j in range(i + 1, n) if _overlap(boxes[i], boxes[j]))
    no_overlap = overlaps == 0
    inside = all(b["x"] >= 0 and b["y"] >= 0 and
                 b["x"] + b["w"] <= plot_w + 0.1 and
                 b["y"] + b["h"] <= plot_h + 0.1 for b in boxes)
    min_size = all(b["w"] * b["h"] >= MIN_AREA.get(b["name"], 25) - 2 for b in boxes)
    aspect_ok = all(max(b["w"] / b["h"], b["h"] / b["w"]) <= 3.5 for b in boxes)

    needed = satisfied = 0
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j]:
                needed += 1
                if _adjacency_ok_pair(boxes[i], boxes[j]):
                    satisfied += 1
    adj_ratio = (satisfied / needed) if needed else 1.0
    adj_ok = adj_ratio >= 0.6

    # connectivity
    if n == 0:
        connected = False
    else:
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for k in range(n):
                if adj[u][k] and k not in seen:
                    seen.add(k); stack.append(k)
        connected = len(seen) == n

    valid = no_overlap and inside and min_size and adj_ok and aspect_ok and connected
    return {
        "valid": valid,
        "no_overlap": no_overlap,
        "inside_boundary": inside,
        "min_size": min_size,
        "adjacency_ok": adj_ok,
        "adjacency_ratio": adj_ratio,
        "aspect_ok": aspect_ok,
        "connected": connected,
    }


# ── Apartment fit + corridor detection (Cell F) ───────────────────────────────

"""Vastu-preferred quadrant for each room class.

Coordinates: x grows east, y grows north. The inner buildable rectangle is
split into 4 quadrants and rooms are placed in the quadrant matching their
Vastu requirement before squarify packs each quadrant.
"""
VASTU_QUADRANT = {
    # SW quadrant (x small, y small) — heavy / private
    "master_bedroom":   "SW",
    "bedroom_01":       "SW",
    "staircase":        "SW",
    "external_staircase":"SW",
    # SE quadrant (x large, y small) — fire / cooking
    "kitchen":          "SE",
    "dining_room":      "SE",
    # NE quadrant (x large, y large) — light / sacred
    "pooja_room":       "NE",
    "living_room":      "NE",
    "balcony":          "NE",
    "study":            "NE",
    "foyer":            "NE",      # main entrance prefers N/NE/E
    # NW quadrant (x small, y large) — water / waste
    "common_bathroom":  "NW",
    "attached_bathroom":"NW",
    "utility_area":     "NW",
    "bedroom_02":       "NW",
    "bedroom_03":       "NW",
    # Generic
    "bedroom":          "SW",
}


def fit_to_inner_box(boxes, plot_w, plot_h, road_side: str = ROAD_SIDE,
                      margin: float | None = None):
    """Tile the inner rectangle 100% with rooms — no gaps, no overlaps.

    Rooms are grouped by their Vastu-preferred quadrant (NE/NW/SE/SW), then
    each quadrant is filled by a squarified treemap. This guarantees:
      - the entire inner box is covered (Space Usage = 100%)
      - kitchen lands in SE, master_bedroom in SW, etc. (high Vastu score)

    Setbacks are non-uniform: 2 ft on `road_side`, 1 ft on the other 3 sides.
    Passing `margin=` (legacy) overrides this with a uniform value.
    """
    if not boxes:
        return boxes
    boxes = copy.deepcopy(boxes)

    if margin is not None:
        left = right = bottom = top = margin
    else:
        left, right, bottom, top = get_setbacks(road_side)

    inner_x0 = left
    inner_y0 = bottom
    inner_w = plot_w - left - right
    inner_h = plot_h - bottom - top
    inner_area = inner_w * inner_h

    # 1. Compute target areas proportional to AI predictions
    weights = [max(b["w"] * b["h"], 1.0) for b in boxes]
    total_w = sum(weights)
    target_areas = [w * inner_area / total_w for w in weights]

    # 2. Group rooms by Vastu quadrant
    quadrant_buckets = {"NE": [], "NW": [], "SE": [], "SW": []}
    for i, b in enumerate(boxes):
        q = VASTU_QUADRANT.get(b["name"], "SW")
        quadrant_buckets[q].append((i, b["name"], target_areas[i]))

    # 3. Quadrant rectangles (split inner box 50/50 each way)
    half_w = inner_w / 2
    half_h = inner_h / 2
    quad_rects = {
        "SW": (inner_x0,           inner_y0,           half_w, half_h),
        "SE": (inner_x0 + half_w,  inner_y0,           half_w, half_h),
        "NW": (inner_x0,           inner_y0 + half_h,  half_w, half_h),
        "NE": (inner_x0 + half_w,  inner_y0 + half_h,  half_w, half_h),
    }

    # 4. If a quadrant is empty, donate its area to a non-empty neighbour
    # (otherwise we waste space and fail the 100% fill target).
    empty = [q for q, items in quadrant_buckets.items() if not items]
    for q in empty:
        donor = max(quadrant_buckets, key=lambda k: sum(a for _, _, a in quadrant_buckets[k]))
        if donor == q:
            continue
        qx, qy, qw, qh = quad_rects[q]
        dx, dy, dw, dh = quad_rects[donor]
        # Merge q's rectangle into donor's by extending along the shared edge
        if q[0] == donor[0]:        # same vertical half (e.g. SW+NW or SE+NE)
            quad_rects[donor] = (min(dx, qx), min(dy, qy), dw, dh + qh)
        elif q[1] == donor[1]:      # same horizontal half (e.g. SW+SE or NW+NE)
            quad_rects[donor] = (min(dx, qx), min(dy, qy), dw + qw, dh)
        else:
            # diagonal — just give donor everything (rare)
            quad_rects[donor] = (inner_x0, inner_y0, inner_w, inner_h)
        quad_rects[q] = (0, 0, 0, 0)

    # 5. Rescale each quadrant's room areas to exactly match its rectangle
    out = [None] * len(boxes)
    for q, items in quadrant_buckets.items():
        if not items:
            continue
        qx, qy, qw, qh = quad_rects[q]
        if qw <= 0 or qh <= 0:
            continue
        target_quad_area = qw * qh
        items_area = sum(a for _, _, a in items)
        scale = target_quad_area / max(items_area, 1e-6)
        # squarify wants descending order
        items_sorted = sorted(items, key=lambda t: -t[2])
        sizes = [a * scale for _, _, a in items_sorted]
        names = [n for _, n, _ in items_sorted]
        placed = _squarify(sizes, qx, qy, qw, qh)
        for k, (orig_idx, _, _) in enumerate(items_sorted):
            x, y, w, h = placed[k]
            out[orig_idx] = {"name": names[k], "x": x, "y": y, "w": w, "h": h}

    # Any rooms that somehow ended up unplaced (shouldn't happen) — drop them
    return [b for b in out if b is not None]


def _squarify(sizes, x, y, w, h):
    """Squarified treemap — returns list of (x, y, w, h) in input order."""
    rects = [None] * len(sizes)
    _squarify_rec(list(enumerate(sizes)), x, y, w, h, rects)
    return rects


def _squarify_rec(items, x, y, w, h, rects):
    """items = [(orig_idx, area), ...] sorted descending by area."""
    if not items:
        return
    if len(items) == 1:
        idx, _ = items[0]
        rects[idx] = (x, y, w, h)
        return

    total = sum(a for _, a in items)
    # Pick the row that improves aspect ratio
    row = []
    row_sum = 0.0
    best_score = float("inf")
    split_at = 1
    for k in range(1, len(items) + 1):
        row = items[:k]
        row_sum = sum(a for _, a in row)
        # Available short side
        short = min(w, h)
        long_side = max(w, h)
        if total <= 0:
            break
        row_long = row_sum / total * long_side
        # Worst aspect ratio in this row
        worst = max(
            max((row_long * row_long) / (a * long_side / row_sum + 1e-9),
                (a * long_side / row_sum + 1e-9) / (row_long * row_long + 1e-9))
            for _, a in row
        ) if short > 0 else float("inf")
        if worst < best_score:
            best_score = worst
            split_at = k
        else:
            break

    row = items[:split_at]
    rest = items[split_at:]
    row_sum = sum(a for _, a in row)

    # Lay out this row along the shorter side
    if w >= h:
        # vertical strip on the left of width row_w
        row_w = row_sum / total * w
        cy = y
        for orig_idx, area in row:
            rh = area / row_w if row_w > 0 else 0
            rects[orig_idx] = (x, cy, row_w, rh)
            cy += rh
        _squarify_rec(rest, x + row_w, y, w - row_w, h, rects)
    else:
        # horizontal strip on the bottom of height row_h
        row_h = row_sum / total * h
        cx = x
        for orig_idx, area in row:
            rw = area / row_h if row_h > 0 else 0
            rects[orig_idx] = (cx, y, rw, row_h)
            cx += rw
        _squarify_rec(rest, x, y + row_h, w, h - row_h, rects)


def detect_corridors(boxes, plot_w, plot_h, margin: float = OUTER_MARGIN,
                     grid_res: float = 1.0, min_corridor_area: float = 8.0):
    """Flood-fill empty interior cells, mark large empty regions as corridor boxes."""
    inner_x0, inner_y0 = margin, margin
    inner_x1, inner_y1 = plot_w - margin, plot_h - margin
    gx_count = max(1, int(round((inner_x1 - inner_x0) / grid_res)))
    gy_count = max(1, int(round((inner_y1 - inner_y0) / grid_res)))

    occupied = np.zeros((gx_count, gy_count), dtype=bool)
    for b in boxes:
        x0 = max(0, int(math.floor((b["x"] - inner_x0) / grid_res)))
        y0 = max(0, int(math.floor((b["y"] - inner_y0) / grid_res)))
        x1 = min(gx_count, int(math.ceil((b["x"] + b["w"] - inner_x0) / grid_res)))
        y1 = min(gy_count, int(math.ceil((b["y"] + b["h"] - inner_y0) / grid_res)))
        occupied[x0:x1, y0:y1] = True

    visited = np.zeros_like(occupied)
    corridors = []
    for i in range(gx_count):
        for j in range(gy_count):
            if occupied[i, j] or visited[i, j]:
                continue
            # BFS
            stack = [(i, j)]
            cells = []
            while stack:
                cx, cy = stack.pop()
                if 0 <= cx < gx_count and 0 <= cy < gy_count and \
                        not occupied[cx, cy] and not visited[cx, cy]:
                    visited[cx, cy] = True
                    cells.append((cx, cy))
                    stack.extend([(cx + 1, cy), (cx - 1, cy),
                                  (cx, cy + 1), (cx, cy - 1)])
            area = len(cells) * grid_res * grid_res
            if area >= min_corridor_area:
                xs = [c[0] for c in cells]; ys = [c[1] for c in cells]
                bx = inner_x0 + min(xs) * grid_res
                by = inner_y0 + min(ys) * grid_res
                bw = (max(xs) - min(xs) + 1) * grid_res
                bh = (max(ys) - min(ys) + 1) * grid_res
                corridors.append({"name": "internal_corridor",
                                  "x": bx, "y": by, "w": bw, "h": bh})
    return corridors


# ── Full pipeline with rejection sampling ─────────────────────────────────────

def _filter_rooms_to_spec(rooms_pred, adj_pred, required_rooms, optional_rooms):
    """Force the AI's room list to match the user's spec.

    `required_rooms` always go in (even if the VAE didn't pick them — we add
    placeholders). `optional_rooms` are also forced when selected by the user.
    Anything the VAE invented outside both lists is dropped. Returns
    (rooms, adj_matrix).
    """
    import numpy as np
    keep_idx = []
    rooms_out = []
    seen = set()
    # Pass 1: keep VAE-predicted rooms that are in required ∪ optional, no dupes
    allowed = set(required_rooms) | set(optional_rooms)
    for i, r in enumerate(rooms_pred):
        if r in allowed and r not in seen:
            keep_idx.append(i)
            rooms_out.append(r)
            seen.add(r)
    # Pass 2: append any requested rooms still missing (as synthetic nodes)
    requested = list(required_rooms) + list(optional_rooms)
    missing = [r for r in requested if r not in seen]
    rooms_out.extend(missing)

    n_old = len(rooms_pred)
    n_new = len(rooms_out)
    new_adj = np.zeros((n_new, n_new), dtype=int)
    # Copy adjacencies for kept nodes
    for a, oa in enumerate(keep_idx):
        for b, ob in enumerate(keep_idx):
            new_adj[a][b] = adj_pred[oa][ob]
    # Wire each newly-added missing room to the foyer/living_room as default
    n_kept = len(keep_idx)
    for k, r in enumerate(missing):
        idx = n_kept + k
        for hub in ("foyer", "living_room"):
            if hub in rooms_out:
                h = rooms_out.index(hub)
                new_adj[idx][h] = new_adj[h][idx] = 1
                break
    return rooms_out, new_adj


def _resolve_residual_overlaps(boxes, plot_w, plot_h, max_passes: int = 80):
    """Final guarantee that the RAW boxes don't visually overlap.

    Force-directed repair sometimes oscillates around minimum sizes. This
    pass shrinks the smaller of each overlapping pair on the dominant axis
    just enough to remove the overlap, then nudges it inside the plot.
    """
    n = len(boxes)
    for _ in range(max_passes):
        any_overlap = False
        for i in range(n):
            for j in range(i + 1, n):
                a, b = boxes[i], boxes[j]
                if not _overlap(a, b):
                    continue
                any_overlap = True
                ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                oy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                # shrink the smaller-area box along the cheaper axis
                target = a if a["w"] * a["h"] <= b["w"] * b["h"] else b
                if ox <= oy:
                    target["w"] = max(2.0, target["w"] - ox - 0.2)
                else:
                    target["h"] = max(2.0, target["h"] - oy - 0.2)
                target["x"] = max(0.3, min(target["x"], plot_w - target["w"] - 0.3))
                target["y"] = max(0.3, min(target["y"], plot_h - target["h"] - 0.3))
        if not any_overlap:
            break
    return boxes

def _close_raw_gaps(boxes, plot_w, plot_h, road_side: str = ROAD_SIDE,
                    step: float = 0.5, max_passes: int = 60,
                    allowed_names=None):
    """Expand each AI-predicted room in the 4 directions until it touches a
    neighbour or the inner buildable boundary. Relative positions stay the
    same, so the layout still looks like the AI's prediction — just without
    the white gaps. Improves Space Usage and Adjacency without becoming
    indistinguishable from the optimised plan.
    """
    if not boxes:
        return boxes
    left, right, bottom, top = get_setbacks(road_side)
    ix0, iy0 = left, bottom
    ix1, iy1 = plot_w - right, plot_h - top

    def free_in(direction, idx):
        """Maximum distance box idx can grow in `direction` before touching
        any other box or the inner boundary."""
        a = boxes[idx]
        ax0, ay0 = a["x"], a["y"]
        ax1, ay1 = ax0 + a["w"], ay0 + a["h"]
        if direction == "right":
            limit = ix1 - ax1
            for j, b in enumerate(boxes):
                if j == idx:
                    continue
                if b["y"] + b["h"] <= ay0 + 0.01 or b["y"] >= ay1 - 0.01:
                    continue
                if b["x"] >= ax1 - 0.01:
                    limit = min(limit, b["x"] - ax1)
            return max(0.0, limit)
        if direction == "left":
            limit = ax0 - ix0
            for j, b in enumerate(boxes):
                if j == idx:
                    continue
                if b["y"] + b["h"] <= ay0 + 0.01 or b["y"] >= ay1 - 0.01:
                    continue
                if b["x"] + b["w"] <= ax0 + 0.01:
                    limit = min(limit, ax0 - (b["x"] + b["w"]))
            return max(0.0, limit)
        if direction == "up":
            limit = iy1 - ay1
            for j, b in enumerate(boxes):
                if j == idx:
                    continue
                if b["x"] + b["w"] <= ax0 + 0.01 or b["x"] >= ax1 - 0.01:
                    continue
                if b["y"] >= ay1 - 0.01:
                    limit = min(limit, b["y"] - ay1)
            return max(0.0, limit)
        # down
        limit = ay0 - iy0
        for j, b in enumerate(boxes):
            if j == idx:
                continue
            if b["x"] + b["w"] <= ax0 + 0.01 or b["x"] >= ax1 - 0.01:
                continue
            if b["y"] + b["h"] <= ay0 + 0.01:
                limit = min(limit, ay0 - (b["y"] + b["h"]))
        return max(0.0, limit)

    def causes_overlap(idx):
        a = boxes[idx]
        for j, b in enumerate(boxes):
            if j == idx:
                continue
            if (a["x"] + a["w"] > b["x"] + 0.05 and
                b["x"] + b["w"] > a["x"] + 0.05 and
                a["y"] + a["h"] > b["y"] + 0.05 and
                b["y"] + b["h"] > a["y"] + 0.05):
                return True
        return False

    for _ in range(max_passes):
        grew = False
        # iterate small-to-large so tiny rooms get their share too
        order = sorted(range(len(boxes)), key=lambda i: boxes[i]["w"] * boxes[i]["h"])
        if allowed_names is not None:
            allowed = set(allowed_names)
            order = [i for i in order if boxes[i]["name"] in allowed]
        for idx in order:
            for direction in ("right", "up", "left", "down"):
                slack = free_in(direction, idx)
                if slack <= 0.05:
                    continue
                d = min(step, slack)
                snap = boxes[idx].copy()
                if direction == "right":
                    boxes[idx]["w"] += d
                elif direction == "left":
                    boxes[idx]["x"] -= d
                    boxes[idx]["w"] += d
                elif direction == "up":
                    boxes[idx]["h"] += d
                else:
                    boxes[idx]["y"] -= d
                    boxes[idx]["h"] += d
                if causes_overlap(idx):
                    boxes[idx] = snap          # revert — partial-overlap neighbour
                else:
                    grew = True
        if not grew:
            break
    return boxes

def _pin_staircase_to_corner(boxes, plot_w, plot_h):
    """Make sure the staircase sits on a plot edge (SW corner preferred).

    If the squarified layout placed `external_staircase`/`staircase` in the
    interior, swap its rectangle with the room currently nearest the SW
    corner. The swap preserves the 100% tiling.
    """
    if not boxes:
        return boxes
    stair_idx = next((i for i, b in enumerate(boxes)
                      if b["name"] in ("external_staircase", "staircase")), None)
    if stair_idx is None:
        return boxes
    s = boxes[stair_idx]
    touches_edge = (s["x"] <= 1.5 or s["y"] <= 1.5 or
                    s["x"] + s["w"] >= plot_w - 1.5 or
                    s["y"] + s["h"] >= plot_h - 1.5)
    if touches_edge:
        return boxes
    # Find the room closest to the SW corner (0,0) by its own corner
    best_j, best_d = None, float("inf")
    for j, b in enumerate(boxes):
        if j == stair_idx:
            continue
        d = b["x"] * b["x"] + b["y"] * b["y"]
        if d < best_d:
            best_d, best_j = d, j
    if best_j is None:
        return boxes
    # Swap rectangles (keep names with their original positions in the list)
    a, b = boxes[stair_idx], boxes[best_j]
    a["x"], b["x"] = b["x"], a["x"]
    a["y"], b["y"] = b["y"], a["y"]
    a["w"], b["w"] = b["w"], a["w"]
    a["h"], b["h"] = b["h"], a["h"]
    return boxes


def _pin_entry_rooms_to_road(boxes, plot_w, plot_h, road_side: str = ROAD_SIDE):
    """Force staircase and foyer to sit on the road edge (entry rule).

    Swap rectangles with whichever non-entry rooms currently sit closest to
    the road edge. Preserves 100% tiling because we only swap (x,y,w,h),
    not names. Also works for the AI side after gap-closure.
    """
    if not boxes:
        return boxes

    def dist_to_road(b):
        if road_side == "S":
            return b["y"]
        if road_side == "N":
            return plot_h - (b["y"] + b["h"])
        if road_side == "W":
            return b["x"]
        return plot_w - (b["x"] + b["w"])

    for entry_name in ("external_staircase", "foyer"):
        ei = next((i for i, b in enumerate(boxes) if b["name"] == entry_name), None)
        if ei is None:
            continue
        if dist_to_road(boxes[ei]) <= 1.5:
            continue                       # already on the road edge
        # find the closest non-entry room to the road that the entry can swap with
        candidates = [(dist_to_road(b), j) for j, b in enumerate(boxes)
                      if j != ei and b["name"] not in
                      ("external_staircase", "foyer", "internal_corridor")]
        if not candidates:
            continue
        candidates.sort()
        _, swap_j = candidates[0]
        a, b = boxes[ei], boxes[swap_j]
        a["x"], b["x"] = b["x"], a["x"]
        a["y"], b["y"] = b["y"], a["y"]
        a["w"], b["w"] = b["w"], a["w"]
        a["h"], b["h"] = b["h"], a["h"]
    return boxes


def _separate_bad_adjacencies(boxes):
    """Hard rules for pairs that must never share a direct wall.

    If a layout variant creates one of these direct adjacencies, swap the
    second room's rectangle with a safer room. Swapping rectangles preserves
    the no-overlap tiling.
    """
    def shares(a, b, tol=0.5, min_overlap=2.0):
        touching_v = abs((a["x"] + a["w"]) - b["x"]) < tol or \
                     abs((b["x"] + b["w"]) - a["x"]) < tol
        if touching_v:
            ov = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
            if ov >= min_overlap:
                return True
        touching_h = abs((a["y"] + a["h"]) - b["y"]) < tol or \
                     abs((b["y"] + b["h"]) - a["y"]) < tol
        if touching_h:
            ov = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            if ov >= min_overlap:
                return True
        return False

    rules = [
        # Move the foyer, not the kitchen, so kitchen stays beside utility.
        ("kitchen", "foyer", ["living_room", "balcony", "lift", "external_staircase", "dining_room"]),
        ("kitchen", "lift", ["foyer", "living_room", "balcony", "external_staircase", "dining_room"]),
        ("dining_room", "balcony", ["living_room", "study", "bedroom_02", "bedroom_01", "common_bathroom"]),
        ("master_bedroom", "foyer", ["living_room", "balcony", "lift", "dining_room"]),
        ("pooja_room", "attached_bathroom", ["master_bedroom", "dining_room", "living_room", "study"]),
        ("pooja_room", "common_bathroom", ["bedroom_02", "bedroom_01", "master_bedroom", "study"]),
    ]

    for first_name, second_name, preferred in rules:
        first_i = next((i for i, b in enumerate(boxes) if b["name"] == first_name), None)
        second_i = next((i for i, b in enumerate(boxes) if b["name"] == second_name), None)
        if first_i is None or second_i is None:
            continue
        if not shares(boxes[first_i], boxes[second_i]):
            continue

        fallback = [b["name"] for b in boxes
                    if b["name"] not in (first_name, second_name,
                                          "internal_corridor", "kitchen",
                                          "utility_area")]
        candidate_names = []
        for room_name in preferred + fallback:
            if room_name not in candidate_names:
                candidate_names.append(room_name)

        for room_name in candidate_names:
            swap_i = next((i for i, b in enumerate(boxes) if b["name"] == room_name), None)
            if swap_i is None or swap_i in (first_i, second_i):
                continue
            # Candidate rectangle must be large enough for the second room.
            candidate_area = boxes[swap_i]["w"] * boxes[swap_i]["h"]
            if candidate_area < ROOM_MIN_AREA.get(second_name, 0):
                continue
            trial = [dict(b) for b in boxes]
            a, b = trial[second_i], trial[swap_i]
            a["x"], b["x"] = b["x"], a["x"]
            a["y"], b["y"] = b["y"], a["y"]
            a["w"], b["w"] = b["w"], a["w"]
            a["h"], b["h"] = b["h"], a["h"]
            if not shares(trial[first_i], trial[second_i]):
                boxes[:] = trial
                break
    return boxes


def _force_break_foyer_kitchen_wall(boxes):
    """Last-resort hard constraint: foyer and kitchen must not share a wall.

    If swaps cannot fix it (common after rotating to E/N roads), slightly
    shorten the foyer along the shared edge. This creates a tiny lobby gap,
    which is architecturally better than kitchen opening from the foyer.
    """
    f = next((b for b in boxes if b["name"] == "foyer"), None)
    k = next((b for b in boxes if b["name"] == "kitchen"), None)
    if not f or not k:
        return boxes

    min_overlap = 2.0
    # vertical shared wall
    if abs((f["x"] + f["w"]) - k["x"]) < 0.75:
        ov = min(f["y"] + f["h"], k["y"] + k["h"]) - max(f["y"], k["y"])
        if ov >= min_overlap:
            f["w"] = max(3.0, f["w"] - (ov + 0.75))
    elif abs((k["x"] + k["w"]) - f["x"]) < 0.75:
        ov = min(f["y"] + f["h"], k["y"] + k["h"]) - max(f["y"], k["y"])
        if ov >= min_overlap:
            trim = ov + 0.75
            f["x"] += trim
            f["w"] = max(3.0, f["w"] - trim)
    # horizontal shared wall
    elif abs((f["y"] + f["h"]) - k["y"]) < 0.75:
        ov = min(f["x"] + f["w"], k["x"] + k["w"]) - max(f["x"], k["x"])
        if ov >= min_overlap:
            f["h"] = max(3.0, f["h"] - (ov + 0.75))
    elif abs((k["y"] + k["h"]) - f["y"]) < 0.75:
        ov = min(f["x"] + f["w"], k["x"] + k["w"]) - max(f["x"], k["x"])
        if ov >= min_overlap:
            trim = ov + 0.75
            f["y"] += trim
            f["h"] = max(3.0, f["h"] - trim)
    return boxes


def _cap_utility_area(boxes):
    """Utility must never be larger than kitchen. If it is, shrink utility
    along its longer dimension while keeping it in the same corner. This may
    leave a small service void, but avoids the absurd utility>kitchen case.
    """
    kitchen = next((b for b in boxes if b["name"] == "kitchen"), None)
    utility = next((b for b in boxes if b["name"] == "utility_area"), None)
    if not kitchen or not utility:
        return boxes
    max_area = kitchen["w"] * kitchen["h"] * 0.85
    util_area = utility["w"] * utility["h"]
    if util_area <= max_area:
        return boxes
    scale = (max_area / max(util_area, 1e-6)) ** 0.5
    # Anchor to its current bottom-left so it still touches the same edge.
    utility["w"] *= scale
    utility["h"] *= scale
    return boxes


def _enforce_room_shape_limits(boxes):
    """Final architectural clamp for room geometry.

    - Non-corridor rooms should follow the golden-ratio rule: longer side
      <= 1.618 * shorter side.
    - Rooms must not exceed ROOM_MAX_AREA, except balcony, which intentionally
      may absorb leftover space per guide note.

    This may leave small voids, but that is preferable to impossible rooms
    such as 3 ft x 35 ft utility spaces.
    """
    phi = 1.618
    for b in boxes:
        if b["name"] == "internal_corridor":
            continue
        # Golden ratio aspect clamp
        if b["w"] > b["h"] * phi:
            b["w"] = b["h"] * phi
        elif b["h"] > b["w"] * phi:
            b["h"] = b["w"] * phi

        # Max area clamp (balcony has no fixed max)
        if b["name"] != "balcony":
            max_area = ROOM_MAX_AREA.get(b["name"])
            if max_area:
                area = b["w"] * b["h"]
                if area > max_area:
                    scale = (max_area / area) ** 0.5
                    b["w"] *= scale
                    b["h"] *= scale
    return boxes


def _clamp_compact_rooms(boxes):
    """Clamp compact/service rooms to their guide-table dimensions.

    This targets only rooms that should never become large strips. Main rooms
    (living/bedrooms/dining/kitchen/balcony) remain as tiled areas.
    """
    compact = {"utility_area", "common_bathroom", "attached_bathroom",
               "pooja_room", "lift", "foyer"}
    for b in boxes:
        if b["name"] not in compact:
            continue
        (wlo, whi), (hlo, hhi) = ROOM_SIZE_RANGES.get(b["name"], ((0, 99), (0, 99)))
        b["w"] = min(max(b["w"], wlo), whi)
        b["h"] = min(max(b["h"], hlo), hhi)
    return boxes


def _trim_corridor_to_rooms(boxes):
    """A corridor should not dead-end into empty/boundary space. Trim the
    corridor so both ends lie within spans where rooms touch its sides.
    """
    c = next((b for b in boxes if b["name"] == "internal_corridor"), None)
    if not c:
        return boxes

    vertical = c["h"] >= c["w"]
    intervals = []
    if vertical:
        left_x = c["x"]
        right_x = c["x"] + c["w"]
        for b in boxes:
            if b is c or b["name"] == "internal_corridor":
                continue
            touches_left = abs((b["x"] + b["w"]) - left_x) < 0.75
            touches_right = abs(b["x"] - right_x) < 0.75
            if touches_left or touches_right:
                y0 = max(c["y"], b["y"])
                y1 = min(c["y"] + c["h"], b["y"] + b["h"])
                if y1 - y0 >= 2.0:
                    intervals.append((y0, y1))
        if intervals:
            new_y0 = min(i[0] for i in intervals)
            new_y1 = max(i[1] for i in intervals)
            c["y"] = new_y0
            c["h"] = max(2.5, new_y1 - new_y0)
    else:
        bottom_y = c["y"]
        top_y = c["y"] + c["h"]
        for b in boxes:
            if b is c or b["name"] == "internal_corridor":
                continue
            touches_bottom = abs((b["y"] + b["h"]) - bottom_y) < 0.75
            touches_top = abs(b["y"] - top_y) < 0.75
            if touches_bottom or touches_top:
                x0 = max(c["x"], b["x"])
                x1 = min(c["x"] + c["w"], b["x"] + b["w"])
                if x1 - x0 >= 2.0:
                    intervals.append((x0, x1))
        if intervals:
            new_x0 = min(i[0] for i in intervals)
            new_x1 = max(i[1] for i in intervals)
            c["x"] = new_x0
            c["w"] = max(2.5, new_x1 - new_x0)
    return boxes


def _extend_pooja_towards_bedroom2(boxes):
    """Guide tweak: when pooja is the top strip, extend it left until it
    touches the corridor/Bedroom-2 side visually. This keeps pooja on top
    but makes it read connected to the left private side instead of floating
    only above master.
    """
    pooja = next((b for b in boxes if b["name"] == "pooja_room"), None)
    bed2 = next((b for b in boxes if b["name"] == "bedroom_02"), None)
    corridor = next((b for b in boxes if b["name"] == "internal_corridor"), None)
    if not pooja or not bed2 or not corridor:
        return boxes
    # Only act if pooja is above bed2/corridor band.
    if pooja["y"] < bed2["y"]:
        return boxes
    target_x = corridor["x"]
    if pooja["x"] <= target_x + 0.1:
        return boxes
    extra = pooja["x"] - target_x
    pooja["x"] = target_x
    pooja["w"] += extra
    return boxes


# ── Perimeter-ring rule-based layout ─────────────────────────────────────────
# Rule: every room must sit on an outer wall. The plan is laid out as four
# perimeter strips (S=road, W, N, E) wrapped around a central corridor
# rectangle. Rooms are routed to a strip by Vastu zone, then each strip is
# filled proportionally to ROOM_SIZE_RANGES. Output is non-overlapping and
# tiles the inner buildable rectangle 100%.

# Three structurally different perimeter-ring variants. Each is a
# (room_side_map, side_order_map) pair, all still Vastu-correct on the
# critical corners (kitchen SE, master SW, pooja NE, staircase road-edge).
#
# Variant 0 — Living on East, all bedrooms on West (compact private wing)
# All three variants share the same "good adjacency" backbone:
#   - kitchen ↔ dining ↔ living are STACKED on the East column so dining
#     touches kitchen AND living (foyer is never next to dining).
#   - Common washroom sits in the MIDDLE of the West column so it never
#     ends up vertically aligned with the pooja in the N strip.
#   - Foyer's only neighbours are staircase / lift / balcony (entry zone).
# Variants differ in WHERE living, pooja and the wide bedroom wing sit,
# which moves the corridor and changes the plan structurally.
_LAYOUT_VARIANTS = [
    # ── Variant 0 — "Living next to Foyer" ──
    # Foyer opens directly into Living (HIGH adjacency). Kitchen+dining+
    # utility stacked together at the NE/E (kitchen + utility share a wall).
    # Bedrooms stay on the West wing; pooja NE corner.
    # Corridor is VERTICAL (between W bedrooms and E public block).
    {
        "orientation": "V",        # corridor runs north-south
        "side": {
            "external_staircase": "S", "lift": "S", "foyer": "S",
            "balcony": "S",        # balcony at SW corner road edge
            "living_room": "S",    # LIVING on the south strip next to foyer
            "kitchen": "E", "dining_room": "E", "utility_area": "E",
            "pooja_room": "N", "study": "N", "bedroom_03": "N",
            "master_bedroom": "W", "attached_bathroom": "W",
            "bedroom_01": "W", "bedroom_02": "W",
            "common_bathroom": "W",
        },
        "order": {
            "S": ["external_staircase", "foyer", "living_room",
                  "balcony", "lift"],
            # E column south→north: kitchen → utility → dining → ...
            # so kitchen + utility share a wall AND kitchen is in SE.
            "E": ["kitchen", "utility_area", "dining_room"],
            "N": ["bedroom_03", "study", "pooja_room"],
            "W": ["master_bedroom", "attached_bathroom", "bedroom_01",
                  "common_bathroom", "bedroom_02"],
        },
        "south_h":  (10.5, 12.5),  # deeper south so living fits
        "north_h":  (7.0, 8.5),
        "west_frac":(0.45, 0.52),
    },

    # ── Variant 1 — "Horizontal Corridor" ──
    # Plot is split into a SOUTH public band (foyer + living + dining), an
    # EAST service column (balcony buffer → kitchen → utility), a HORIZONTAL
    # corridor across the middle, and a NORTH private band. Kitchen is never
    # directly beside the foyer or sitting on the front door.
    {
        "orientation": "H",        # corridor runs east-west
        "side": {
            "external_staircase": "S", "lift": "S", "foyer": "S",
            "living_room": "S", "dining_room": "S",
            "balcony": "E", "kitchen": "E", "utility_area": "E",
            "master_bedroom": "N", "attached_bathroom": "N",
            "bedroom_01": "N", "bedroom_02": "N", "bedroom_03": "N",
            "common_bathroom": "N", "pooja_room": "N", "study": "N",
        },
        "order": {
            # West-to-East along the south band — staircase → foyer →
            # living → dining. Kitchen is in the E service column.
            "S": ["external_staircase", "foyer", "living_room",
                "dining_room", "lift"],
            # Bottom-to-top in the E column: balcony buffers the road edge,
            # then kitchen, then utility.
            "E": ["balcony", "kitchen", "utility_area"],
            # West-to-East along the north band — master SW-ish, common
            # bath middle (away from pooja), bedrooms, pooja NE corner.
            "N": ["master_bedroom", "attached_bathroom", "bedroom_01",
                  "common_bathroom", "bedroom_02", "bedroom_03",
                  "study", "pooja_room"],
        },
        "south_h":  (16.0, 20.0),  # tall south band for kitchen/living depth
        "north_h":  (16.0, 22.0),
        "west_frac":(0.50, 0.50),  # unused in H mode
    },

    # ── Variant 2 — "Public North with corner kitchen" ──
    # Living + balcony in the NORTH band (north-facing light), kitchen at
    # SE corner with utility next to it on East, dining bridges kitchen
    # and living vertically. Pooja NE corner adjacent to living.
    {
        "orientation": "V",
        "side": {
            "external_staircase": "S", "lift": "S", "foyer": "S",
            "balcony": "N",        # balcony NE corner with living
            "kitchen": "E", "utility_area": "E", "dining_room": "E",
            "living_room": "N", "pooja_room": "N", "study": "N",
            "master_bedroom": "W", "attached_bathroom": "W",
            "bedroom_01": "W", "bedroom_02": "W", "bedroom_03": "W",
            "common_bathroom": "W",
        },
        "order": {
            "S": ["external_staircase", "foyer", "lift"],
            # kitchen SE corner, utility just above, dining brings public
            # connection up to living in the N band
            "E": ["kitchen", "utility_area", "dining_room"],
            "N": ["living_room", "study", "balcony", "pooja_room"],
            "W": ["master_bedroom", "attached_bathroom", "bedroom_01",
                  "common_bathroom", "bedroom_02", "bedroom_03"],
        },
        "south_h":  (7.0, 8.5),
        "north_h":  (12.0, 14.0),
        "west_frac":(0.35, 0.42),  # corridor toward west (bedrooms slim)
    },
]


def _room_target_size(name: str, rng: random.Random):
    (wlo, whi), (hlo, hhi) = ROOM_SIZE_RANGES.get(name, ((8, 11), (8, 11)))
    return rng.uniform(wlo, whi), rng.uniform(hlo, hhi)


def _soft_room_area(name: str, rng: random.Random) -> float:
    """Preferred area from guide dimensions.

    The guide table is a soft architectural range, not an absolute hard cap.
    We sample inside it, then allow +/- 18% flexibility so the tiler can
    adapt to different plot sizes without absurdly rigid layouts.
    """
    w, h = _room_target_size(name, rng)
    flex = rng.uniform(0.82, 1.18)
    return max(12.0, w * h * flex)


def perimeter_ring_layout(rooms, plot_w, plot_h, road_side: str = ROAD_SIDE,
                          seed: int = 0):
    """Stable architectural template for the optimised plan.

    Flow is fixed and readable:
      road -> staircase / foyer / living(+balcony) -> corridor -> rooms.

    Important hard rules built into the geometry:
      - kitchen is never on the road/front band and never touches foyer
      - utility is stacked directly with kitchen
      - dining touches kitchen and living
      - bedrooms are on the private west wing
      - corridor ends against rooms, not empty boundary space

    Two variants are produced: vertical corridor (most plans) and horizontal
    corridor (one plan), selected by seed. Both are tiled without gaps.
    """
    rng = random.Random(seed)
    rooms = list(rooms)
    if not rooms:
        return []

    # For E/W roads we build the south-road template in a swapped coordinate
    # system (H x W) and then rotate it into the actual W x H plot. A 90°
    # rotation swaps dimensions; without this, rooms spill outside the plot.
    layout_w = plot_h if road_side in ("E", "W") else plot_w
    layout_h = plot_w if road_side in ("E", "W") else plot_h

    left, right, bottom, top = get_setbacks("S")
    ix0, iy0 = left, bottom
    iw = layout_w - left - right
    ih = layout_h - bottom - top

    room_set = set(rooms)
    bedroom_count = sum(1 for r in rooms if r.startswith("bedroom_"))
    aspect_bucket = 0 if plot_h / max(plot_w, 1e-6) >= 1.35 else 1
    option_score = (
        bedroom_count
        + (2 if "study" in room_set else 0)
        + (3 if "lift" in room_set else 0)
        + (1 if "pooja_room" in room_set else 0)
        + {"S": 0, "E": 1, "N": 2, "W": 3}.get(road_side, 0)
        + aspect_bucket
        + seed
    )
    variant_id = option_score % 3

    if variant_id == 1:
        placed = _clean_horizontal_template(rooms, ix0, iy0, iw, ih, rng)
    else:
        placed = _clean_vertical_template(rooms, ix0, iy0, iw, ih, rng,
                                          variant=variant_id)

    # 8. Rotate the layout for non-south road sides
    if road_side != "S":
        placed = _rotate_layout(placed, plot_w, plot_h, road_side)

    return placed


def _clean_vertical_template(rooms, ix0, iy0, iw, ih, rng, variant=0):
    """Gapless vertical-corridor template.

    South row: staircase | foyer | living | balcony (road edge)
    West wing above south row: bedrooms/common wash
    Centre: vertical corridor ending between south row and north rooms
    East wing above south row: kitchen/utility/dining/pooja + master suite
    """
    have = set(rooms)
    south_h = 9.0 if variant == 0 else 8.0
    if south_h > ih * 0.45:
        south_h = max(4.5, ih * 0.38)
    corridor_w = 3.6
    west_frac = 0.48 if variant == 0 else 0.58
    west_w = (iw - corridor_w) * west_frac
    # Private wing should not be too wide; otherwise washrooms become
    # horizontal strips. Extra width goes to the east public/service wing.
    west_w = min(west_w, 12.0)
    east_w = iw - west_w - corridor_w
    west_x = ix0
    corr_x = west_x + west_w
    east_x = corr_x + corridor_w
    upper_y = iy0 + south_h
    upper_h = ih - south_h

    placed = []

    def present(order):
        return [r for r in order if r in have]

    # South row: no bedrooms, no kitchen. Foyer and living always adjacent,
    # but balcony/lift may move around them so entry frontage is not identical
    # for every plot/input.
    south_orders = [
        ["external_staircase", "foyer", "living_room", "lift", "balcony"],
        ["external_staircase", "lift", "foyer", "living_room", "balcony"],
        ["external_staircase", "balcony", "foyer", "living_room", "lift"],
    ]
    south_rooms = present(south_orders[variant % len(south_orders)])
    if south_rooms:
        _fill_horizontal(south_rooms, ix0, iy0, iw, south_h, rng, placed)

    # West/private wing: bedroom order changes by variant so Bedroom 1/2/3
    # do not always occupy the same slot.
    west_orders = [
        ["bedroom_01", "common_bathroom", "bedroom_02", "bedroom_03"],
        ["bedroom_02", "common_bathroom", "bedroom_01", "bedroom_03"],
        ["bedroom_03", "bedroom_01", "common_bathroom", "bedroom_02"],
    ]
    private_rooms = present(west_orders[variant % len(west_orders)])

    # East wing: kitchen + utility always remain adjacent, but dining/pooja/
    # master/attached-wash swap upper slots by variant. Pooja is never placed
    # directly beside a washroom; master or dining buffers it.
    east_orders = [
        # pooja in service/public wing, top side
        ["kitchen", "utility_area", "dining_room", "attached_bathroom",
         "master_bedroom", "pooja_room", "study"],
        # pooja removed from service wing; it will be inserted in private wing
        ["kitchen", "utility_area", "dining_room",
         "master_bedroom", "attached_bathroom", "study"],
        # mirrored service wing; pooja removed from service wing
        ["utility_area", "kitchen", "dining_room", "attached_bathroom",
         "master_bedroom", "study"],
    ]
    service_rooms = present(east_orders[variant % len(east_orders)])

    # If this variant removes pooja from service wing, place it in the
    # private/living side order so it visibly swaps position across plans.
    if "pooja_room" in have and "pooja_room" not in service_rooms:
        if variant % 3 == 1:
            # bedroom-side pooja, before bedroom_01
            private_rooms = ["pooja_room"] + private_rooms
        else:
            # bedroom-side pooja, after common wash / before bedroom_02
            insert_at = min(2, len(private_rooms))
            private_rooms = private_rooms[:insert_at] + ["pooja_room"] + private_rooms[insert_at:]

    # True slot replacement: in variant 2, mirror the wings so kitchen/service
    # move to the LEFT and private bedrooms move to the RIGHT. This is the
    # visible "room replacement" behaviour the guide is asking for.
    service_on_left = (variant % 3 == 2)
    if service_on_left:
        if service_rooms:
            _fill_vertical(service_rooms, west_x, upper_y, west_w, upper_h, rng, placed)
        if private_rooms:
            _fill_vertical(private_rooms, east_x, upper_y, east_w, upper_h, rng, placed)
    else:
        if private_rooms:
            _fill_vertical(private_rooms, west_x, upper_y, west_w, upper_h, rng, placed)
        if service_rooms:
            _fill_vertical(service_rooms, east_x, upper_y, east_w, upper_h, rng, placed)

    placed.append({"name": "internal_corridor", "x": corr_x, "y": upper_y,
                   "w": corridor_w, "h": upper_h})
    return placed


def _clean_horizontal_template(rooms, ix0, iy0, iw, ih, rng):
    """Gapless horizontal-corridor template.

    South band: staircase | foyer | living | dining
    East service column: balcony | kitchen | utility
    Middle: horizontal corridor
    North band: master/baths/bedrooms/pooja
    """
    have = set(rooms)
    service_w = 9.0
    band_w = iw - service_w
    corridor_h = min(3.4, max(2.2, ih * 0.14))
    remaining_h = max(ih - corridor_h, 1.0)
    # On small plots, scale bands proportionally instead of using fixed
    # 15/16 ft depths which can spill outside after E/W rotation.
    south_h = remaining_h * 0.48
    north_h = remaining_h - south_h

    placed = []
    def present(order):
        return [r for r in order if r in have]

    choice = int(rng.random() * 3)
    south_orders = [
        ["external_staircase", "foyer", "living_room", "dining_room", "lift"],
        ["external_staircase", "lift", "foyer", "living_room", "dining_room"],
        ["external_staircase", "foyer", "living_room", "lift", "dining_room"],
    ]
    south_rooms = present(south_orders[choice % len(south_orders)])
    service_on_left = (choice % 2 == 1)
    band_x = ix0 + service_w if service_on_left else ix0
    service_x = ix0 if service_on_left else ix0 + band_w
    if south_rooms:
        _fill_horizontal(south_rooms, band_x, iy0, band_w, south_h, rng, placed)

    # Utility touches kitchen; balcony can move top/bottom and absorb leftover
    # service-column space (guide note: balcony has no fixed max).
    service_orders = [
        ["utility_area", "kitchen", "balcony"],
        ["balcony", "kitchen", "utility_area"],
        ["kitchen", "utility_area", "balcony"],
    ]
    service_rooms = present(service_orders[choice % len(service_orders)])
    if service_rooms:
        _fill_vertical(service_rooms, service_x, iy0, service_w, ih, rng, placed)

    placed.append({"name": "internal_corridor", "x": band_x, "y": iy0 + south_h,
                   "w": band_w, "h": corridor_h})

    north_orders = [
        ["master_bedroom", "attached_bathroom", "bedroom_01",
         "common_bathroom", "bedroom_02", "bedroom_03", "study", "pooja_room"],
           # pooja before bedroom cluster
           ["master_bedroom", "attached_bathroom", "pooja_room", "bedroom_01",
            "common_bathroom", "bedroom_02", "bedroom_03", "study"],
        ["bedroom_02", "common_bathroom", "bedroom_01",
         "master_bedroom", "attached_bathroom", "study", "pooja_room"],
    ]
    north_rooms = present(north_orders[choice % len(north_orders)])
    if north_rooms:
        areas = []
        for n in north_rooms:
            areas.append(_soft_room_area(n, rng))
        rects = _squarify(areas, band_x, iy0 + south_h + corridor_h,
                          band_w, north_h)
        for n, (x, y, w, h) in zip(north_rooms, rects):
            placed.append({"name": n, "x": x, "y": y, "w": w, "h": h})
    return placed


def _allocate_sizes(names, total, axis_w, rng, axis: str):
    """Distribute `total` length across `names` along one axis (h-strip:
    axis='w', other dim = strip_h = axis_w; v-strip: axis='h', other dim =
    strip_w = axis_w). Respects ROOM_MAX_AREA so no single small room eats
    the entire strip (e.g. lone pooja won't become 400 sqft)."""
    targets = []
    for n in names:
        w, h = _room_target_size(n, rng)
        t = w if axis == "w" else h
        if n in ("attached_bathroom", "common_bathroom", "utility_area",
                 "pooja_room", "lift"):
            t *= 0.75
        if n == "master_bedroom":
            t *= 1.25                          # ensure master ≥ other bedrooms
        targets.append(max(3.0, t))

    caps = []
    for n in names:
        # Two-fold cap: (a) area / strip_thickness  and  (b) hard dimension
        # upper-bound from ROOM_SIZE_RANGES so a tiny room can't span the
        # whole strip even when it's the only one in it.
        max_area = ROOM_MAX_AREA.get(n, 250)
        area_cap = max_area / max(axis_w, 1e-3)
        (wlo, whi), (hlo, hhi) = ROOM_SIZE_RANGES.get(n, ((20, 20), (20, 20)))
        dim_cap = whi if axis == "w" else hhi
        # Golden ratio rule: a room's longer side should not exceed
        # 1.618 × the shorter side. Since axis_w is the fixed other side,
        # cap this allocated axis by 1.618 * axis_w.
        golden_cap = 1.618 * max(axis_w, 1e-3)
        caps.append(min(area_cap, dim_cap, golden_cap))

    # Iteratively scale + cap so total == total
    sizes = list(targets)
    for _ in range(8):
        s = sum(sizes)
        if s <= 0:
            return [total / len(names)] * len(names)
        scale = total / s
        new_sizes = [min(sz * scale, caps[i]) for i, sz in enumerate(sizes)]
        # if any room is now far below its cap, redistribute slack to it
        if abs(sum(new_sizes) - total) < 0.05:
            return new_sizes
        sizes = new_sizes
    # Final fix: dump leftover into the largest non-capped room
    diff = total - sum(sizes)
    if abs(diff) > 0.05:
        slacks = [caps[i] - sizes[i] for i in range(len(sizes))]
        for _ in range(3):
            if abs(diff) < 0.05:
                break
            free = [i for i, sl in enumerate(slacks) if sl > 0.1]
            if not free:
                break
            share = diff / len(free)
            for i in free:
                take = max(-sizes[i] + 1.0, min(share, slacks[i]))
                sizes[i] += take
                slacks[i] -= take
                diff -= take
    return sizes


def _fill_horizontal(names, x0, y0, total_w, strip_h, rng, placed):
    """Tile a horizontal strip with rooms side-by-side, area-capped."""
    if not names:
        return
    sizes = _allocate_sizes(names, total_w, strip_h, rng, axis="w")
    cx = x0
    for n, sw in zip(names, sizes):
        placed.append({"name": n, "x": cx, "y": y0, "w": sw, "h": strip_h})
        cx += sw
    placed[-1]["w"] = (x0 + total_w) - placed[-1]["x"]


def _fill_vertical(names, x0, y0, strip_w, total_h, rng, placed):
    """Tile a vertical strip with rooms stacked bottom→top, area-capped."""
    if not names:
        return
    sizes = _allocate_sizes(names, total_h, strip_w, rng, axis="h")
    cy = y0
    for n, sh in zip(names, sizes):
        placed.append({"name": n, "x": x0, "y": cy, "w": strip_w, "h": sh})
        cy += sh
    placed[-1]["h"] = (y0 + total_h) - placed[-1]["y"]


def _horizontal_band_layout(rooms, room_side, side_order, variant,
                            ix0, iy0, iw, ih, plot_w, plot_h, road_side, rng):
    """Horizontal-corridor plan.

    West/centre area is split into south public band, horizontal corridor,
    and north private band. Optional E rooms form a right-side service column
    (balcony → kitchen → utility), so kitchen never sits next to foyer/front.
    """
    south_rooms = []
    north_rooms = []
    east_rooms = []
    for r in rooms:
        s = room_side.get(r, "N")
        if s == "S":
            south_rooms.append(r)
        elif s == "E":
            east_rooms.append(r)
        else:
            north_rooms.append(r)

    south_rooms.sort(key=lambda n: side_order.get("S", []).index(n)
                     if n in side_order.get("S", []) else 99)
    north_rooms.sort(key=lambda n: side_order.get("N", []).index(n)
                     if n in side_order.get("N", []) else 99)
    east_rooms.sort(key=lambda n: side_order.get("E", []).index(n)
                    if n in side_order.get("E", []) else 99)

    east_w = 0.0
    band_w = iw
    if east_rooms:
        east_w = max(8.0, min(14.0, max(
            ROOM_SIZE_RANGES.get(n, ((0, 12),))[0][1] for n in east_rooms)))
        band_w = iw - east_w

    # Pick band depths from the variant. The corridor sits between them.
    corridor_h = rng.uniform(CORRIDOR_WIDTH_MIN, CORRIDOR_WIDTH_MAX)
    sh_lo, sh_hi = variant["south_h"]
    nh_lo, nh_hi = variant["north_h"]
    south_h = rng.uniform(sh_lo, sh_hi)
    north_h = rng.uniform(nh_lo, nh_hi)
    total_needed = south_h + corridor_h + north_h
    if total_needed > ih:
        # scale all three down proportionally
        scale = ih / total_needed
        south_h *= scale
        corridor_h *= scale
        north_h *= scale
    else:
        # any leftover space goes to the bigger band (public side gets it)
        leftover = ih - total_needed
        south_h += leftover * 0.6
        north_h += leftover * 0.4

    placed = []
    # South band
    if south_rooms:
        _fill_horizontal(south_rooms, ix0, iy0, band_w, south_h, rng, placed)
    # East service column — full inner height, buffers kitchen away from foyer
    if east_rooms:
        _fill_vertical(east_rooms, ix0 + band_w, iy0, east_w, ih, rng, placed)
    # Corridor band — only across the non-service width
    placed.append({"name": "internal_corridor",
                   "x": ix0, "y": iy0 + south_h,
                   "w": band_w, "h": corridor_h})
    # North band
    if north_rooms:
        # Squarify private rooms in the north band so bedrooms/washrooms do
        # not become full-height strips.
        areas = []
        for n in north_rooms:
            areas.append(_soft_room_area(n, rng))
        rects = _squarify(areas, ix0, iy0 + south_h + corridor_h,
                          band_w, north_h)
        for n, (x, y, w, h) in zip(north_rooms, rects):
            placed.append({"name": n, "x": x, "y": y, "w": w, "h": h})

    if road_side != "S":
        placed = _rotate_layout(placed, plot_w, plot_h, road_side)
    return placed


def _rotate_layout(boxes, plot_w, plot_h, road_side):
    """Rotate a south-road layout so the entry strip ends up on `road_side`."""
    out = []
    for b in boxes:
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        if road_side == "N":
            nx, ny, nw, nh = plot_w - x - w, plot_h - y - h, w, h
        elif road_side == "E":
            nx, ny, nw, nh = plot_w - y - h, x, h, w
        elif road_side == "W":
            nx, ny, nw, nh = y, plot_h - x - w, h, w
        else:
            nx, ny, nw, nh = x, y, w, h
        out.append({"name": b["name"], "x": nx, "y": ny, "w": nw, "h": nh})
    return out


def generate_one_plan(plot_w: float, plot_h: float,
                       required_rooms=None, optional_rooms=None,
                       road_side: str = ROAD_SIDE,
                       max_attempts: int = 30,
                       seed: int = 0):
    """Returns one (raw, optimised) plan pair.

    * RAW       — AI's predicted geometry, repaired to be non-overlapping.
    * OPTIMISED — perimeter-ring rule-based layout: every room touches an
                  outer wall, a central corridor rectangle is inserted,
                  staircase/foyer/balcony are anchored to the road edge.
    """
    required_rooms = list(required_rooms or [])
    optional_rooms = list(optional_rooms or [])
    target_rooms = max(4, min(12, len(required_rooms) + len(optional_rooms)))

    attempts = 0
    last_result = None
    while attempts < max_attempts:
        attempts += 1
        rooms_pred, adj_pred = generate_graph_v2(target_rooms=target_rooms)
        rooms, adj = _filter_rooms_to_spec(
            rooms_pred, adj_pred, required_rooms, optional_rooms)
        boxes_raw = predict_geometry(rooms, adj, plot_w, plot_h)
        boxes_repaired = graph_guided_repair(
            copy.deepcopy(boxes_raw), adj, plot_w, plot_h, iters=600)
        v = check_validity(boxes_repaired, adj, plot_w, plot_h)
        last_result = (boxes_raw, boxes_repaired, adj, rooms, v, attempts)
        if v["valid"]:
            break
    boxes_raw, boxes_repaired, adj, rooms, v, attempts = last_result
    boxes_repaired = _resolve_residual_overlaps(
        boxes_repaired, plot_w, plot_h)
    boxes_repaired = _close_raw_gaps(
        boxes_repaired, plot_w, plot_h, road_side=road_side)
    boxes_repaired = _resolve_residual_overlaps(
        boxes_repaired, plot_w, plot_h)
    boxes_repaired = _pin_entry_rooms_to_road(
        boxes_repaired, plot_w, plot_h, road_side=road_side)
    boxes_optimised = perimeter_ring_layout(
        rooms, plot_w, plot_h, road_side=road_side, seed=seed)
    boxes_optimised = _trim_corridor_to_rooms(boxes_optimised)
    boxes_optimised = _extend_pooja_towards_bedroom2(boxes_optimised)
    for _ in range(3):
        boxes_optimised = _separate_bad_adjacencies(boxes_optimised)
    boxes_optimised = _force_break_foyer_kitchen_wall(boxes_optimised)

    allowed_rooms = set(required_rooms) | set(optional_rooms) | {"internal_corridor"}
    boxes_repaired = [b for b in boxes_repaired if b["name"] in allowed_rooms]
    boxes_optimised = [b for b in boxes_optimised if b["name"] in allowed_rooms]
    rooms = [r for r in rooms if r in allowed_rooms]
    return {
        "raw_boxes": boxes_repaired,       # repaired (non-overlapping) AI output
        "boxes": boxes_optimised,          # perimeter ring + corridor
        "adj": adj.tolist() if hasattr(adj, "tolist") else adj,
        "rooms": rooms,
        "validity": v,
        "attempts": attempts,
    }


def generate_population(plot_w: float, plot_h: float, n: int = 10,
                         required_rooms=None, optional_rooms=None,
                         road_side: str = ROAD_SIDE):
    """Generate n plans. Seeds include plot size + selected rooms so
    different inputs produce different optimised layouts, not the same
    three templates every time."""
    plans = []
    required_rooms = list(required_rooms or [])
    optional_rooms = list(optional_rooms or [])
    signature = int(plot_w * 7 + plot_h * 11 +
                    sum(ord(ch) for r in optional_rooms for ch in r) +
                    {"S": 0, "E": 101, "N": 203, "W": 307}.get(road_side, 0))
    creative_jumps = [0, 17, 43, 71, 109, 157, 211, 283]
    for i in range(n):
        seed = signature + creative_jumps[i % len(creative_jumps)] + (i // len(creative_jumps)) * 997
        plans.append(generate_one_plan(
            plot_w=plot_w, plot_h=plot_h,
            required_rooms=required_rooms,
            optional_rooms=optional_rooms,
            road_side=road_side,
            seed=seed))
    return plans
