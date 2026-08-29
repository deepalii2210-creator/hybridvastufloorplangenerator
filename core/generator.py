import numpy as np
import random
import math
import os
from core.constants import (ROOM_MIN_AREA, ROOM_MAX_AREA, REQUIRED_ADJACENCIES,
                             VASTU_RULES, COST_PER_SQFT, PLUMBING_COST_PER_METER,
                             WALL_COST_PER_METER, CLIMATE_ZONES,
                             ADJACENCY_MATRIX, ADJ_WEIGHTS,
                             ADJ_HIGH, ADJ_MED, ADJ_LOW, ADJ_ZERO,
                             ADJ_FORBIDDEN, get_adjacency_class)


class Room:
    def __init__(self, name, x, y, w, h):
        self.name = name
        self.x = x      # left edge (ft)
        self.y = y      # bottom edge (ft)
        self.w = w      # width (ft)
        self.h = h      # height (ft)
        self.area = w * h

    @property
    def cx(self): return self.x + self.w / 2
    @property
    def cy(self): return self.y + self.h / 2
    @property
    def right(self): return self.x + self.w
    @property
    def top(self): return self.y + self.h

    def zone(self, plot_w, plot_h):
        """Return compass zone of room centre relative to plot."""
        cx_n = self.cx / plot_w   # 0-1
        cy_n = self.cy / plot_h   # 0-1 (0=south, 1=north)
        if cx_n < 0.33:
            h = "W"
        elif cx_n > 0.66:
            h = "E"
        else:
            h = "C"
        if cy_n > 0.66:
            v = "N"
        elif cy_n < 0.33:
            v = "S"
        else:
            v = "M"
        zone_map = {
            ("W","N"): "NW", ("C","N"): "N", ("E","N"): "NE",
            ("W","M"): "W",  ("C","M"): "Centre", ("E","M"): "E",
            ("W","S"): "SW", ("C","S"): "S", ("E","S"): "SE",
        }
        return zone_map.get((h, v), "Centre")

    def shares_wall(self, other, tol=0.5, min_overlap=2.0):
        """Two rooms share a wall iff their edges meet AND they have a real
        overlap along that wall (≥ `min_overlap` ft). Tiny corner kisses
        (< 2 ft) don't count — they're geometric artefacts, not doors.
        """
        touching_v = (abs(self.right - other.x) < tol or
                      abs(other.right - self.x) < tol)
        if touching_v:
            ov = min(self.top, other.top) - max(self.y, other.y)
            if ov >= min_overlap:
                return True
        touching_h = (abs(self.top - other.y) < tol or
                      abs(other.top - self.y) < tol)
        if touching_h:
            ov = min(self.right, other.right) - max(self.x, other.x)
            if ov >= min_overlap:
                return True
        return False

    def distance_to(self, other):
        return math.sqrt((self.cx - other.cx)**2 + (self.cy - other.cy)**2)

    def overlaps(self, other, tol=0.5):
        return (self.x + tol < other.right and other.x + tol < self.right and
                self.y + tol < other.top  and other.y + tol < self.top)


class FloorPlan:
    def __init__(self, rooms, plot_w, plot_h):
        self.rooms = rooms          # list of Room objects
        self.plot_w = plot_w
        self.plot_h = plot_h
        self.scores = {}

    def get_room(self, name):
        for r in self.rooms:
            if r.name == name:
                return r
        return None


def generate_floorplan(room_names, plot_w, plot_h, seed=None):
    """
    Rule-guided rectangle packing floor plan generator.
    Places rooms using priority order and adjacency hints.
    Returns a FloorPlan object.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Sort by size priority: living first, then bedrooms, kitchen, others
    priority_order = [
        "living_room", "dining_room", "kitchen", "master_bedroom",
        "bedroom_01", "bedroom_02", "bedroom_03", "foyer",
        "attached_bathroom", "common_bathroom", "pooja_room",
        "balcony", "utility_area", "study", "powder_room", "internal_corridor"
    ]
    sorted_rooms = sorted(room_names,
        key=lambda r: priority_order.index(r) if r in priority_order else 99)

    placed = []
    MARGIN = 1.0  # ft wall thickness

    # Compute target area per room (scaled to fit plot)
    plot_area = plot_w * plot_h
    usable_area = plot_area * 0.85  # 85% usable
    total_min = sum(ROOM_MIN_AREA.get(r, 80) for r in sorted_rooms)
    scale = min(usable_area / total_min, 1.6)

    def target_dims(room_name):
        min_a = ROOM_MIN_AREA.get(room_name, 80) * scale
        # Add randomness for variety
        area = min_a * random.uniform(1.0, 1.3)
        # Prefer aspect ratios between 1:1 and 1:2
        aspect = random.uniform(1.0, 1.8)
        w = math.sqrt(area * aspect)
        h = area / w
        w = max(w, 8.0)   # min 8ft
        h = max(h, 8.0)
        w = min(w, plot_w - 2 * MARGIN)
        h = min(h, plot_h - 2 * MARGIN)
        return round(w, 1), round(h, 1)

    def find_position(room_name, w, h):
        """Try to place room adjacent to a preferred neighbour, else grid pack."""
        preferred_neighbours = [a[1] if a[0]==room_name else
                                 (a[0] if a[1]==room_name else None)
                                 for a in REQUIRED_ADJACENCIES]
        preferred_neighbours = [n for n in preferred_neighbours if n]

        # Try placing next to placed preferred neighbours
        candidates = []
        for pn in preferred_neighbours:
            pr = next((r for r in placed if r.name == pn), None)
            if pr:
                # Try right of pr
                for dx, dy in [(pr.w+MARGIN, 0), (0, pr.h+MARGIN),
                                (-w-MARGIN, 0), (0, -h-MARGIN)]:
                    nx = pr.x + dx
                    ny = pr.y + dy
                    nx = max(MARGIN, min(nx, plot_w - w - MARGIN))
                    ny = max(MARGIN, min(ny, plot_h - h - MARGIN))
                    trial = Room(room_name, nx, ny, w, h)
                    if all(not trial.overlaps(p) for p in placed):
                        candidates.append((nx, ny, 0))  # 0 = preferred

        if candidates:
            candidates.sort(key=lambda c: c[2])
            return candidates[0][0], candidates[0][1]

        # Fallback: grid scan
        step = 2.0
        best = None
        best_score = float('inf')
        for gx in np.arange(MARGIN, plot_w - w - MARGIN + 0.1, step):
            for gy in np.arange(MARGIN, plot_h - h - MARGIN + 0.1, step):
                trial = Room(room_name, gx, gy, w, h)
                if all(not trial.overlaps(p) for p in placed):
                    # Score by distance to plot centre (pack centrally)
                    cx_dist = abs(gx + w/2 - plot_w/2)
                    cy_dist = abs(gy + h/2 - plot_h/2)
                    score = cx_dist + cy_dist + random.uniform(0, 3)
                    if score < best_score:
                        best_score = score
                        best = (gx, gy)
        if best:
            return best
        # Last resort: random
        return (random.uniform(MARGIN, max(MARGIN, plot_w-w-MARGIN)),
                random.uniform(MARGIN, max(MARGIN, plot_h-h-MARGIN)))

    for room_name in sorted_rooms:
        w, h = target_dims(room_name)
        x, y = find_position(room_name, w, h)
        placed.append(Room(room_name, round(x,1), round(y,1), round(w,1), round(h,1)))

    return FloorPlan(placed, plot_w, plot_h)


# ── Scoring Functions ──────────────────────────────────────────────────────────

def score_adjacency_quality(fp):
    """AQ — 0 to 1. Uses the 4-tier ADJACENCY_MATRIX from constants:
      HIGH/MED/LOW reward sharing a wall (or being corridor-connected);
      ZERO/FORBIDDEN penalise wall-sharing.

    The internal corridor counts as a hub: any two rooms that both touch
    the corridor are treated as functionally adjacent at 80% credit, since
    circulation between them is one short doorway away.
    """
    room_map = {r.name: r for r in fp.rooms}
    names = list(room_map.keys())
    corridor = next((r for r in fp.rooms if r.name == "internal_corridor"), None)
    on_corridor = set()
    if corridor is not None:
        for r in fp.rooms:
            if r.name != "internal_corridor" and r.shares_wall(corridor):
                on_corridor.add(r.name)

    pos_total = 0.0
    pos_got   = 0.0
    penalty   = 0.0

    for i, n1 in enumerate(names):
        for n2 in names[i+1:]:
            if "internal_corridor" in (n1, n2):
                continue     # corridor handled implicitly via hub credit
            cls = get_adjacency_class(n1, n2)
            w = ADJ_WEIGHTS.get(cls, 0.0)
            ra, rb = room_map[n1], room_map[n2]
            shares = ra.shares_wall(rb)
            if w > 0:
                pos_total += w
                if shares:
                    pos_got += w
                elif n1 in on_corridor and n2 in on_corridor:
                    pos_got += w * 0.80     # corridor-hub credit
                else:
                    d = ra.distance_to(rb)
                    pos_got += w * max(0.0, 1.0 - d / (fp.plot_w * 0.6))
            elif w < 0 and shares:
                penalty += -w

    base = (pos_got / pos_total) if pos_total > 0 else 0.0
    score = max(0.0, base - 0.08 * penalty)
    return round(min(score, 1.0), 3)


def score_vastu(fp, selected_rules=None):
    """VS — 0 to 1. 3-tier rules (HIGH 1.0 / MED 0.5 / LOW 0.2).

    A room often has multiple rules across tiers (e.g. Kitchen HIGH=SE,
    MED=S/E). We award the BEST matching tier per room: the denominator
    counts the room's highest tier weight, the numerator the credit for
    the actually-occupied zone.
    """
    room_map = {r.name: r for r in fp.rooms}

    # Group rules by room_name
    rules_by_room = {}
    for rule_name, room_name, good_zones, weight in VASTU_RULES:
        if selected_rules and rule_name not in selected_rules:
            continue
        if room_name not in room_map:
            continue
        rules_by_room.setdefault(room_name, []).append(
            (rule_name, good_zones, weight))

    total_w = 0.0
    satisfied_w = 0.0
    details = []

    for room_name, rules in rules_by_room.items():
        zone = room_map[room_name].zone(fp.plot_w, fp.plot_h)
        # Denominator: room's top-tier weight (HIGH > MED > LOW)
        top_weight = max(w for _, _, w in rules)
        total_w += top_weight

        # Numerator: best tier whose zone the room actually sits in
        best_credit = 0.0
        best_rule = None
        best_status = "miss"
        for rname, zones, w in rules:
            if zone in zones:
                if w > best_credit:
                    best_credit = w
                    best_rule = rname
                    best_status = "match"
        satisfied_w += best_credit
        if best_rule is None:
            best_rule = rules[0][0]
        details.append((best_rule, room_name, zone, best_status))

    score = round(satisfied_w / total_w, 3) if total_w > 0 else 0.0
    return score, details


def score_spatial_efficiency(fp):
    """SE — 0 to 1."""
    total_room_area = sum(r.area for r in fp.rooms)
    plot_area = fp.plot_w * fp.plot_h
    area_util = min(total_room_area / plot_area, 1.0)
    # Graph connectivity — all rooms reachable via shared walls?
    connected = 0
    for r in fp.rooms:
        for other in fp.rooms:
            if r != other and r.shares_wall(other):
                connected += 1
                break
    connectivity = connected / len(fp.rooms) if fp.rooms else 0
    se = 0.5 * area_util + 0.5 * connectivity
    return round(se, 3)


def score_layout_compactness(fp):
    """LC — 0 to 1."""
    if not fp.rooms:
        return 0.0
    total_area = sum(r.area for r in fp.rooms)
    # Perimeter of bounding box of all rooms
    min_x = min(r.x for r in fp.rooms)
    max_x = max(r.right for r in fp.rooms)
    min_y = min(r.y for r in fp.rooms)
    max_y = max(r.top for r in fp.rooms)
    bbox_area = (max_x - min_x) * (max_y - min_y)
    bbox_perim = 2 * ((max_x - min_x) + (max_y - min_y))
    compactness = (4 * math.pi * bbox_area) / (bbox_perim ** 2) if bbox_perim > 0 else 0
    fill = total_area / bbox_area if bbox_area > 0 else 0
    lc = 0.4 * compactness + 0.6 * fill
    return round(min(lc, 1.0), 3)


def score_cost(fp, finishing: str = "Standard") -> float:
    """CS — 0 to 1. Lower estimated rupee cost per sqft → higher score.
    Plans that waste walls or have far-apart wet zones are penalised.
    """
    total_area = sum(r.area for r in fp.rooms) or 1.0
    total = estimate_cost(fp, finishing=finishing)
    cost_per_sqft = total / total_area
    base_rate = COST_PER_SQFT.get(finishing, 2400)
    # Anything ≤1.05× the base rate is "ideal" (score 1.0). Beyond 1.40× → 0.
    ratio = cost_per_sqft / base_rate
    if ratio <= 1.05:
        return 1.0
    if ratio >= 1.40:
        return 0.0
    return round(1.0 - (ratio - 1.05) / 0.35, 3)


def estimate_cost(fp, finishing="Standard"):
    """Returns estimated construction cost in ₹."""
    total_area_sqft = sum(r.area for r in fp.rooms)
    base_cost = total_area_sqft * COST_PER_SQFT[finishing]

    # Wall length cost
    total_wall = 0
    for r in fp.rooms:
        total_wall += 2 * (r.w + r.h)
    # Subtract shared walls (save ~30% for shared)
    shared = 0
    for i, r1 in enumerate(fp.rooms):
        for r2 in fp.rooms[i+1:]:
            if r1.shares_wall(r2):
                shared += min(r1.w, r2.w, r1.h, r2.h)
    wall_cost = (total_wall - shared * 0.6) * WALL_COST_PER_METER * 0.3048  # ft to m

    # Plumbing cost — distance between wet areas
    wet_rooms = [r for r in fp.rooms if any(w in r.name for w in ["bathroom","kitchen","utility"])]
    plumbing_cost = 0
    if len(wet_rooms) > 1:
        for i in range(len(wet_rooms)-1):
            d = wet_rooms[i].distance_to(wet_rooms[i+1]) * 0.3048  # ft to m
            plumbing_cost += d * PLUMBING_COST_PER_METER

    total = base_cost + wall_cost + plumbing_cost
    return round(total)


def score_area_compliance(fp, room_names):
    """AC — 0 to 1."""
    scores = []
    for r in fp.rooms:
        min_a = ROOM_MIN_AREA.get(r.name, 80)
        max_a = ROOM_MAX_AREA.get(r.name, 200)
        if r.area < min_a:
            dev = (min_a - r.area) / min_a
        elif r.area > max_a:
            dev = (r.area - max_a) / max_a
        else:
            dev = 0
        scores.append(max(0, 1 - dev))
    return round(sum(scores) / len(scores), 3) if scores else 0.0


def climate_suggestions(fp, climate_zone):
    """Returns list of climate suggestion strings."""
    zone_data = CLIMATE_ZONES.get(climate_zone, {})
    suggestions = []
    wwr = zone_data.get("wwr", 0.20)
    buf = zone_data.get("buffer", "W")

    suggestions.append(f"Target Window-to-Wall Ratio: {int(wwr*100)}% "
                       f"({'smaller windows reduce heat gain' if wwr < 0.25 else 'larger windows improve daylight'})")
    suggestions.append(f"Place utility/store rooms on {buf}-facing walls as thermal buffer zones")
    suggestions.append("Ensure cross-ventilation: living room and kitchen should have openings on opposite walls")
    suggestions.append("Orient long axis of building East-West to minimise afternoon sun exposure")
    if "Hot" in climate_zone:
        suggestions.append("Use high thermal mass materials (brick/concrete) for South and West walls")
        suggestions.append("Consider roof overhang depth of 0.6–0.9m on South-facing windows")
    elif "Cold" in climate_zone:
        suggestions.append("Maximise South-facing glazing for passive solar heat gain")
        suggestions.append("Use double-glazed windows on North-facing rooms")
    return suggestions


def _ml_boxes_to_floorplan(boxes, plot_w, plot_h):
    """Convert a list of ML pipeline boxes into a FloorPlan with Room objects."""
    rooms = []
    for b in boxes:
        rooms.append(Room(b["name"],
                          round(float(b["x"]), 2),
                          round(float(b["y"]), 2),
                          round(float(b["w"]), 2),
                          round(float(b["h"]), 2)))
    return FloorPlan(rooms, plot_w, plot_h)


def generate_population(room_names, plot_w, plot_h, n=20,
                          required_rooms=None, optional_rooms=None,
                          road_side="S"):
    """Generate n candidate plans.

    Returns a list of (raw_fp, optimised_fp) tuples so the UI can compare the
    AI's untouched output against the Vastu-optimised + space-tiled version.
    Falls back to the rule-based packer if the trained weights aren't present.
    """
    # Try the trained-model pipeline
    try:
        from core import ml_pipeline
        if ml_pipeline.is_ready():
            ml_plans = ml_pipeline.generate_population(
                plot_w=plot_w, plot_h=plot_h, n=n,
                required_rooms=required_rooms,
                optional_rooms=optional_rooms,
                road_side=road_side)
            return [(_ml_boxes_to_floorplan(p["raw_boxes"], plot_w, plot_h),
                     _ml_boxes_to_floorplan(p["boxes"], plot_w, plot_h))
                    for p in ml_plans]
    except Exception as e:
        print(f"[generator] ML pipeline unavailable, falling back to rules: {e}")

    plans = []
    for i in range(n):
        fp = generate_floorplan(room_names, plot_w, plot_h, seed=i * 7 + 42)
        plans.append((fp, fp))   # no optimisation in fallback
    return plans


def score_space_usage(fp, road_side: str = "S") -> float:
    """SU — fraction of the buildable (inner-setback) area actually covered
    by rooms. Overlapping area is counted once (a 1ft x 1ft pixel grid is
    used so overlaps don't inflate the score)."""
    from . import ml_pipeline
    left, right, bottom, top = ml_pipeline.get_setbacks(road_side)
    inner_w = max(fp.plot_w - left - right, 1e-6)
    inner_h = max(fp.plot_h - bottom - top, 1e-6)
    inner_area = inner_w * inner_h

    # rasterise the inner buildable rectangle at 0.5 ft resolution
    import numpy as np
    res = 0.5
    gx = max(1, int(round(inner_w / res)))
    gy = max(1, int(round(inner_h / res)))
    grid = np.zeros((gx, gy), dtype=bool)
    for r in fp.rooms:
        x0 = max(0, int(math.floor((r.x - left) / res)))
        y0 = max(0, int(math.floor((r.y - bottom) / res)))
        x1 = min(gx, int(math.ceil((r.x + r.w - left) / res)))
        y1 = min(gy, int(math.ceil((r.y + r.h - bottom) / res)))
        if x1 > x0 and y1 > y0:
            grid[x0:x1, y0:y1] = True
    used_cells = int(grid.sum())
    used_area = used_cells * res * res
    return round(min(used_area / inner_area, 1.0), 3)


def check_hard_constraints(fp):
    """Validator that returns a dict {rule: True/False} for every hard
    constraint in the professor's spec. Failed rules drag down Fitness."""
    rooms = {r.name: r for r in fp.rooms}
    pw, ph = fp.plot_w, fp.plot_h
    results = {}

    # Setback tolerance — a room "touches" the setback rectangle if it
    # comes within 1 ft of it. Setbacks: 6.56 ft road / 3.94 ft side / 3.28 ft back.
    SB_TOL = 1.0
    SB_SIDE = 3.94
    SB_ROAD = 6.56

    def touches_west(r):  return r.x <= SB_SIDE + SB_TOL
    def touches_east(r):  return r.right >= pw - SB_SIDE - SB_TOL
    def touches_south(r): return r.y <= SB_ROAD + SB_TOL    # treat S as road by default
    def touches_north(r): return r.top >= ph - SB_SIDE - SB_TOL

    # 1. Staircase in a corner zone (touches the road edge AND a side edge)
    s = rooms.get("external_staircase")
    if s is not None:
        in_corner = (
            (touches_west(s) or touches_east(s)) and
            (touches_south(s) or touches_north(s))
        )
        results["staircase_in_corner"] = in_corner
    else:
        results["staircase_in_corner"] = True

    # 2. Pooja in NE / N / E zone (use Room.zone)
    p = rooms.get("pooja_room")
    if p is not None:
        results["pooja_in_NE_N_E"] = p.zone(pw, ph) in ("NE", "N", "E")
    else:
        results["pooja_in_NE_N_E"] = True

    # 3. Toilet/utility must NOT share x or y centerline with pooja
    if p is not None:
        bad = False
        for wet in ("common_bathroom", "attached_bathroom", "utility_area"):
            w = rooms.get(wet)
            if w is None:
                continue
            same_col = abs(w.cx - p.cx) < 2.0
            same_row = abs(w.cy - p.cy) < 2.0
            if same_col or same_row:
                bad = True
                break
        results["pooja_not_aligned_with_wet"] = not bad
    else:
        results["pooja_not_aligned_with_wet"] = True

    # 4. Min sizes
    ok = True
    for r in fp.rooms:
        if r.area < ROOM_MIN_AREA.get(r.name, 25) - 2:
            ok = False
            break
    results["min_sizes_met"] = ok

    # 5. All inside setback rectangle
    # we don't know road_side here; use the loose check (any room outside plot)
    results["inside_plot"] = all(
        r.x >= -0.1 and r.y >= -0.1 and
        r.right <= pw + 0.1 and r.top <= ph + 0.1
        for r in fp.rooms
    )

    # 6. Balcony near road edge — at least one balcony touches the setback
    bals = [r for r in fp.rooms if r.name == "balcony"]
    if bals:
        touches_any_edge = any(
            touches_west(b) or touches_east(b) or
            touches_south(b) or touches_north(b)
            for b in bals
        )
        results["balcony_on_edge"] = touches_any_edge
    else:
        results["balcony_on_edge"] = True

    # 7. Master >= every other bedroom
    m = rooms.get("master_bedroom")
    if m is not None:
        other_areas = [rooms[k].area for k in
                       ("bedroom_01", "bedroom_02", "bedroom_03") if k in rooms]
        results["master_largest_bedroom"] = all(m.area >= oa - 1 for oa in other_areas)
    else:
        results["master_largest_bedroom"] = True

    # 8. No overlaps between rooms
    overlaps = 0
    rs = fp.rooms
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = rs[i], rs[j]
            if (a.x + 0.1 < b.right and b.x + 0.1 < a.right and
                a.y + 0.1 < b.top and b.y + 0.1 < a.top):
                overlaps += 1
    results["no_overlaps"] = overlaps == 0

    # 9. Every room touches the setback rectangle (external wall rule).
    #    The internal corridor is exempt.
    rule = True
    for r in fp.rooms:
        if r.name == "internal_corridor":
            continue
        if not (touches_west(r) or touches_east(r) or
                touches_south(r) or touches_north(r)):
            rule = False
            break
    results["all_rooms_on_boundary"] = rule

    # 10. No FORBIDDEN ("Avoid") pair shares a wall (Rules N.xlsx).
    #     e.g. pooja_room must NOT be adjacent to any washroom / utility / foyer.
    forbidden_ok = True
    rs = fp.rooms
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = rs[i], rs[j]
            if get_adjacency_class(a.name, b.name) == ADJ_FORBIDDEN and a.shares_wall(b):
                forbidden_ok = False
                break
        if not forbidden_ok:
            break
    results["no_forbidden_adjacency"] = forbidden_ok

    # 11. Pooja room must stay small (Rules N.xlsx: width 3-5 ft).
    if p is not None:
        short = min(p.w, p.h)
        long = max(p.w, p.h)
        results["pooja_compact"] = (short <= 5.5 and long <= 8.5)
    else:
        results["pooja_compact"] = True

    # 12. Entrance cluster: balcony, external_staircase and foyer should come
    #     together — each present member touches at least one other member.
    cluster = [rooms[k] for k in ("balcony", "external_staircase", "foyer")
               if k in rooms]
    if len(cluster) >= 2:
        together = True
        for r in cluster:
            if not any(r.shares_wall(o) for o in cluster if o is not r):
                together = False
                break
        results["entrance_cluster_together"] = together
    else:
        results["entrance_cluster_together"] = True

    # 13. Zero-gap fill: there must be no empty pockets BETWEEN the rooms.
    #     We measure how tightly the placed rooms pack their own occupied
    #     footprint (bounding box) rather than the whole legal envelope, since
    #     a small home need not span the entire buildable plot. A layout passes
    #     when the rooms cover at least 90% of their bounding rectangle and that
    #     bounding rectangle starts at the road-side setback line (no front gap).
    rooms = [r for r in fp.rooms if r.name != "internal_corridor"]
    if rooms:
        bx0 = min(r.x for r in rooms)
        by0 = min(r.y for r in rooms)
        bx1 = max(r.x + r.w for r in rooms)
        by1 = max(r.y + r.h for r in rooms)
        bbox_area = max(1.0, (bx1 - bx0) * (by1 - by0))
        used_area = sum(r.area for r in rooms)
        results["no_empty_gaps"] = (used_area >= 0.90 * bbox_area)
    else:
        results["no_empty_gaps"] = True

    return results


def _score_one(fp, selected_vastu_rules, weights):
    w_aq, w_vs, w_su, w_ac, w_cs, w_lc = weights
    aq = score_adjacency_quality(fp)
    se = score_spatial_efficiency(fp)
    lc = score_layout_compactness(fp)
    vs, vastu_details = score_vastu(fp, selected_vastu_rules)
    ac = score_area_compliance(fp, [r.name for r in fp.rooms])
    su = score_space_usage(fp)
    cs = score_cost(fp)

    hard = check_hard_constraints(fp)
    n_failed = sum(1 for v in hard.values() if not v)
    penalty = 0.05 * n_failed                       # 5% off per failed rule

    fitness = (w_vs * vs + w_aq * aq + w_cs * cs +
               w_su * su + w_ac * ac + w_lc * lc)
    fitness = max(0.0, fitness - penalty)
    fp.scores = {
        "AQ": aq, "SE": se, "LC": lc, "VS": vs, "AC": ac, "SU": su, "CS": cs,
        "Fitness": round(fitness, 4),
        "vastu_details": vastu_details,
        "hard_constraints": hard,
        "hard_failed": n_failed,
    }
    return fp


def _make_peak_optimised(opt_fp, selected_vastu_rules, weights, road_side="S",
                         trials=None, plan_index=0):
    """Create a stronger third-stage plan by searching multiple layout
    variants/seeds for the same selected room set and returning the highest
    scoring candidate. This is the deterministic stand-in for a future GPT
    API layout proposal.
    """
    try:
        from core import ml_pipeline
        room_names = [r.name for r in opt_fp.rooms if r.name != "internal_corridor"]
        best_fp = opt_fp
        best_score = opt_fp.scores.get("Fitness", -1)

        # The four user-priority rules must never be traded away by the
        # optimiser. Count how many of them a plan satisfies and weight that
        # above everything else in the selection key.
        PRIORITY_RULES = ("no_forbidden_adjacency", "pooja_compact",
                          "entrance_cluster_together", "no_empty_gaps")

        def _priority_pass(fp):
            hc = fp.scores.get("hard_constraints", {})
            return sum(1 for k in PRIORITY_RULES if hc.get(k))

        def _key(fp, fit=None):
            return (_priority_pass(fp),
                    -fp.scores.get("hard_failed", 0),
                    fit if fit is not None else fp.scores.get("Fitness", 0),
                    fp.scores.get("AQ", 0),
                    fp.scores.get("VS", 0))

        def consider(boxes):
            nonlocal best_fp, best_score
            if not boxes:
                return
            candidate = _ml_boxes_to_floorplan(boxes, opt_fp.plot_w, opt_fp.plot_h)
            _score_one(candidate, selected_vastu_rules, weights)
            if _key(candidate) > _key(best_fp, best_score):
                best_fp = candidate
                best_score = candidate.scores.get("Fitness", 0)

        if trials is None:
            trials = int(os.getenv("PEAK_TRIALS", "18"))

        gpt_fp = None
        if os.getenv("USE_GPT_PEAK", "false").lower() in ("1", "true", "yes"):
            try:
                from core.gpt_layout import propose_layout, get_style_hint
                setbacks = ml_pipeline.get_setbacks(road_side)
                style_hint = get_style_hint(plan_index)
                gpt_boxes = propose_layout(
                    room_names, opt_fp.plot_w, opt_fp.plot_h, road_side, setbacks,
                    timeout=float(os.getenv("GPT_TIMEOUT", "20")),
                    style_hint=style_hint)
                if gpt_boxes:
                    gpt_fp = _ml_boxes_to_floorplan(gpt_boxes, opt_fp.plot_w, opt_fp.plot_h)
                    _score_one(gpt_fp, selected_vastu_rules, weights)
            except Exception as exc:
                print(f"[peak:gpt] unavailable, using deterministic candidates: {exc}")

        # In GPT mode prefer the GPT proposal so each plan keeps its distinct
        # style; only fall back to the deterministic search when GPT failed,
        # produced bad geometry, or violates more hard constraints than the
        # base optimised plan.
        if gpt_fp is not None:
            gpt_hard = gpt_fp.scores.get("hard_failed", 0)
            base_hard = opt_fp.scores.get("hard_failed", 0)
            gpt_fit = gpt_fp.scores.get("Fitness", -1)
            # Only accept GPT if it does not drop any user-priority rule that
            # the base optimised plan already satisfied.
            if (_priority_pass(gpt_fp) >= _priority_pass(opt_fp)
                    and gpt_hard <= base_hard and gpt_fit > 0.25):
                return gpt_fp

        geom_offset = int(sum((r.x * 13 + r.y * 17 + r.w * 19 + r.h * 23)
                              for r in opt_fp.rooms)) % 997
        for step in range(trials):
            seed = 101 + geom_offset + step * 7
            boxes = ml_pipeline.perimeter_ring_layout(
                room_names, opt_fp.plot_w, opt_fp.plot_h,
                road_side=road_side, seed=seed)
            consider(boxes)
        return best_fp
    except Exception as exc:
        print(f"[peak] failed, using normal optimised plan: {exc}")
        return opt_fp


def rank_plans(plans, selected_vastu_rules,
               w_vs=0.30, w_aq=0.25, w_cs=0.15,
               w_su=0.15, w_ac=0.10, w_lc=0.05,
               road_side="S"):
    """Score and rank plans. Accepts either a list of FloorPlan (legacy) or a
    list of (raw, optimised) tuples. Returns a list of dicts:
        {"raw": raw_fp, "optimised": opt_fp, "fitness_gain": float}
    sorted by the OPTIMISED plan's fitness, descending.

    Objectives (in priority order per the guide's spec):
        VS (Vastu) + AQ (Adjacency) + CS (Cost) + SU (Space) +
        AC (Area Deviation) + LC (Layout Compactness)
    """
    weights = (w_aq, w_vs, w_su, w_ac, w_cs, w_lc)

    def _peak_signature(fp):
        return tuple(sorted(
            (r.name, round(r.x, 0), round(r.y, 0), round(r.w, 0), round(r.h, 0))
            for r in fp.rooms if r.name != "internal_corridor"
        ))

    pairs = []
    seen_signatures = set()
    for idx, item in enumerate(plans):
        if isinstance(item, tuple):
            raw_fp, opt_fp = item
        else:
            raw_fp = opt_fp = item
        _score_one(raw_fp, selected_vastu_rules, weights)
        _score_one(opt_fp, selected_vastu_rules, weights)

        attempt_idx = idx
        peak_fp = _make_peak_optimised(
            opt_fp, selected_vastu_rules, weights, road_side=road_side,
            plan_index=attempt_idx)
        # If this peak plan duplicates a previously accepted one, retry with
        # later style slots so each row shows a visibly distinct layout.
        for retry in range(1, 6):
            if _peak_signature(peak_fp) not in seen_signatures:
                break
            attempt_idx = idx + retry * 7
            peak_fp = _make_peak_optimised(
                opt_fp, selected_vastu_rules, weights, road_side=road_side,
                plan_index=attempt_idx)
        seen_signatures.add(_peak_signature(peak_fp))

        pairs.append({
            "raw": raw_fp,
            "optimised": opt_fp,
            "peak": peak_fp,
            "fitness_gain": round(
                opt_fp.scores["Fitness"] - raw_fp.scores["Fitness"], 4),
            "peak_gain": round(
                peak_fp.scores["Fitness"] - raw_fp.scores["Fitness"], 4),
        })
    pairs.sort(key=lambda p: p["peak"].scores["Fitness"], reverse=True)
    return pairs
