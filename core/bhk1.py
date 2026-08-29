"""
1BHK floor-plan generation + optimisation ("code 1").

This is a self-contained, rule-based generator dedicated to 1BHK layouts that
follows the professor's spec precisely:

  Core rooms          : living_room, kitchen, bedroom_01, common_bathroom, balcony
  Always added        : external_staircase, foyer
  Optional (priority) : P1 utility_area, P2 dining_room, P3 lift,
                         P4 pooja_room, P5 study, P6 attached_bathroom

Hard geometric rules:
  * Setbacks: road 2 m, sides 1.2 m, back 1 m  (via ml_pipeline.get_setbacks)
  * external_staircase rectangle is ALWAYS 16' x 7'
  * one edge of the staircase rectangle touches the setback rectangle
  * one edge of the balcony rectangle touches the setback rectangle
  * one edge of the foyer rectangle touches the living_room rectangle
  * for every (non-fixed) room the longer side = 1.5 x the chosen shorter side
  * all room rectangles are packed, grid/puzzle style, inside the setback box

The module returns FloorPlan objects so the existing scoring (`_score_one`,
`rank_plans`) and visualiser keep working unchanged.
"""

from __future__ import annotations

import random
from typing import List, Optional

from .constants import (
    BHK1_CORE_ROOMS, BHK1_MANDATORY_EXTRA, BHK1_OPTIONAL_PRIORITY,
    FIXED_ROOM_DIMS, BHK1_ASPECT_RATIO, ROOM_SIZE_RANGES, ROOM_MIN_AREA,
)
from .generator import Room, FloorPlan
from . import ml_pipeline


# Rooms that must sit on the ROAD-facing edge of the setback rectangle
# (entrance side): staircase, foyer and balcony.
_ROAD_EDGE_ROOMS = {"external_staircase", "foyer", "balcony"}


def _road_edge(road_side: str) -> str:
    """Map the road direction to which inner-box edge faces the road."""
    return {"S": "bottom", "N": "top", "W": "left", "E": "right"}.get(
        road_side, "bottom")


def _road_oriented_dims(name: str, short: float, long: float,
                        road_side: str) -> tuple[float, float]:
    """Orient a road-edge room so its long side runs along the road edge.

    For a south/north road the long side is horizontal (w = long); for an
    east/west road the long side is vertical (h = long)."""
    edge = _road_edge(road_side)
    if edge in ("bottom", "top"):     # horizontal road edge
        return long, short
    return short, long                # vertical road edge


def _road_corner(w: float, h: float, road_side: str,
                 ix0: float, iy0: float, ix1: float, iy1: float
                 ) -> tuple[float, float]:
    """Return a starting (x, y) for a w x h room sitting in a corner of the
    road-facing edge of the setback box."""
    edge = _road_edge(road_side)
    if edge == "bottom":
        return ix0, iy0
    if edge == "top":
        return ix0, iy1 - h
    if edge == "left":
        return ix0, iy0
    # right
    return ix1 - w, iy0


def select_rooms(selected_optional: Optional[List[str]] = None) -> List[str]:
    """Build the ordered room list for a 1BHK plan.

    Core + mandatory always go first, then the selected optionals (priority
    order), then any remaining optionals (priority order) — the packer decides
    later whether space actually exists for the trailing ones.
    """
    selected_optional = list(selected_optional or [])
    rooms = list(BHK1_CORE_ROOMS) + list(BHK1_MANDATORY_EXTRA)

    by_priority = sorted(BHK1_OPTIONAL_PRIORITY,
                         key=lambda r: BHK1_OPTIONAL_PRIORITY[r])
    # selected first (priority order), then the rest (priority order)
    chosen = [r for r in by_priority if r in selected_optional]
    rest = [r for r in by_priority if r not in selected_optional]
    return rooms + chosen + rest


def _pick_dims(name: str, rng: random.Random) -> tuple[float, float]:
    """Return (short_side, long_side) for a room.

    Fixed rooms use FIXED_ROOM_DIMS. Everything else: pick the short side from
    the room's allowed width range, then long = 1.5 x short (clamped to the
    room's length range so we never produce an impossible strip).
    """
    if name in FIXED_ROOM_DIMS:
        w, h = FIXED_ROOM_DIMS[name]
        return min(w, h), max(w, h)

    (wlo, whi), (llo, lhi) = ROOM_SIZE_RANGES.get(name, ((6, 10), (9, 15)))
    short = rng.uniform(wlo, whi)
    long = short * BHK1_ASPECT_RATIO
    # keep the 1.5x rule but stay inside the guide's length range
    long = max(llo, min(long, lhi))
    return round(short, 2), round(long, 2)


def _orient(short: float, long: float, want_wide: bool) -> tuple[float, float]:
    """Return (w, h). `want_wide` True => width is the long side."""
    return (long, short) if want_wide else (short, long)


def _shrink_to_min(name: str):
    """Return the smallest allowed (short, long) footprint (still 1.5x) for a
    mandatory room that wouldn't otherwise fit. None for fixed rooms."""
    if name in FIXED_ROOM_DIMS:
        return None
    (wlo, _), (llo, _) = ROOM_SIZE_RANGES.get(name, ((6, 10), (9, 15)))
    short = wlo
    long = max(llo, short * BHK1_ASPECT_RATIO)
    return round(short, 2), round(long, 2)


def _rooms_overlap(a: Room, b: Room, tol: float = 0.05) -> bool:
    return (a.x + tol < b.right and b.x + tol < a.right and
            a.y + tol < b.top and b.y + tol < a.top)


def _candidate_sizes(name: str) -> list[tuple[float, float]]:
    """Return (short, long) footprints from largest to smallest for `name`,
    keeping the 1.5x rule and staying inside the guide's length range."""
    (wlo, whi), (llo, lhi) = ROOM_SIZE_RANGES.get(name, ((6, 10), (9, 15)))
    sizes: list[tuple[float, float]] = []
    short = whi
    while short >= wlo - 1e-6:
        long = max(llo, min(short * BHK1_ASPECT_RATIO, lhi))
        sizes.append((round(short, 2), round(long, 2)))
        short -= 0.5
    return sizes


def _place_with_shrink(name: str, rng: random.Random, free_position, placed) -> bool:
    """Try to place an optional room, shrinking its footprint until it fits."""
    for short, long in _candidate_sizes(name):
        best = None
        for want_wide in (True, False):
            w, h = _orient(short, long, want_wide)
            pos = free_position(w, h)
            if pos is None:
                continue
            key = (pos[1], pos[0])
            if best is None or key < best[0]:
                best = (key, w, h, pos[0], pos[1])
        if best is not None:
            _, w, h, x, y = best
            placed.append(Room(name, x, y, w, h))
            return True
    return False


def generate_bhk1(plot_w: float, plot_h: float,
                  selected_optional: Optional[List[str]] = None,
                  road_side: str = "S", seed: Optional[int] = None,
                  optimise: bool = True) -> FloorPlan:
    """Generate ONE 1BHK floor plan as a FloorPlan.

    Strategy: shelf/grid packing inside the setback rectangle. Rooms are added
    in spec order (core + mandatory + selected optionals first, then remaining
    optionals by priority) and only placed if they fit — this implements the
    "add remaining optionals only if space remains" rule.

    When ``optimise=False`` the plan is returned as the raw, free-form packed
    layout (the "AI Generated" plan) WITHOUT the constraint-repair /
    repartition pass. Call :func:`optimise_bhk1` on it to produce the cleaned,
    rule-compliant "Optimised" plan.
    """
    rng = random.Random(seed)

    left, right, bottom, top = ml_pipeline.get_setbacks(road_side)
    inner_x0, inner_y0 = left, bottom
    inner_w = max(plot_w - left - right, 1.0)
    inner_h = max(plot_h - bottom - top, 1.0)
    inner_x1 = inner_x0 + inner_w
    inner_y1 = inner_y0 + inner_h

    room_order = select_rooms(selected_optional)
    placed: List[Room] = []

    # Rooms that MUST be placed (core + mandatory). Optionals may be dropped
    # when no space remains.
    mandatory = set(BHK1_CORE_ROOMS) | set(BHK1_MANDATORY_EXTRA)

    def fits(w: float, h: float, x: float, y: float) -> bool:
        if x < inner_x0 - 0.01 or y < inner_y0 - 0.01:
            return False
        if x + w > inner_x1 + 0.01 or y + h > inner_y1 + 0.01:
            return False
        trial = Room("_t", x, y, w, h)
        return not any(_rooms_overlap(trial, r) for r in placed)

    def free_position(w: float, h: float):
        """Find the lowest-then-leftmost free spot for a w x h rectangle.

        Uses the corner points generated by existing rooms (bottom-left fill)
        plus a coarse grid sweep so interior gaps get filled instead of being
        left empty. Returns (x, y) or None."""
        candidates = {(inner_x0, inner_y0)}
        for r in placed:
            # to the right of / above each placed room, plus its own corners
            candidates.add((r.right, r.y))
            candidates.add((r.x, r.top))
            candidates.add((r.right, inner_y0))
            candidates.add((inner_x0, r.top))
        # coarse grid sweep to catch gaps the corner heuristic misses
        step = 1.0
        gx = inner_x0
        while gx < inner_x1:
            gy = inner_y0
            while gy < inner_y1:
                candidates.add((round(gx, 2), round(gy, 2)))
                gy += step
            gx += step
        # bottom-left preference => sort by (y, x)
        for cx, cy in sorted(candidates, key=lambda p: (p[1], p[0])):
            if fits(w, h, cx, cy):
                return cx, cy
        return None

    edge = _road_edge(road_side)

    def road_edge_position(w: float, h: float):
        """Find a free slot for a w x h room whose outer edge lies ON the
        road-facing setback edge. Sweeps along the road edge. Returns (x, y)
        or None."""
        if edge == "bottom":
            y = inner_y0
            xs = _slide_candidates(inner_x0, inner_x0, inner_x1 - w)
            return next(((x, y) for x in xs if fits(w, h, x, y)), None)
        if edge == "top":
            y = inner_y1 - h
            xs = _slide_candidates(inner_x0, inner_x0, inner_x1 - w)
            return next(((x, y) for x in xs if fits(w, h, x, y)), None)
        if edge == "left":
            x = inner_x0
            ys = _slide_candidates(inner_y0, inner_y0, inner_y1 - h)
            return next(((x, y) for y in ys if fits(w, h, x, y)), None)
        # right
        x = inner_x1 - w
        ys = _slide_candidates(inner_y0, inner_y0, inner_y1 - h)
        return next(((x, y) for y in ys if fits(w, h, x, y)), None)

    # ── Place the ROAD-EDGE rooms first ───────────────────────────────────────
    # Per spec, the entrance-side rooms (staircase, foyer, balcony) sit on
    # whichever edge faces the road. Place them up front so they own the road
    # edge before the rest of the layout is packed.
    for name in ("external_staircase", "balcony", "foyer"):
        short, long = _pick_dims(name, rng)
        w, h = _road_oriented_dims(name, short, long, road_side)
        pos = road_edge_position(w, h)
        if pos is None:
            # try the other orientation
            w, h = h, w
            pos = road_edge_position(w, h)
        if pos is None and name in ("balcony", "foyer"):
            # shrink toward minimum and retry on the road edge
            for s, l in _candidate_sizes(name):
                w, h = _road_oriented_dims(name, s, l, road_side)
                pos = road_edge_position(w, h)
                if pos is not None:
                    break
        if pos is None:
            # last resort: a corner of the road edge (may need later repair)
            w, h = _road_oriented_dims(name, short, long, road_side)
            pos = _road_corner(w, h, road_side,
                               inner_x0, inner_y0, inner_x1, inner_y1)
        placed.append(Room(name, pos[0], pos[1], w, h))

    _road_edge_placed = {"external_staircase", "balcony", "foyer"}

    # ── Place the living room adjacent to the foyer ───────────────────────────
    # Spec: the foyer must touch the living room. The foyer is now pinned on the
    # road edge, so seat the living room directly against it (inward of the road
    # edge) before the rest of the layout is packed.
    foyer = next((r for r in placed if r.name == "foyer"), None)
    if foyer is not None:
        lshort, llong = _pick_dims("living_room", rng)
        for lw, lh in ((llong, lshort), (lshort, llong)):
            # candidate anchors that make the living room abut the foyer
            if edge in ("bottom", "top"):
                # foyer spans along x on a horizontal road edge -> living room
                # sits inward (above for bottom road, below for top road)
                ly = foyer.top if edge == "bottom" else foyer.y - lh
                anchors = [(foyer.x, ly), (foyer.right - lw, ly)]
            else:
                # vertical road edge -> living room sits inward (right of a left
                # road, left of a right road)
                lx = foyer.right if edge == "left" else foyer.x - lw
                anchors = [(lx, foyer.y), (lx, foyer.top - lh)]
            spot = next((a for a in anchors if fits(lw, lh, a[0], a[1])), None)
            if spot is not None:
                placed.append(Room("living_room", spot[0], spot[1], lw, lh))
                _road_edge_placed.add("living_room")
                break

    for name in room_order:
        if name in _road_edge_placed:
            continue
        short, long = _pick_dims(name, rng)

        best = None
        for want_wide in (True, False):
            w, h = _orient(short, long, want_wide)
            pos = free_position(w, h)
            if pos is None:
                continue
            # prefer the lower / more left placement across orientations
            key = (pos[1], pos[0])
            if best is None or key < best[0]:
                best = (key, name, pos[0], pos[1], w, h)

        if best is None:
            if name in mandatory:
                # last resort: shrink to minimum footprint and retry once
                shrunk = _shrink_to_min(name)
                if shrunk is not None:
                    w, h = shrunk
                    pos = free_position(w, h)
                    if pos is not None:
                        placed.append(Room(name, pos[0], pos[1], w, h))
                        continue
            # optional room with no space -> skip (per spec)
            continue

        _, nm, x, y, w, h = best
        placed.append(Room(nm, x, y, w, h))

    # ── Gap-filling pass ─────────────────────────────────────────────────────
    # Any optional room that didn't fit at its randomly chosen size gets one
    # more chance, in strict priority order, trying progressively smaller
    # footprints (down to the room's minimum) so leftover space inside the
    # setback rectangle is used up instead of left empty.
    placed_names = {r.name for r in placed}
    remaining = [r for r in room_order
                 if r in BHK1_OPTIONAL_PRIORITY and r not in placed_names]
    remaining.sort(key=lambda r: BHK1_OPTIONAL_PRIORITY[r])

    for name in remaining:
        if not _place_with_shrink(name, rng, free_position, placed):
            continue

    fp = FloorPlan(placed, plot_w, plot_h)
    # Remember the buildable rectangle + road so the optimiser can re-run the
    # constraint-repair pass later on a copy of this raw plan.
    fp.bhk1_meta = {
        "ix0": inner_x0, "iy0": inner_y0,
        "ix1": inner_x1, "iy1": inner_y1,
        "road_side": road_side,
    }

    if not optimise:
        # Raw "AI Generated" plan — free-form packing, no repair / repartition.
        return fp

    _optimise_bhk1_inplace(fp)
    return fp


def _optimise_bhk1_inplace(fp: FloorPlan) -> FloorPlan:
    """Run the post-placement constraint-repair + gap-absorption pipeline on
    ``fp`` in place (turns a raw packed plan into the rule-compliant optimised
    plan)."""
    meta = getattr(fp, "bhk1_meta", None)
    if not meta:
        return fp
    ix0, iy0, ix1, iy1 = meta["ix0"], meta["iy0"], meta["ix1"], meta["iy1"]
    road_side = meta["road_side"]
    _enforce_road_edge(fp, road_side, ix0, iy0, ix1, iy1)
    _enforce_foyer_touches_living(fp)
    _separate_forbidden_adjacencies(fp, ix0, iy0, ix1, iy1)
    _absorb_gaps(fp, ix0, iy0, ix1, iy1, road_side)
    return fp


def optimise_bhk1(fp: FloorPlan) -> FloorPlan:
    """Return a NEW optimised FloorPlan built from the raw plan ``fp``.

    The raw plan is left untouched so it can keep being shown as the
    "AI Generated" layout while this result is the "Optimised" layout."""
    import copy as _copy
    opt = FloorPlan(
        [Room(r.name, r.x, r.y, r.w, r.h) for r in fp.rooms],
        fp.plot_w, fp.plot_h,
    )
    opt.bhk1_meta = _copy.deepcopy(getattr(fp, "bhk1_meta", {}))
    _optimise_bhk1_inplace(opt)
    return opt


def _separate_forbidden_adjacencies(fp: FloorPlan, ix0: float, iy0: float,
                                    ix1: float, iy1: float,
                                    gap: float = 0.6):
    """Pull apart any pair of rooms whose adjacency class is ADJ_FORBIDDEN
    (e.g. pooja_room next to a bathroom or utility_area). The smaller room of
    each offending pair is nudged to the nearest free, in-bounds slot so the
    two rectangles no longer share a wall. Pooja is always treated as the room
    to keep put; its neighbours move instead."""
    from .constants import get_adjacency_class, ADJ_FORBIDDEN

    def overlaps_any(trial: Room, skip: Room) -> bool:
        return any(_rooms_overlap(trial, o) for o in fp.rooms if o is not skip)

    def in_box(x, y, w, h) -> bool:
        return (x >= ix0 - 1e-6 and y >= iy0 - 1e-6
                and x + w <= ix1 + 1e-6 and y + h <= iy1 + 1e-6)

    def try_move(mover: Room) -> bool:
        """Sweep the inner box for a free slot where `mover` shares no wall
        with any room it is forbidden to touch."""
        forbidden = [o for o in fp.rooms if o is not mover
                     and get_adjacency_class(mover.name, o.name) == ADJ_FORBIDDEN]
        ox, oy = mover.x, mover.y
        x = ix0
        while x + mover.w <= ix1 + 1e-6:
            y = iy0
            while y + mover.h <= iy1 + 1e-6:
                trial = Room(mover.name, round(x, 2), round(y, 2),
                             mover.w, mover.h)
                if (not overlaps_any(trial, mover)
                        and not any(trial.shares_wall(o) for o in forbidden)):
                    mover.x, mover.y = trial.x, trial.y
                    return True
                y += 1.0
            x += 1.0
        mover.x, mover.y = ox, oy
        return False

    for _ in range(6):  # iterate until stable (moves can create new touches)
        moved = False
        for i in range(len(fp.rooms)):
            for j in range(i + 1, len(fp.rooms)):
                a, b = fp.rooms[i], fp.rooms[j]
                if get_adjacency_class(a.name, b.name) != ADJ_FORBIDDEN:
                    continue
                if not a.shares_wall(b):
                    continue
                # Keep pooja anchored; otherwise move the smaller room.
                if a.name == "pooja_room":
                    mover = b
                elif b.name == "pooja_room":
                    mover = a
                else:
                    mover = a if a.area <= b.area else b
                if try_move(mover):
                    moved = True
        if not moved:
            break


def _enforce_road_edge(fp: FloorPlan, road_side: str,
                       ix0, iy0, ix1, iy1, tol: float = 0.5):
    """Snap staircase, foyer and balcony so one edge lies on the ROAD-facing
    edge of the setback rectangle (the entrance side).

    The snap slides the room only along the axis perpendicular to the road
    edge; if that move would overlap another room it tries shifting the room
    sideways along the road edge to a free slot, and only commits a move that
    keeps the layout overlap-free."""
    edge = _road_edge(road_side)
    others = lambda cur: [o for o in fp.rooms if o is not cur]

    def free_at(cur, x, y):
        trial = Room(cur.name, x, y, cur.w, cur.h)
        if (x < ix0 - 0.01 or y < iy0 - 0.01 or
                x + cur.w > ix1 + 0.01 or y + cur.h > iy1 + 0.01):
            return False
        return not any(_rooms_overlap(trial, o) for o in others(cur))

    for r in fp.rooms:
        if r.name not in _ROAD_EDGE_ROOMS:
            continue
        # target position pinned to the road edge, keeping current cross-coord
        if edge == "bottom":
            ty = iy0
            if abs(r.y - ty) < tol:
                continue
            # slide along x to find a free slot on the road edge
            for tx in _slide_candidates(r.x, ix0, ix1 - r.w):
                if free_at(r, tx, ty):
                    r.x, r.y = tx, ty
                    break
        elif edge == "top":
            ty = iy1 - r.h
            if abs(r.y - ty) < tol:
                continue
            for tx in _slide_candidates(r.x, ix0, ix1 - r.w):
                if free_at(r, tx, ty):
                    r.x, r.y = tx, ty
                    break
        elif edge == "left":
            tx = ix0
            if abs(r.x - tx) < tol:
                continue
            for ty in _slide_candidates(r.y, iy0, iy1 - r.h):
                if free_at(r, tx, ty):
                    r.x, r.y = tx, ty
                    break
        else:  # right
            tx = ix1 - r.w
            if abs(r.x - tx) < tol:
                continue
            for ty in _slide_candidates(r.y, iy0, iy1 - r.h):
                if free_at(r, tx, ty):
                    r.x, r.y = tx, ty
                    break


def _slide_candidates(start: float, lo: float, hi: float):
    """Yield positions along an edge to try: the current coord first, then a
    1 ft sweep across the whole [lo, hi] range."""
    if lo > hi:
        return
    yield max(lo, min(start, hi))
    c = lo
    while c <= hi + 1e-6:
        yield round(c, 2)
        c += 1.0


def _enforce_foyer_touches_living(fp: FloorPlan, tol: float = 0.5):
    """Ensure the foyer abuts the living room WITHOUT pulling the foyer off the
    road edge. The foyer stays put (it sits on the road edge); the living room
    is slid against the foyer if a free, in-bounds slot exists."""
    foyer = fp.get_room("foyer")
    living = fp.get_room("living_room")
    if foyer is None or living is None:
        return
    if foyer.shares_wall(living, tol=tol, min_overlap=1.0):
        return

    others = [o for o in fp.rooms if o is not living]

    def free_at(x, y):
        trial = Room("living_room", x, y, living.w, living.h)
        if x < -0.01 or y < -0.01 or x + living.w > fp.plot_w + 0.01 or \
                y + living.h > fp.plot_h + 0.01:
            return False
        return not any(_rooms_overlap(trial, o) for o in others)

    # try placing the living room directly above / beside the foyer
    candidates = [
        (foyer.x, foyer.top),            # above the foyer
        (foyer.right, foyer.y),          # right of the foyer
        (foyer.x - living.w, foyer.y),   # left of the foyer
        (foyer.x, foyer.y - living.h),   # below the foyer
    ]
    for cx, cy in candidates:
        if free_at(cx, cy):
            living.x, living.y = cx, cy
            return


def _absorb_gaps(fp: FloorPlan, ix0: float, iy0: float,
                 ix1: float, iy1: float, road_side: str = "S",
                 step: float = 0.5):
    """Inflate non-fixed rooms into adjacent empty space so the setback box
    is fully covered. Each room is grown one `step` at a time in each of the
    four directions; growth in a direction stops the moment the new rectangle
    would leave the inner box, overlap another room, or exceed the room's
    spec'd maximum size. The staircase keeps its fixed footprint and is never
    resized. Small/utility rooms (pooja, bathrooms, lift, foyer, balcony,
    utility) are intentionally kept compact at their spec max."""
    fixed = set(FIXED_ROOM_DIMS.keys())

    # Large primary rooms are allowed to grow freely to consume leftover space
    # up to the setback "red lines" (no empty gaps). Small/utility rooms stay
    # capped at their spec maximum so pooja, bathrooms, lift, etc. never bloat.
    FILLERS = {"living_room", "bedroom_01", "study", "kitchen", "dining_room"}

    def caps(name: str) -> tuple[float, float, float]:
        """Return (short_max, long_max, area_max) for the room.
        A grown room must respect both per-side bounds (matched to whichever
        orientation it is in) and the total area cap."""
        if name in FILLERS:
            return float("inf"), float("inf"), float("inf")
        rng = ROOM_SIZE_RANGES.get(name)
        if rng is None:
            return float("inf"), float("inf"), float("inf")
        (_, whi), (_, lhi) = rng
        short_max = min(whi, lhi)
        long_max = max(whi, lhi)
        return short_max, long_max, whi * lhi

    def can_be(r: Room, nx: float, ny: float, nw: float, nh: float,
               short_max: float, long_max: float, area_max: float) -> bool:
        if nx < ix0 - 1e-6 or ny < iy0 - 1e-6:
            return False
        if nx + nw > ix1 + 1e-6 or ny + nh > iy1 + 1e-6:
            return False
        s, l = (nw, nh) if nw <= nh else (nh, nw)
        if s > short_max + 1e-6 or l > long_max + 1e-6:
            return False
        if nw * nh > area_max + 1e-6:
            return False
        trial = Room(r.name, nx, ny, nw, nh)
        for o in fp.rooms:
            if o is r:
                continue
            if _rooms_overlap(trial, o):
                return False
        return True

    for _ in range(40):  # iterate to a growth fixpoint
        progress = False
        for r in fp.rooms:
            if r.name in fixed:
                continue
            s_max, l_max, a_max = caps(r.name)
            # grow right
            while can_be(r, r.x, r.y, r.w + step, r.h, s_max, l_max, a_max):
                r.w += step
                progress = True
            # grow left
            while can_be(r, r.x - step, r.y, r.w + step, r.h, s_max, l_max, a_max):
                r.x -= step
                r.w += step
                progress = True
            # grow up
            while can_be(r, r.x, r.y, r.w, r.h + step, s_max, l_max, a_max):
                r.h += step
                progress = True
            # grow down
            while can_be(r, r.x, r.y - step, r.w, r.h + step, s_max, l_max, a_max):
                r.y -= step
                r.h += step
                progress = True
            r.area = r.w * r.h
        if not progress:
            break

    # ── Snap-to-grid zero-gap pass ────────────────────────────────────────────
    # The growth loop above removes most slack but can leave isolated voids that
    # no single room borders rectangularly. This pass closes them deterministic-
    # ally by snapping every room edge to the nearest neighbouring room edge (or
    # the red line) along a shared grid, then expanding each empty grid cell into
    # whichever neighbouring room can absorb it as a rectangle. Pooja and the
    # fixed staircase are never resized so they stay compact.
    _snap_fill_gaps(fp, ix0, iy0, ix1, iy1)

    # ── Guaranteed zero-gap interior repartition ──────────────────────────────
    # Growth + snapping cannot always tile sparse layouts (voids bounded by red
    # lines and room corners rather than full edges). As a final guarantee we
    # repartition the interior region into a perfect, gap-free guillotine layout
    # that covers every square foot up to the setback red lines, keeping the
    # road-edge rooms (staircase / balcony / foyer) anchored on the road edge.
    _repartition_interior(fp, road_side, ix0, iy0, ix1, iy1)


def _repartition_interior(fp: FloorPlan, road_side: str,
                          ix0: float, iy0: float, ix1: float, iy1: float):
    """Re-tile the interior of the buildable box into a perfect zero-gap
    partition.

    The road-edge rooms (external_staircase, balcony, foyer) stay where the
    earlier passes anchored them on the road-facing edge. Everything else is
    laid out fresh as a guillotine partition of the remaining interior region,
    so the combined plan covers the whole setback rectangle with no gaps.

    Room footprints are sized in proportion to their current areas (which the
    growth pass already pushed toward each room's spec), then snapped exactly to
    the region bounds so the tiling is exact. Pooja is shrunk back to a compact
    footprint after tiling if the proportional split made it large, and
    forbidden adjacencies (bathroom/utility ↔ pooja) are separated afterwards.
    """
    edge = _road_edge(road_side)
    road_rooms = [r for r in fp.rooms if r.name in _ROAD_EDGE_ROOMS]
    interior = [r for r in fp.rooms if r.name not in _ROAD_EDGE_ROOMS]
    if not interior:
        return

    # Interior region = buildable box minus the road-edge band occupied by the
    # road rooms. The band thickness is the extent the road rooms reach inward.
    rx0, ry0, rx1, ry1 = ix0, iy0, ix1, iy1
    if road_rooms:
        # Derive the road-band thickness from the road rooms' own footprints
        # rather than their (possibly scattered) current positions: on tall or
        # wide plots an earlier pass may have stranded a road room (e.g. the
        # foyer) far from the road edge, which would otherwise collapse the
        # interior region to zero and skip the whole repartition. Use the
        # combined area spread evenly across the strip span, clamped so the band
        # never swallows the interior nor shrinks below the deepest room.
        box_w = ix1 - ix0
        box_h = iy1 - iy0
        road_area = sum(r.area for r in road_rooms) or 1.0
        if edge in ("bottom", "top"):
            span = box_w
            deepest = max((r.h for r in road_rooms), default=0.0)
            band = min(max(road_area / max(span, 1e-6), deepest), 0.5 * box_h)
            if edge == "bottom":
                ry0 = iy0 + band
            else:
                ry1 = iy1 - band
        else:
            span = box_h
            deepest = max((r.w for r in road_rooms), default=0.0)
            band = min(max(road_area / max(span, 1e-6), deepest), 0.5 * box_w)
            if edge == "left":
                rx0 = ix0 + band
            else:  # right
                rx1 = ix1 - band
    rx0 = max(rx0, ix0)
    ry0 = max(ry0, iy0)
    rx1 = min(rx1, ix1)
    ry1 = min(ry1, iy1)
    if rx1 - rx0 < 1.0 or ry1 - ry0 < 1.0:
        return

    # ── Tile the road band with the road-edge rooms (zero-gap) ──────────────────
    # The road rooms (staircase/balcony/foyer) were anchored on the road edge but
    # may leave voids in their strip. Re-tile the strip as a perfect partition so
    # there are no gaps against the red line, while keeping the rooms clustered
    # (they all stay in the same band, sharing walls).
    if len(road_rooms) >= 1:
        if edge in ("bottom", "top"):
            # horizontal strip along the road; stack rooms left→right, full height
            if edge == "bottom":
                bx0, by0, bx1, by1 = ix0, iy0, ix1, ry0
            else:
                bx0, by0, bx1, by1 = ix0, ry1, ix1, iy1
            strip_len = bx1 - bx0
            ordered = sorted(road_rooms, key=lambda r: r.x)
            tot_a = sum(r.area for r in ordered) or 1.0
            x = bx0
            for k, r in enumerate(ordered):
                w = (bx1 - x) if k == len(ordered) - 1 else strip_len * (r.area / tot_a)
                r.x, r.y, r.w, r.h = round(x, 3), round(by0, 3), round(w, 3), round(by1 - by0, 3)
                r.area = r.w * r.h
                x += w
        else:
            # vertical strip along the road; stack rooms bottom→top, full width
            if edge == "left":
                bx0, by0, bx1, by1 = ix0, iy0, rx0, iy1
            else:  # right
                bx0, by0, bx1, by1 = rx1, iy0, ix1, iy1
            strip_len = by1 - by0
            ordered = sorted(road_rooms, key=lambda r: r.y)
            tot_a = sum(r.area for r in ordered) or 1.0
            y = by0
            for k, r in enumerate(ordered):
                h = (by1 - y) if k == len(ordered) - 1 else strip_len * (r.area / tot_a)
                r.x, r.y, r.w, r.h = round(bx0, 3), round(y, 3), round(bx1 - bx0, 3), round(h, 3)
                r.area = r.w * r.h
                y += h

    region_w = rx1 - rx0
    region_h = ry1 - ry0

    # ── Classify interior rooms ────────────────────────────────────────────────
    # FILLERS are large rooms allowed to stretch to consume slack; COMPACT rooms
    # (pooja, bathrooms, lift, utility) keep a small spec footprint so they never
    # bloat. Every row is anchored by exactly one filler that swallows whatever
    # width the compacts in that row leave over → zero gaps, compact small rooms.
    FILLERS = {"living_room", "bedroom_01", "study", "kitchen", "dining_room"}
    COMPACT_FORBIDDEN = {"common_bathroom", "attached_bathroom", "utility_area"}

    fillers = [r for r in interior if r.name in FILLERS]
    compacts = [r for r in interior if r.name not in FILLERS]
    if not fillers:
        # Degenerate: no stretcher available — promote the largest room.
        interior.sort(key=lambda r: r.area, reverse=True)
        fillers = [interior[0]]
        compacts = interior[1:]

    nrows = len(fillers)

    def compact_w(rm) -> float:
        """A compact room's fixed width inside its band (clamped to spec)."""
        rng = ROOM_SIZE_RANGES.get(rm.name)
        if rng:
            (w_lo, w_hi), _ = rng
            return max(w_lo, min(rm.w if rm.w > 0 else w_lo, w_hi))
        return max(2.0, min(rm.w, 6.0))

    # ── Deliberate compact grouping (NOT round-robin) ─────────────────────────
    # The within-band layout always snaps the last room to the far red line, so
    # whatever forbidden room is in a band lands at the same x-end as pooja does
    # in the pooja band. If a forbidden band is vertically adjacent to the pooja
    # band they then share that band wall → forbidden adjacency. Round-robin
    # spreads one compact per band, leaving NO clean separator band.
    #
    # Instead we group compacts so that:
    #   • pooja_room gets its OWN band (no forbidden room beside it),
    #   • the COMPACT_FORBIDDEN rooms are packed together into as few bands as
    #     possible (sharing bands when their fixed widths fit the region),
    #   • lift (safe next to everything) fills in wherever convenient,
    # leaving at least one filler-only "clean" band free to act as a vertical
    # separator between the pooja band and any forbidden band.
    fillers.sort(key=lambda r: r.area, reverse=True)
    rows: list[dict] = [{"filler": f, "compacts": []} for f in fillers]

    pooja_c = [c for c in compacts if c.name == "pooja_room"]
    forb_c = [c for c in compacts if c.name in COMPACT_FORBIDDEN]
    safe_c = [c for c in compacts if c.name != "pooja_room"
              and c.name not in COMPACT_FORBIDDEN]   # lift, etc.

    # The compacts must leave the filler at least this much width to stay usable.
    FILLER_MIN_W = 7.0
    forb_budget = max(2.0, region_w - FILLER_MIN_W)

    assigned = 0   # number of bands consumed by compact groups so far

    def place_group(items, max_w):
        """Pack `items` into consecutive bands (starting at the first free band)
        without exceeding `max_w` of fixed compact width per band. Returns the
        set of band indices used."""
        nonlocal assigned
        used = []
        bi = assigned
        for it in items:
            w = compact_w(it)
            # open a new band if the current one would overflow or none open yet
            if not used or sum(compact_w(c) for c in rows[bi]["compacts"]) + w > max_w:
                if assigned >= len(rows):
                    bi = max(range(len(rows)),
                             key=lambda k: -sum(compact_w(c) for c in rows[k]["compacts"]))
                else:
                    bi = assigned
                    assigned += 1
                if bi not in used:
                    used.append(bi)
            rows[bi]["compacts"].append(it)
        return used

    # Pooja first → its own dedicated band.
    pooja_bands_idx = place_group(pooja_c, forb_budget) if pooja_c else []
    # Forbidden rooms → packed together (their own band(s)), never the pooja band.
    forb_bands_idx = place_group(forb_c, forb_budget) if forb_c else []
    # Safe compacts (lift) → any band with room; prefer a forbidden band so we do
    # not consume a clean separator band.
    for it in safe_c:
        w = compact_w(it)
        cand = [k for k in range(len(rows))
                if sum(compact_w(c) for c in rows[k]["compacts"]) + w <= forb_budget]
        if forb_bands_idx:
            pref = [k for k in cand if k in forb_bands_idx]
            cand = pref or cand
        target = (min(cand, key=lambda k: sum(compact_w(c) for c in rows[k]["compacts"]))
                  if cand else
                  min(range(len(rows)), key=lambda k: sum(compact_w(c) for c in rows[k]["compacts"])))
        rows[target]["compacts"].append(it)

    # ── Band ordering: keep pooja bands away from forbidden bands ─────────────
    # Guarantee no band that contains pooja is directly above/below a band that
    # contains a forbidden room, by inserting a clean (filler-only) band between
    # them. Order: [clean...] [forbidden bands] [clean separator] [pooja bands]
    # [clean...]. The clean separator is mandatory whenever both groups exist.
    def has_pooja(row) -> bool:
        return any(c.name == "pooja_room" for c in row["compacts"])

    def has_forb(row) -> bool:
        return any(c.name in COMPACT_FORBIDDEN for c in row["compacts"])

    def clean(row) -> bool:
        return not has_pooja(row) and not has_forb(row)

    if len(rows) > 1:
        pooja_bands = [r for r in rows if has_pooja(r)]
        forb_bands = [r for r in rows if has_forb(r) and not has_pooja(r)]
        cleans = [r for r in rows if clean(r)]

        if pooja_bands and forb_bands and cleans:
            # forbidden group, clean separator, pooja group, remaining cleans
            sep = cleans[:1]
            rest = cleans[1:]
            # put a clean band against the road edge too when one is spare
            lead = rest[:1]
            spare = rest[1:]
            ordered_rows = lead + forb_bands + sep + pooja_bands + spare
            seen, dedup = set(), []
            for r in ordered_rows:
                if id(r) not in seen:
                    seen.add(id(r)); dedup.append(r)
            for r in rows:                       # safety: include any stragglers
                if id(r) not in seen:
                    seen.add(id(r)); dedup.append(r)
            rows = dedup
        elif pooja_bands and forb_bands:
            # No clean band available: fall back to pushing pooja to the far end
            # (best effort; the within-band filler shield still helps).
            rows = forb_bands + [r for r in rows if r not in forb_bands
                                 and not has_pooja(r)] + pooja_bands
        elif cleans:
            # No conflicting groups both present — keep a clean band by the road.
            rows = [cleans[0]] + [r for r in rows if r not in cleans] + cleans[1:]

        if edge == "top":
            rows = rows[::-1]

    # Row heights ∝ that row's total target area (filler + its compacts), so the
    # big living/bedroom bands stay generous and the band sum exactly fills the
    # region height (last row snapped to the red line).
    def row_area(row) -> float:
        return row["filler"].area + sum(c.area for c in row["compacts"])

    tot = sum(row_area(r) for r in rows) or 1.0

    # Pre-compute band heights ∝ row area, then cap the band that holds pooja to
    # pooja's max long side (8.5 ft) so pooja stays compact; redistribute the
    # freed height to the other bands so the column still fills exactly.
    POOJA_MAX = 8.5
    heights = [region_h * (row_area(r) / tot) for r in rows]
    pooja_row = next((i for i, r in enumerate(rows)
                      if any(c.name == "pooja_room" for c in r["compacts"])), None)
    if pooja_row is not None and heights[pooja_row] > POOJA_MAX:
        freed = heights[pooja_row] - POOJA_MAX
        heights[pooja_row] = POOJA_MAX
        others = [i for i in range(len(rows)) if i != pooja_row]
        oh = sum(heights[i] for i in others) or 1.0
        for i in others:
            heights[i] += freed * (heights[i] / oh)

    y = ry0
    for r_i, row in enumerate(rows):
        rh = (ry1 - y) if r_i == len(rows) - 1 else heights[r_i]

        # Within-band ordering must satisfy three things at once:
        #   1. The strip-facing end of every band must be a FILLER (or lift):
        #      the road foyer is forbidden next to pooja AND next to the
        #      bathrooms/utility, but is fine next to fillers/lift.
        #   2. Pooja must not be adjacent to a forbidden bathroom/utility.
        #   3. Forbidden rooms must sit at a consistent interior end so their
        #      x-range never overlaps pooja's x-range in the band above/below.
        # Layout (strip side first): [filler] [pooja] [other...] [forbidden...].
        # The filler shields the strip; pooja sits next to the filler (allowed);
        # the forbidden rooms cluster at the far interior end, separated from
        # pooja by the "other" compacts (and never sharing pooja's x-range
        # across bands because they are always at the far end).
        forb = [c for c in row["compacts"] if c.name in COMPACT_FORBIDDEN]
        pooja = [c for c in row["compacts"] if c.name == "pooja_room"]
        other = [c for c in row["compacts"]
                 if c.name not in COMPACT_FORBIDDEN and c.name != "pooja_room"]
        if edge in ("left", "right"):
            # Side road. Anchor each group to a FIXED x-coordinate that does not
            # depend on the (variable-width) filler, so x-ranges stay disjoint
            # across vertically-adjacent bands regardless of band order:
            #   • forbidden rooms (bathrooms/utility) are pinned to the FAR
            #     interior end — AWAY from the road strip — so the foyer that
            #     lives in the strip can never end up sharing a wall with them.
            #   • pooja is pinned toward the strip end; pooja is SAFE next to the
            #     balcony/external_staircase that share the strip, and the foyer
            #     (forbidden vs pooja) is re-stacked clear of it below.
            #   • the wide slack filler sits between forbidden and pooja.
            # left  strip = low-x  -> far end = high-x (rx1): forb snapped to rx1
            # right strip = high-x -> far end = low-x  (rx0): forb starts at rx0
            if edge == "left":
                ordered = pooja + [row["filler"]] + other + forb
            else:  # right
                ordered = forb + other + [row["filler"]] + pooja
        else:
            # Top/bottom road: the strip is handled by band ordering. Within the
            # band, anchor forbidden rooms at the low-x end and pooja at the
            # high-x end, with the filler between them, so pooja's x-range never
            # overlaps a forbidden room's x-range in the band above/below.
            ordered = forb + other + [row["filler"]] + pooja

        # Compute widths: compacts fixed, filler takes the remainder.
        fixed_w = sum(compact_w(c) for c in ordered if c is not row["filler"])
        filler_w = max(2.0, region_w - fixed_w)

        x = rx0
        last = ordered[-1]
        for rm in ordered:
            if rm is last:
                rw = rx1 - x                       # snap to the red line
            elif rm is row["filler"]:
                rw = filler_w
            else:
                rw = compact_w(rm)
            rm.x = round(x, 3)
            rm.y = round(y, 3)
            rm.w = round(rw, 3)
            rm.h = round(rh, 3)
            rm.area = rm.w * rm.h
            x = rm.x + rm.w
        y += rh

    # ── Re-stack the side road strip to keep the foyer away from pooja ─────────
    # For left/right roads the road strip runs the full plot height and abuts
    # the interior region along its whole edge. The foyer is forbidden next to
    # pooja, so order the road rooms so the foyer's y-segment does NOT overlap
    # pooja's band; balcony/external_staircase (allowed beside pooja) take the
    # segment facing pooja instead.
    if edge in ("left", "right") and road_rooms:
        # Forbidden rooms (bathrooms/utility) and pooja now sit at the strip end
        # of their bands (pooja for right roads, forbidden for left roads, per
        # the within-band order above). The foyer is forbidden next to BOTH
        # pooja and the bathrooms/utility, so the foyer's y-segment must avoid
        # the y-ranges of pooja AND every forbidden room that touches the strip.
        forb_block = {"common_bathroom", "attached_bathroom", "utility_area",
                      "pooja_room"}
        if edge == "left":
            bx0, by0, bx1, by1 = ix0, iy0, rx0, iy1
            strip_face_x = rx0          # interior rooms touch the strip at x=rx0
        else:  # right
            bx0, by0, bx1, by1 = rx1, iy0, ix1, iy1
            strip_face_x = rx1          # interior rooms touch the strip at x=rx1
        strip_w = bx1 - bx0

        # y-intervals along the strip that the foyer must NOT face: any forbidden
        # room whose body actually reaches the strip-facing wall.
        block_iv: list[tuple[float, float]] = []
        for r in interior:
            if r.name not in forb_block:
                continue
            touches = (abs((r.x) - strip_face_x) < 0.6) or \
                      (abs((r.x + r.w) - strip_face_x) < 0.6)
            if touches:
                block_iv.append((r.y, r.y + r.h))

        allowed = [r for r in road_rooms if r.name != "foyer"]
        foyers = [r for r in road_rooms if r.name == "foyer"]

        def tile_strip(ordered_rooms, segments):
            """Tile the strip in a single top-to-bottom pass. `segments` is a
            list of (lo, hi) y-spans (covering [by0,by1] with no gaps/overlaps)
            paired with the rooms that go in each span via `ordered_rooms` —
            here we just lay out one flat ordered list across [by0,by1] so the
            entrance rooms stay contiguous (cluster) and never overlap."""
            if not ordered_rooms:
                return
            tot_a = sum(r.area for r in ordered_rooms) or 1.0
            yy = by0
            for k, r in enumerate(ordered_rooms):
                h = (by1 - yy) if k == len(ordered_rooms) - 1 else \
                    (by1 - by0) * (r.area / tot_a)
                r.x = round(bx0, 3)
                r.y = round(yy, 3)
                r.w = round(strip_w, 3)
                r.h = round(h, 3)
                r.area = r.w * r.h
                yy += h

        if foyers and block_iv and allowed:
            # Decide whether the foyer block fits cleanly at the LOW-y end or the
            # HIGH-y end of the strip, clear of every blocked y-interval. The
            # foyer keeps its allowed-room neighbours adjacent (cluster intact):
            # we emit a single ordered list [foyer, allowed...] or
            # [allowed..., foyer] depending on which end is free.
            block_lo = min(lo for lo, _ in block_iv)
            block_hi = max(hi for _, hi in block_iv)
            foyer_a = sum(r.area for r in foyers)
            foyer_h = foyer_a / max(strip_w, 1e-6)
            # space available clear of the blocked band at each end
            low_free = block_lo - by0          # below all blocked rooms
            high_free = by1 - block_hi         # above all blocked rooms
            if high_free >= low_free and high_free >= foyer_h - 1e-6:
                # foyer at the HIGH-y end, allowed rooms below it (facing blocks)
                ordered = allowed + foyers
            elif low_free >= foyer_h - 1e-6:
                # foyer at the LOW-y end, allowed rooms above it
                ordered = foyers + allowed
            else:
                # neither end has enough clear room; keep foyer at the end with
                # the most clearance (best effort) — separator pass will nudge.
                ordered = (allowed + foyers) if high_free >= low_free \
                          else (foyers + allowed)
            tile_strip(ordered, None)
        else:
            tile_strip(sorted(road_rooms, key=lambda r: r.y), None)

    # Final safety separation in case rounding pushed a forbidden room flush to
    # pooja (pooja never moves; nudges its forbidden neighbour).
    _separate_forbidden_adjacencies(fp, ix0, iy0, ix1, iy1)


def _snap_fill_gaps(fp: FloorPlan, ix0: float, iy0: float,
                    ix1: float, iy1: float):
    """Close residual voids by assigning each empty grid cell to a neighbouring
    room. A cell is given to the adjacent room (preferring large primary rooms)
    that, after absorbing the cell, remains a single axis-aligned rectangle.
    Iterated to a fixpoint so chains of cells collapse into their neighbours.

    Rooms that must stay compact (pooja) or fixed (staircase) never absorb
    cells. Forbidden adjacency to pooja is respected: a cell touching pooja is
    only handed to a room allowed to sit beside pooja."""
    from .constants import get_adjacency_class, ADJ_FORBIDDEN

    fixed = set(FIXED_ROOM_DIMS.keys())
    NO_GROW = fixed | {"pooja_room"}
    PRIMARY = {"living_room", "bedroom_01", "study", "kitchen", "dining_room"}

    def grid_edges():
        xs = sorted({ix0, ix1, *[r.x for r in fp.rooms], *[r.x + r.w for r in fp.rooms]})
        ys = sorted({iy0, iy1, *[r.y for r in fp.rooms], *[r.y + r.h for r in fp.rooms]})
        xs = [x for x in xs if ix0 - 1e-6 <= x <= ix1 + 1e-6]
        ys = [y for y in ys if iy0 - 1e-6 <= y <= iy1 + 1e-6]
        return xs, ys

    def covered(cx, cy):
        for o in fp.rooms:
            if o.x - 1e-6 <= cx <= o.x + o.w + 1e-6 and \
               o.y - 1e-6 <= cy <= o.y + o.h + 1e-6:
                return o
        return None

    def ok(r, nx, ny, nw, nh):
        """The proposed rectangle for room r is in-bounds, overlap-free and
        does not put a forbidden room against pooja."""
        if nw < 0.5 or nh < 0.5:
            return False
        if nx < ix0 - 1e-6 or ny < iy0 - 1e-6 or nx + nw > ix1 + 1e-6 or ny + nh > iy1 + 1e-6:
            return False
        trial = Room(r.name, nx, ny, nw, nh)
        for o in fp.rooms:
            if o is r:
                continue
            if _rooms_overlap(trial, o):
                return False
            if get_adjacency_class(r.name, o.name) == ADJ_FORBIDDEN and trial.shares_wall(o):
                return False
        return True

    def absorb(cell):
        """Grow the best neighbouring room into `cell` (x0,y0,x1,y1), taking
        only the band the room can swallow while staying rectangular. Larger
        cells handled first; leftover bands close on later iterations."""
        cx0, cy0, cx1, cy1 = cell
        best = None  # (key, room, new_rect)
        for r in fp.rooms:
            if r.name in NO_GROW:
                continue
            rx0, ry0, rx1, ry1 = r.x, r.y, r.x + r.w, r.y + r.h
            cands = []
            # cell on r's RIGHT: r grows right over the band shared with r's
            # own height (clip cell vertically to r).
            if abs(rx1 - cx0) < 0.6:
                by0, by1 = max(ry0, cy0), min(ry1, cy1)
                if by1 - by0 >= 0.5 and abs(by0 - ry0) < 0.6 and abs(by1 - ry1) < 0.6:
                    cands.append((r.x, r.y, cx1 - r.x, r.h))
            # cell on r's LEFT
            if abs(rx0 - cx1) < 0.6:
                by0, by1 = max(ry0, cy0), min(ry1, cy1)
                if by1 - by0 >= 0.5 and abs(by0 - ry0) < 0.6 and abs(by1 - ry1) < 0.6:
                    cands.append((cx0, r.y, rx1 - cx0, r.h))
            # cell ABOVE r: r grows up over the band shared with r's own width
            if abs(ry1 - cy0) < 0.6:
                bx0, bx1 = max(rx0, cx0), min(rx1, cx1)
                if bx1 - bx0 >= 0.5 and abs(bx0 - rx0) < 0.6 and abs(bx1 - rx1) < 0.6:
                    cands.append((r.x, r.y, r.w, cy1 - r.y))
            # cell BELOW r
            if abs(ry0 - cy1) < 0.6:
                bx0, bx1 = max(rx0, cx0), min(rx1, cx1)
                if bx1 - bx0 >= 0.5 and abs(bx0 - rx0) < 0.6 and abs(bx1 - rx1) < 0.6:
                    cands.append((r.x, cy0, r.w, ry1 - cy0))
            for (nx, ny, nw, nh) in cands:
                if not ok(r, nx, ny, nw, nh):
                    continue
                prio = 0 if r.name in PRIMARY else 1
                gain = nw * nh - r.w * r.h
                key = (prio, -gain)
                if best is None or key < best[0]:
                    best = (key, r, (nx, ny, nw, nh))
        if best is None:
            return False
        _, r, (nx, ny, nw, nh) = best
        r.x, r.y, r.w, r.h = nx, ny, nw, nh
        r.area = r.w * r.h
        return True

    for _ in range(120):
        xs, ys = grid_edges()
        empty = []
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                a, b = xs[i], xs[i + 1]
                c, d = ys[j], ys[j + 1]
                if b - a < 0.5 or d - c < 0.5:
                    continue
                if covered((a + b) / 2, (c + d) / 2) is None:
                    empty.append((a, c, b, d))
        if not empty:
            break
        empty.sort(key=lambda e: (e[2] - e[0]) * (e[3] - e[1]), reverse=True)
        if not any(absorb(e) for e in empty):
            break


def generate_bhk1_population(plot_w: float, plot_h: float,
                             selected_optional: Optional[List[str]] = None,
                             road_side: str = "S", n: int = 10,
                             base_seed: int = 0) -> List[FloorPlan]:
    """Generate `n` distinct RAW 1BHK plans (default 10) for the same input.

    These are the free-form "AI Generated" layouts. Call
    :func:`optimise_bhk1` on each to obtain the cleaned "Optimised" layout."""
    plans = []
    for i in range(n):
        plans.append(generate_bhk1(plot_w, plot_h, selected_optional,
                                   road_side=road_side, seed=base_seed + i * 101,
                                   optimise=False))
    return plans
