"""
Synthetic floor-plan dataset generator.

Produces labelled floor-plan samples for 1/2/3/4 BHK by sampling plot sizes,
road sides and optional-room selections, generating a layout with the existing
rule-based generators, and exporting each plan as a graph record:

    {
      "bhk": "1BHK",
      "plot_w": 30.0, "plot_h": 50.0, "road_side": "S",
      "rooms": [
        {"name": "living_room", "x":.., "y":.., "w":.., "h":..,
         "nx":.., "ny":.., "nw":.., "nh":..},   # n* are 0..1 normalised
        ...
      ],
      "adjacency": [[0,1,...], ...]               # NxN 0/1 wall-sharing matrix
    }

Records are written to  data/floorplans/all_plans.jsonl  (one JSON per line).
Run the companion `segregate_dataset.py` to split by BHK group.

Usage:
    python scripts/generate_dataset.py --per-bhk 300
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

# allow `from core...` when run as a script
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.bhk1 import generate_bhk1, select_rooms as bhk1_select          # noqa: E402
from core.generator import generate_floorplan                              # noqa: E402
from core.constants import (ROOM_CONFIGS, BHK1_OPTIONAL_PRIORITY)          # noqa: E402

OUT_DIR = ROOT / "data" / "floorplans"
OUT_FILE = OUT_DIR / "all_plans.jsonl"

ROAD_SIDES = ["S", "N", "E", "W"]

# Plot-size sampling ranges (feet) per BHK — bigger homes => bigger plots.
PLOT_RANGES = {
    "1BHK": ((25, 35), (40, 55)),
    "2BHK": ((30, 42), (45, 65)),
    "3BHK": ((38, 50), (55, 80)),
    "4BHK": ((45, 60), (65, 95)),
}


def _build_adjacency(rooms):
    """NxN 0/1 matrix where entry is 1 if rooms share a wall."""
    n = len(rooms)
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rooms[i].shares_wall(rooms[j], tol=0.6, min_overlap=1.0):
                adj[i][j] = adj[j][i] = 1
    return adj


def _to_record(bhk, fp, plot_w, plot_h, road_side):
    rooms = []
    for r in fp.rooms:
        rooms.append({
            "name": r.name,
            "x": round(r.x, 2), "y": round(r.y, 2),
            "w": round(r.w, 2), "h": round(r.h, 2),
            "nx": round(r.x / plot_w, 4), "ny": round(r.y / plot_h, 4),
            "nw": round(r.w / plot_w, 4), "nh": round(r.h / plot_h, 4),
        })
    return {
        "bhk": bhk,
        "plot_w": round(plot_w, 2), "plot_h": round(plot_h, 2),
        "road_side": road_side,
        "rooms": rooms,
        "adjacency": _build_adjacency(fp.rooms),
    }


def _gen_one(bhk, rng):
    (wlo, whi), (hlo, hhi) = PLOT_RANGES[bhk]
    plot_w = round(rng.uniform(wlo, whi), 1)
    plot_h = round(rng.uniform(hlo, hhi), 1)
    road_side = rng.choice(ROAD_SIDES)

    if bhk == "1BHK":
        # randomly select a subset of optionals
        optionals = list(BHK1_OPTIONAL_PRIORITY.keys())
        k = rng.randint(0, len(optionals))
        selected = rng.sample(optionals, k)
        fp = generate_bhk1(plot_w, plot_h, selected,
                           road_side=road_side, seed=rng.randint(0, 10**6))
    else:
        room_names = list(ROOM_CONFIGS[bhk])
        fp = generate_floorplan(room_names, plot_w, plot_h,
                                seed=rng.randint(0, 10**6))
    return _to_record(bhk, fp, plot_w, plot_h, road_side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bhk", type=int, default=300,
                    help="number of samples to generate per BHK type")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = {b: 0 for b in PLOT_RANGES}
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        for bhk in PLOT_RANGES:
            made = 0
            attempts = 0
            while made < args.per_bhk and attempts < args.per_bhk * 5:
                attempts += 1
                try:
                    rec = _gen_one(bhk, rng)
                except Exception:
                    continue
                if not rec["rooms"]:
                    continue
                fh.write(json.dumps(rec) + "\n")
                made += 1
                counts[bhk] += 1

    total = sum(counts.values())
    print(f"Wrote {total} plans -> {OUT_FILE}")
    for b, c in counts.items():
        print(f"  {b}: {c}")


if __name__ == "__main__":
    main()
