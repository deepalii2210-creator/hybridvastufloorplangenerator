"""
Segregate the combined floor-plan dataset into 1/2/3/4 BHK groups.

Reads  data/floorplans/all_plans.jsonl  and writes one file per BHK group:

    data/floorplans/group_1bhk.jsonl
    data/floorplans/group_2bhk.jsonl
    data/floorplans/group_3bhk.jsonl
    data/floorplans/group_4bhk.jsonl

Usage:
    python scripts/segregate_dataset.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "floorplans"
ALL_FILE = DATA_DIR / "all_plans.jsonl"

GROUP_FILES = {
    "1BHK": DATA_DIR / "group_1bhk.jsonl",
    "2BHK": DATA_DIR / "group_2bhk.jsonl",
    "3BHK": DATA_DIR / "group_3bhk.jsonl",
    "4BHK": DATA_DIR / "group_4bhk.jsonl",
}


def main():
    if not ALL_FILE.is_file():
        print(f"Missing {ALL_FILE}. Run generate_dataset.py first.")
        sys.exit(1)

    buckets = defaultdict(list)
    with open(ALL_FILE, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            buckets[rec.get("bhk", "?")].append(rec)

    for bhk, path in GROUP_FILES.items():
        recs = buckets.get(bhk, [])
        with open(path, "w", encoding="utf-8") as out:
            for rec in recs:
                out.write(json.dumps(rec) + "\n")
        print(f"  {bhk}: {len(recs)} -> {path.name}")

    unknown = {k: len(v) for k, v in buckets.items() if k not in GROUP_FILES}
    if unknown:
        print("  (ungrouped)", unknown)


if __name__ == "__main__":
    main()
