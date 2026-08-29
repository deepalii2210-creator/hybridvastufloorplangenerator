# ── Room Definitions ──────────────────────────────────────────────────────────
# Mandatory rooms in every plan (per professor's spec)
COMMON_ROOMS = [
    "external_staircase",
    "foyer",
    "living_room",
    "kitchen",
    "dining_room",
    "utility_area",
    "common_bathroom",
    "master_bedroom",
    "attached_bathroom",
]

# Optional rooms the user can opt-in via checkboxes
OPTIONAL_ROOMS = [
    "bedroom_01",
    "bedroom_02",
    "bedroom_03",
    "balcony",
    "study",
    "pooja_room",
    "lift",
]
# ── 1BHK specification (per professor's spec) ─────────────────────────────────
# Core rooms that always go in a 1BHK plan.
BHK1_CORE_ROOMS = [
    "living_room",
    "kitchen",
    "bedroom_01",
    "common_bathroom",
    "balcony",
]
# Always added regardless of selection.
BHK1_MANDATORY_EXTRA = ["external_staircase", "foyer"]
# Optional rooms with their priority (lower number = higher priority).
# Added if selected, or if space remains after the selected + core rooms.
BHK1_OPTIONAL_PRIORITY = {
    "utility_area":      1,   # P1
    "dining_room":       2,   # P2
    "lift":              3,   # P3
    "pooja_room":        4,   # P4
    "study":             5,   # P5
    "attached_bathroom": 6,   # P6
}
# Rooms whose footprint is fixed regardless of the chosen size range.
# (width, height) in feet — the longer edge is treated as `length`.
FIXED_ROOM_DIMS = {
    "external_staircase": (7.0, 16.0),   # always 16' x 7'
}
# In a 1BHK the longer side of every (non-fixed) room equals 1.5x the chosen
# shorter side.
BHK1_ASPECT_RATIO = 1.5

ROOM_CONFIGS = {
    "1BHK": BHK1_CORE_ROOMS + BHK1_MANDATORY_EXTRA,
    "2BHK": ["master_bedroom", "bedroom_01", "kitchen", "living_room",
             "dining_room", "common_bathroom", "attached_bathroom", "foyer", "balcony"],
    "3BHK": ["master_bedroom", "bedroom_01", "bedroom_02", "kitchen",
             "living_room", "dining_room", "common_bathroom", "attached_bathroom",
             "pooja_room", "foyer", "balcony", "utility_area"],
    "3BHK+Study": ["master_bedroom", "bedroom_01", "bedroom_02", "kitchen",
                   "living_room", "dining_room", "common_bathroom", "attached_bathroom",
                   "pooja_room", "foyer", "balcony", "utility_area", "study"],
    "4BHK": ["master_bedroom", "bedroom_01", "bedroom_02", "bedroom_03", "kitchen",
             "living_room", "dining_room", "common_bathroom", "attached_bathroom",
             "pooja_room", "foyer", "balcony", "utility_area"],
}

# Min / Max area in sq ft per room type (latest guide table).
ROOM_MIN_AREA = {
    "master_bedroom":   150,   # 10 x 15
    "bedroom_01":        96,   # 8 x 12
    "bedroom_02":        96,
    "bedroom_03":        96,
    "kitchen":           77,   # 7 x 11
    "living_room":      126,   # 9 x 14
    "dining_room":       40,   # 5 x 8
    "common_bathroom":   24,   # 4 x 6
    "attached_bathroom": 24,
    "powder_room":       20,
    "foyer":             24,   # 4 x 6
    "internal_corridor": 30,
    "balcony":           15,   # 3 x 5
    "pooja_room":        15,   # 3 x 5
    "utility_area":      24,   # 4 x 6
    "study":             72,
    "external_staircase":48,
    "lift":              20,   # 4 x 5
}

ROOM_MAX_AREA = {
    "master_bedroom":   384,   # 16 x 24
    "bedroom_01":       216,   # 12 x 18
    "bedroom_02":       216,
    "bedroom_03":       216,
    "kitchen":          150,   # 10 x 15
    "living_room":      216,   # 12 x 18
    "dining_room":      126,   # 9 x 14
    "common_bathroom":   77,   # 7 x 11
    "attached_bathroom": 77,
    "powder_room":       50,
    "foyer":             54,   # 6 x 9
    "internal_corridor":150,
    "balcony":         9999,   # no fixed max in guide table
    "pooja_room":        64,   # 8 x 8
    "utility_area":      54,   # 6 x 9
    "study":            154,
    "external_staircase":112,
    "lift":              35,   # 5 x 7
}

# (width, height/length) ranges in feet aligned with the latest guide table.
ROOM_SIZE_RANGES = {
    "external_staircase": ((6, 8),     (8, 11)),
    "foyer":              ((4, 6),     (6, 9)),
    "living_room":        ((9, 12),    (14, 18)),
    "dining_room":        ((5, 9),     (8, 14)),
    "kitchen":            ((7, 10),    (11, 15)),
    "utility_area":       ((4, 6),     (6, 9)),
    "master_bedroom":     ((10, 16),   (15, 24)),
    "attached_bathroom":  ((4, 7),     (6, 11)),
    "bedroom_01":         ((8, 12),    (12, 18)),
    "bedroom_02":         ((8, 12),    (12, 18)),
    "bedroom_03":         ((8, 12),    (12, 18)),
    "common_bathroom":    ((4, 7),     (6, 11)),
    # Pooja must stay small (Rules N.xlsx: width 3-5 ft). Length kept compact.
    "pooja_room":         ((3, 5),     (5, 7)),
    "balcony":            ((3.3, 6.5), (5, 20)),
    "study":              ((8, 12),    (9, 14)),
    # Lift per Rules N.xlsx: width 3.6-4.9 ft.
    "lift":               ((3.6, 4.9), (5, 7)),
    "internal_corridor":  ((3, 4),     (10, 30)),
}

CORRIDOR_WIDTH_MIN = 3.0
CORRIDOR_WIDTH_MAX = 4.0

# Room display colors
ROOM_COLORS = {
    "master_bedroom":   "#1565C0",
    "bedroom_01":       "#1976D2",
    "bedroom_02":       "#1E88E5",
    "bedroom_03":       "#2196F3",
    "kitchen":          "#B71C1C",
    "living_room":      "#2E7D32",
    "dining_room":      "#388E3C",
    "common_bathroom":  "#F9A825",
    "attached_bathroom":"#F57F17",
    "powder_room":      "#FF8F00",
    "foyer":            "#6A1B9A",
    "internal_corridor":"#78909C",
    "balcony":          "#00695C",
    "pooja_room":       "#E65100",
    "utility_area":     "#4E342E",
    "study":            "#283593",
    "external_staircase":"#455A64",
    "lift":              "#212121",
}

# Required adjacencies (legacy single-tier list, kept for back-compat).
# The 4-tier matrix below is the source of truth used by scoring.
REQUIRED_ADJACENCIES = [
    ("kitchen",        "dining_room",      1.0),
    ("dining_room",    "living_room",      0.9),
    ("living_room",    "foyer",            1.0),
    ("master_bedroom", "attached_bathroom",1.0),
    ("bedroom_01",     "common_bathroom",  0.8),
    ("bedroom_02",     "common_bathroom",  0.8),
    ("kitchen",        "utility_area",     0.7),
    ("pooja_room",     "living_room",      0.6),
    ("living_room",    "balcony",          0.7),
    ("dining_room",    "kitchen",          1.0),
    ("foyer",          "living_room",      0.9),
]

# ── 4-tier adjacency matrix (from professor's table) ─────────────────────────
# Each pair maps to one of: HIGH, MED, LOW, ZERO, FORBIDDEN.
#   HIGH      → must share a wall          (+1.0 contribution)
#   MED       → close / open path          (+0.5)
#   LOW       → indirect / via passage     (+0.2)
#   ZERO      → strictly separate          (penalty −0.5 if adjacent)
#   FORBIDDEN → must NEVER share a wall    (penalty −1.0)
# `bedroom` here means any of bedroom_01/02/03.

ADJ_HIGH = "HIGH"
ADJ_MED  = "MED"
ADJ_LOW  = "LOW"
ADJ_ZERO = "ZERO"
ADJ_FORBIDDEN = "FORBIDDEN"

ADJ_WEIGHTS = {
    ADJ_HIGH: 1.0,
    ADJ_MED:  0.5,
    ADJ_LOW:  0.2,
    ADJ_ZERO: -0.5,
    ADJ_FORBIDDEN: -1.0,
}

ADJACENCY_MATRIX = {
    # Foyer (Entry Gate)
    ("foyer", "living_room"):       ADJ_HIGH,
    ("foyer", "dining_room"):       ADJ_MED,
    ("foyer", "pooja_room"):        ADJ_FORBIDDEN,
    ("foyer", "common_bathroom"):   ADJ_FORBIDDEN,
    ("foyer", "attached_bathroom"): ADJ_FORBIDDEN,
    ("foyer", "kitchen"):           ADJ_ZERO,
    ("foyer", "utility_area"):      ADJ_ZERO,
    ("foyer", "balcony"):           ADJ_ZERO,
    ("foyer", "master_bedroom"):    ADJ_ZERO,
    ("foyer", "bedroom_01"):        ADJ_ZERO,
    ("foyer", "bedroom_02"):        ADJ_ZERO,
    ("foyer", "bedroom_03"):        ADJ_ZERO,

    # Living (Common Core)
    ("living_room", "dining_room"): ADJ_HIGH,
    ("living_room", "balcony"):     ADJ_HIGH,
    ("living_room", "pooja_room"):  ADJ_MED,
    ("living_room", "master_bedroom"): ADJ_LOW,
    ("living_room", "bedroom_01"):  ADJ_LOW,
    ("living_room", "bedroom_02"):  ADJ_LOW,
    ("living_room", "bedroom_03"):  ADJ_LOW,
    ("living_room", "common_bathroom"): ADJ_LOW,
    ("living_room", "utility_area"):ADJ_ZERO,

    # Kitchen (Service Hub)
    ("kitchen", "dining_room"):     ADJ_HIGH,
    ("kitchen", "utility_area"):    ADJ_HIGH,
    ("kitchen", "common_bathroom"): ADJ_ZERO,
    ("kitchen", "attached_bathroom"): ADJ_ZERO,
    ("kitchen", "pooja_room"):      ADJ_ZERO,
    ("kitchen", "balcony"):         ADJ_ZERO,
    ("kitchen", "master_bedroom"):  ADJ_ZERO,
    ("kitchen", "bedroom_01"):      ADJ_ZERO,
    ("kitchen", "bedroom_02"):      ADJ_ZERO,
    ("kitchen", "bedroom_03"):      ADJ_ZERO,

    # Dining (Social Transition)
    ("dining_room", "pooja_room"):  ADJ_MED,
    ("dining_room", "balcony"):     ADJ_MED,
    ("dining_room", "common_bathroom"): ADJ_LOW,
    ("dining_room", "bedroom_01"):  ADJ_LOW,
    ("dining_room", "bedroom_02"):  ADJ_LOW,
    ("dining_room", "bedroom_03"):  ADJ_LOW,
    ("dining_room", "utility_area"):ADJ_ZERO,

    # Bedrooms (Private 1)
    ("bedroom_01", "common_bathroom"): ADJ_HIGH,
    ("bedroom_02", "common_bathroom"): ADJ_HIGH,
    ("bedroom_03", "common_bathroom"): ADJ_HIGH,
    ("bedroom_01", "balcony"):      ADJ_LOW,
    ("bedroom_02", "balcony"):      ADJ_LOW,
    ("bedroom_03", "balcony"):      ADJ_LOW,
    ("bedroom_01", "utility_area"): ADJ_LOW,
    ("bedroom_02", "utility_area"): ADJ_LOW,
    ("bedroom_03", "utility_area"): ADJ_LOW,
    ("bedroom_01", "pooja_room"):   ADJ_LOW,
    ("bedroom_02", "pooja_room"):   ADJ_LOW,
    ("bedroom_03", "pooja_room"):   ADJ_LOW,
    # Inter-bedroom sharing is normal in row plans
    ("bedroom_01", "bedroom_02"):   ADJ_LOW,
    ("bedroom_02", "bedroom_03"):   ADJ_LOW,
    ("bedroom_01", "bedroom_03"):   ADJ_LOW,
    ("master_bedroom", "bedroom_01"): ADJ_LOW,
    ("master_bedroom", "bedroom_02"): ADJ_LOW,
    ("master_bedroom", "bedroom_03"): ADJ_LOW,

    # Master bedroom (Private 2)
    ("master_bedroom", "attached_bathroom"): ADJ_HIGH,
    ("master_bedroom", "balcony"):  ADJ_HIGH,
    ("master_bedroom", "pooja_room"): ADJ_LOW,
    ("master_bedroom", "utility_area"): ADJ_LOW,

    # Bathrooms (Wet Zone 1)
    ("common_bathroom", "pooja_room"):    ADJ_FORBIDDEN,
    ("attached_bathroom", "pooja_room"):  ADJ_FORBIDDEN,
    ("common_bathroom", "utility_area"):  ADJ_ZERO,
    ("attached_bathroom", "utility_area"):ADJ_ZERO,
    ("common_bathroom", "balcony"):       ADJ_ZERO,
    ("attached_bathroom", "balcony"):     ADJ_ZERO,

    # Utility (Service Wet Zone) — pairing handled above

    # Balcony (Outer Shell) — pairs handled above

    # Pooja (Sacred Space)
    ("pooja_room", "utility_area"): ADJ_FORBIDDEN,
}

def get_adjacency_class(a: str, b: str) -> str:
    """Look up the (a,b) adjacency class regardless of order. Bedrooms
    canonicalise to themselves; unspecified pairs default to LOW."""
    if (a, b) in ADJACENCY_MATRIX:
        return ADJACENCY_MATRIX[(a, b)]
    if (b, a) in ADJACENCY_MATRIX:
        return ADJACENCY_MATRIX[(b, a)]
    return ADJ_LOW

# Vastu rules per the 3-tier spec on the guide's notes.
# Format: (rule_name, room_name, preferred_zones, weight)
# Zones: NE, N, NW, W, SW, S, SE, E, Centre
#
# HIGH (weight 1.0): the canonical ideal zone for each critical room
# MED  (weight 0.5): acceptable secondary placements
# LOW  (weight 0.2): tolerable fallback placements
VASTU_RULES = [
    # ── HIGH importance — weight 1.0 ──
    ("Pooja NE",            "pooja_room",        ["NE"],      1.0),
    ("Kitchen SE",          "kitchen",           ["SE"],      1.0),
    ("Washrooms NW",        "common_bathroom",   ["NW"],      1.0),
    ("Washrooms NW (att)",  "attached_bathroom", ["NW"],      1.0),
    ("Entrance E",          "foyer",             ["E"],       1.0),
    ("Master Bedroom SW",   "master_bedroom",    ["SW"],      1.0),

    # ── MED importance — weight 0.5 ──
    ("Pooja N (alt)",       "pooja_room",        ["N"],       0.5),
    ("Washrooms SE (alt)",  "common_bathroom",   ["SE"],      0.5),
    ("Washrooms SE (att)",  "attached_bathroom", ["SE"],      0.5),
    ("Kitchen S/E (alt)",   "kitchen",           ["S", "E"],  0.5),
    ("Entrance N (alt)",    "foyer",             ["N"],       0.5),
    ("Staircase S",         "external_staircase",["S"],       0.5),
    ("Living N",            "living_room",       ["N"],       0.5),

    # ── LOW importance — weight 0.2 ──
    ("Entrance W (last)",   "foyer",             ["W"],       0.2),
    ("Master Bedroom S",    "master_bedroom",    ["S"],       0.2),
]

# Climate zones
CLIMATE_ZONES = {
    "Hot-Dry (Rajasthan, Gujarat)":      {"wwr": 0.15, "orientation": "EW", "buffer": "W"},
    "Hot-Humid (Mumbai, Chennai, Kochi)":{"wwr": 0.25, "orientation": "EW", "buffer": "W"},
    "Composite (Delhi, Bengaluru, Pune)":{"wwr": 0.20, "orientation": "EW", "buffer": "SW"},
    "Cold (Shimla, Dehradun)":           {"wwr": 0.35, "orientation": "NS", "buffer": "N"},
    "Warm-Humid (Kolkata, Bhubaneswar)": {"wwr": 0.22, "orientation": "EW", "buffer": "W"},
}

# India construction cost per sqft (₹) by finishing level
COST_PER_SQFT = {
    "Basic":    1800,
    "Standard": 2400,
    "Premium":  3200,
}

PLUMBING_COST_PER_METER = 2500   # ₹ per metre of pipe run
WALL_COST_PER_METER     = 1200   # ₹ per metre of wall (material only)
