"""Optional GPT-backed layout proposal for Peak Optimised stage.

This module never logs or prints API keys. If OPENAI_API_KEY is absent or the
API returns invalid JSON/geometry, callers should fall back to the deterministic
rule-based optimiser.
"""

from __future__ import annotations

import json
import os
from typing import Iterable

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None

from core.constants import ROOM_SIZE_RANGES


MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _load_api_key() -> str | None:
    if load_dotenv is not None:
        load_dotenv()
    return os.getenv("OPENAI_API_KEY")


def gpt_available() -> bool:
    return bool(_load_api_key())


def _room_range_text(room_name: str) -> str:
    (wlo, whi), (hlo, hhi) = ROOM_SIZE_RANGES.get(room_name, ((4, 14), (5, 18)))
    return f"{room_name}: width {wlo}-{whi} ft, length {hlo}-{hhi} ft"


def _system_prompt() -> str:
    return (
        "You are an architectural floor-plan optimiser for Indian residential plots. "
        "Return ONLY valid JSON. No markdown. No explanations. "
        "Use rectangular rooms in feet. x grows east/right; y grows north/up. "
        "All boxes must be inside the buildable rectangle. No overlaps. "
        "Respect selected rooms exactly: do not add missing optional rooms, do not omit requested rooms. "
        "Include an internal_corridor/lobby rectangle unless the foyer directly touches living and all private rooms. "
        "Mandatory rules: foyer on road edge; entrance opens to foyer then living; kitchen never touches foyer; "
        "kitchen touches utility; dining touches kitchen and living; pooja does not touch washrooms/utility/kitchen; "
        "attached wash touches master bedroom; balcony touches road/front edge; corridor connects rooms and must end with rooms. "
        "HARD specification limits (never violate): "
        "(1) Pooja room MUST stay small: width 3-5 ft, length 5-7 ft; never enlarge it to fill space. "
        "(2) Washrooms/bathrooms MUST NOT be adjacent to the pooja room (no shared wall). "
        "(3) Balcony, external_staircase and foyer should come TOGETHER as one entrance cluster on the front/road side. "
        "(4) Leave NO empty gaps: rooms must fill the buildable rectangle right up to the setback lines. "
        "(5) Keep every room within its given width/length range; do not over-stretch small rooms (pooja, washrooms, utility, lift). "
        "Prefer Vastu: pooja NE/N, kitchen SE/S/E, master SW/S, washrooms NW/SE, living N. "
        "Return JSON object: {\"boxes\": [{\"name\": str, \"x\": number, \"y\": number, \"w\": number, \"h\": number}]}"
    )


STYLE_VARIANTS = [
    "Classical Vastu emphasis: Kitchen in SE corner, Master Bedroom in SW corner, "
    "Pooja in NE corner, Living in N, washrooms in NW. Strict rectangular grid.",
    "Alternate Vastu emphasis: Kitchen on E wall (centre), Master Bedroom on S wall, "
    "Pooja N-centre, Dining adjacent to kitchen, balcony on front frontage.",
    "Central core layout: Pooja/Lobby central with rooms ringed around. Kitchen SE, "
    "Master at S corner, common wash and utility tucked at NW. Living wraps the N edge.",
    "Modern compromise: Master Bedroom NW (large), Bedroom 2 in NE behind pooja, "
    "Kitchen E-SE band, Dining sandwiched between kitchen and living. Wider corridor.",
    "Open-plan emphasis: Dining merges visually with Living (shared edge, no wall break), "
    "Kitchen S-east, Master south-west tucked, Pooja N-centre. Minimal corridor (single short stub).",
    "Compact-corridor emphasis: Long N-S corridor splits private (W) and service (E) wings. "
    "Balcony pushed to E side, Kitchen NE, Master SW, Pooja N (small).",
]


def get_style_hint(index: int) -> str:
    """Return the style hint for a given plan index (0-based, wraps)."""
    if not STYLE_VARIANTS:
        return ""
    return STYLE_VARIANTS[index % len(STYLE_VARIANTS)]


def propose_layout(
    room_names: Iterable[str],
    plot_w: float,
    plot_h: float,
    road_side: str,
    setbacks: tuple[float, float, float, float],
    timeout: float = 20.0,
    style_hint: str | None = None,
    temperature: float = 0.55,
) -> list[dict] | None:
    """Ask GPT for a layout proposal. Returns list of boxes or None."""
    api_key = _load_api_key()
    if not api_key:
        return None

    try:
        from openai import OpenAI
    except Exception:
        return None

    room_names = list(dict.fromkeys(room_names))
    left, right, bottom, top = setbacks
    buildable = {
        "x": left,
        "y": bottom,
        "w": plot_w - left - right,
        "h": plot_h - bottom - top,
    }
    ranges = "\n".join(_room_range_text(r) for r in room_names)

    user_prompt = {
        "plot": {"w": plot_w, "h": plot_h, "road_side": road_side},
        "buildable_rectangle": buildable,
        "rooms": room_names,
        "room_size_guides": ranges,
        "important": [
            "Generate a practical 2D floor plan, not a pure treemap.",
            "Prefer a visible internal_corridor/lobby that ends with rooms, not empty boundary.",
            "Avoid placing bedroom between living and dining.",
            "Avoid kitchen at the front door.",
            "Balcony may absorb leftover frontage area.",
            "Pooja room stays small (width 3-5 ft) - do NOT inflate it.",
            "Pooja room must not share a wall with any washroom/bathroom or utility.",
            "Group balcony + external_staircase + foyer together near the front/road edge.",
            "Fill all space up to the setback lines - leave no empty gaps.",
        ],
    }
    if style_hint:
        user_prompt["style_directive"] = style_hint

    try:
        client = OpenAI(api_key=api_key, timeout=timeout)
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", MODEL_NAME),
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
        )
        content = response.choices[0].message.content or "{}"
        data = json.loads(content)
        boxes = data.get("boxes")
        if not isinstance(boxes, list):
            return None
        clean = []
        allowed = set(room_names) | {"internal_corridor"}
        for item in boxes:
            if not isinstance(item, dict) or item.get("name") not in allowed:
                continue
            clean.append(
                {
                    "name": item["name"],
                    "x": float(item["x"]),
                    "y": float(item["y"]),
                    "w": float(item["w"]),
                    "h": float(item["h"]),
                }
            )
        return clean or None
    except Exception:
        return None
