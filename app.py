import os
import sys
import time

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.constants import (COMMON_ROOMS, OPTIONAL_ROOMS, VASTU_RULES,
                            BHK1_OPTIONAL_PRIORITY)
from core.generator import (generate_population, rank_plans, _score_one,
                            _make_peak_optimised)
from core.bhk1 import generate_bhk1_population, optimise_bhk1
from core.visualizer import draw_comparison, draw_floorplan, fig_to_bytes


st.set_page_config(
    page_title="AI Floorplan Generator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
<style>
    :root { --bg: #0D1117; --card: #161B22; --accent: #1F4E79; --text: #C9D1D9; }
    .stApp { background-color: var(--bg); color: var(--text); }
    .stSidebar { background-color: #0D1117 !important; }
    .main-header {
        background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 55%, #1B5E20 100%);
        padding: 1.6rem 2rem 1.2rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(31,78,121,0.35);
    }
    .main-header h1 { color: white; font-size: 2rem; margin:0; letter-spacing:0; }
    .main-header p  { color: #D7E5EF; font-size: 0.95rem; margin:0.35rem 0 0 0; }
    .section-header {
        border-left: 4px solid #1F4E79;
        padding-left: 0.75rem;
        margin: 1.2rem 0 0.6rem 0;
        font-size: 1.1rem; font-weight: bold; color: #4FC3F7;
    }
    .metric-card {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    .room-list {
        background: #111820;
        border: 1px solid #273447;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        font-size: 0.82rem;
        line-height: 1.45;
    }
    .stButton>button {
        background: linear-gradient(135deg, #1F4E79, #2E75B6);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: bold; font-size: 1rem;
        width: 100%; transition: all 0.2s;
    }
    .stButton>button:hover { background: linear-gradient(135deg, #2E75B6, #1F4E79); transform: translateY(-1px); }
</style>
""",
    unsafe_allow_html=True,
)


def pretty_room(name: str) -> str:
    return (
        name.replace("_", " ")
        .replace("01", "1")
        .replace("02", "2")
        .replace("03", "3")
        .title()
    )


def metric_row(raw_fp, opt_fp):
    raw = raw_fp.scores
    opt = opt_fp.scores
    gain = opt["Fitness"] - raw["Fitness"]
    cols = st.columns(6)
    metrics = [
        ("AI Generated Fitness", f"{raw['Fitness']:.3f}", ""),
        ("Optimised Fitness", f"{opt['Fitness']:.3f}", f"{gain:+.3f}"),
        ("Vastu", f"{opt['VS'] * 100:.0f}%", f"{(opt['VS'] - raw['VS']) * 100:+.0f}%"),
        ("Adjacency", f"{opt['AQ'] * 100:.0f}%", f"{(opt['AQ'] - raw['AQ']) * 100:+.0f}%"),
        ("Cost", f"{opt['CS'] * 100:.0f}%", f"{(opt['CS'] - raw['CS']) * 100:+.0f}%"),
        ("Space Usage", f"{opt['SU'] * 100:.0f}%", f"{(opt['SU'] - raw['SU']) * 100:+.0f}%"),
    ]
    for col, (label, value, delta) in zip(cols, metrics):
        col.metric(label, value, delta)


def score_table(fp):
    score = fp.scores
    return pd.DataFrame(
        {
            "Metric": ["Fitness", "Vastu", "Adjacency", "Cost",
                       "Space Usage", "Area Deviation", "Layout Compactness"],
            "Score": [
                f"{score['Fitness']:.3f}",
                f"{score['VS'] * 100:.0f}%",
                f"{score['AQ'] * 100:.0f}%",
                f"{score['CS'] * 100:.0f}%",
                f"{score['SU'] * 100:.0f}%",
                f"{score['AC'] * 100:.0f}%",
                f"{score['LC'] * 100:.0f}%",
            ],
        }
    )


st.markdown(
    """
<div class="main-header">
    <h1>AI Floorplan Generator</h1>
    <p>Graph VAE + Geometry Predictor + Vastu/Space-Usage Optimisation</p>
    <p style="font-size:0.78rem; opacity:0.78;">Generated plans vs optimised plans with fitness-score comparison</p>
</div>
""",
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown("## Configuration")
    st.markdown("---")

    st.markdown("### Home Type")
    bhk_type = st.selectbox(
        "BHK configuration",
        options=["1BHK", "2BHK", "3BHK", "4BHK"],
        index=0,
        help="1BHK uses the dedicated rule-based generator (Code 1) and "
             "produces 10 plans with a full objective breakdown.",
    )
    is_bhk1 = bhk_type == "1BHK"

    st.markdown("### Plot Dimensions")
    c1, c2 = st.columns(2)
    with c1:
        plot_w = st.number_input("Width (ft)", min_value=20, max_value=100, value=40, step=5)
    with c2:
        plot_h = st.number_input("Depth (ft)", min_value=20, max_value=100, value=60, step=5)
    st.caption(f"Plot area: {plot_w * plot_h} sq ft")

    st.markdown("### Floors")
    n_floors = st.number_input("Number of floors", min_value=1, max_value=4,
                               value=1, step=1,
                               help="Used only for cost / floor-stack context")

    st.markdown("### Road Side")
    road_side = st.selectbox(
        "Road-facing side",
        options=["S", "N", "E", "W"],
        index=0,
        format_func={"S": "South", "N": "North", "E": "East", "W": "West"}.get,
    )
    st.caption("Setbacks: 2 m (6'-7\") on road side, 1.2 m (3'-11\") on sides, "
               "1 m (3'-3\") on the rear.")

    required_rooms = []
    optional_rooms = []
    bhk1_selected_optional = []

    if is_bhk1:
        st.markdown("### Core Rooms (fixed)")
        st.caption("Living, Kitchen, Bedroom, Common Washroom, Balcony plus the "
                   "mandatory Staircase and Foyer are always included.")
        st.markdown("### Optional Rooms")
        st.caption("Select by priority. Higher-priority rooms are placed first; "
                   "unselected rooms may still be added if space remains.")
        for room in BHK1_OPTIONAL_PRIORITY:
            if st.checkbox(f"{pretty_room(room)}  (P{BHK1_OPTIONAL_PRIORITY[room]})",
                           value=False, key=f"bhk1_opt_{room}"):
                bhk1_selected_optional.append(room)
    else:
        st.markdown("### Core Rooms")
        st.caption("Default rooms. Uncheck any room to remove it from generation.")
        core_required = {
            "external_staircase": True,
            "foyer": True,
            "living_room": True,
            "kitchen": True,
            "dining_room": True,
            "utility_area": True,
            "common_bathroom": True,
            "master_bedroom": True,
            "attached_bathroom": True,
        }
        for room in COMMON_ROOMS:
            if st.checkbox(pretty_room(room), value=core_required.get(room, True),
                           key=f"core_{room}"):
                required_rooms.append(room)

        # Minimal architectural sanity: every generated home needs an entry and
        # at least one living/public room. If the user accidentally unchecks them,
        # keep the app from producing nonsense.
        if "foyer" not in required_rooms:
            st.warning("Foyer is required for a valid entrance; adding it back.")
            required_rooms.append("foyer")
        if "living_room" not in required_rooms:
            st.warning("Living Room is required as the first room after foyer; adding it back.")
            required_rooms.append("living_room")

        st.markdown("### Optional Rooms")
        defaults = {
            "bedroom_01": True,
            "bedroom_02": True,
            "bedroom_03": False,
            "balcony": True,
            "study": False,
            "pooja_room": True,
            "lift": False,
        }
        for room in OPTIONAL_ROOMS:
            if st.checkbox(pretty_room(room), value=defaults.get(room, False)):
                optional_rooms.append(room)

    room_names = required_rooms + optional_rooms

    st.markdown("### Vastu Rules")
    all_vastu_names = [rule[0] for rule in VASTU_RULES]
    selected_vastu = st.multiselect(
        "Active Vastu Rules",
        options=all_vastu_names,
        default=all_vastu_names,
        label_visibility="collapsed",
    )

    st.markdown("### Objective Weights")
    with st.expander("Customise weights"):
        w_vs = st.slider("Vastu Score",        0.0, 1.0, 0.30, 0.05)
        w_aq = st.slider("Adjacency Quality",  0.0, 1.0, 0.25, 0.05)
        w_cs = st.slider("Cost",               0.0, 1.0, 0.15, 0.05)
        w_su = st.slider("Space Usage",        0.0, 1.0, 0.15, 0.05)
        w_ac = st.slider("Area Compliance",    0.0, 1.0, 0.10, 0.05)
        w_lc = st.slider("Layout Compactness", 0.0, 1.0, 0.05, 0.05)
        total_w = w_aq + w_vs + w_su + w_ac + w_cs + w_lc
        if abs(total_w - 1.0) > 0.01:
            st.warning(f"Weights sum to {total_w:.2f}; ideally 1.00")

    st.markdown("---")
    generate_btn = st.button("Generate Floor Plans", use_container_width=True)


if generate_btn and is_bhk1:
    progress_bar = st.progress(0, text="Generating 1BHK plans (Code 1)...")
    status = st.empty()

    with st.spinner(""):
        status.markdown("**Step 1/3** - Generating 10 distinct 1BHK layouts")
        progress_bar.progress(35, text="Code 1: rule-based 1BHK generation...")
        weights = (w_aq, w_vs, w_su, w_ac, w_cs, w_lc)
        bhk1_plans = generate_bhk1_population(
            plot_w=plot_w,
            plot_h=plot_h,
            selected_optional=bhk1_selected_optional,
            road_side=road_side,
            n=10,
        )
        time.sleep(0.2)

        status.markdown("**Step 2/3** - Scoring each plan on the 5 objectives")
        progress_bar.progress(60, text="Scoring: Vastu, Adjacency, Space, Area, Cost...")
        for fp in bhk1_plans:
            _score_one(fp, selected_vastu, weights)
        bhk1_plans.sort(key=lambda fp: fp.scores["Fitness"], reverse=True)
        time.sleep(0.2)

        status.markdown("**Step 3/3** - Optimisation model (rule-by-rule + GPT)")
        progress_bar.progress(85, text="Optimiser: enforcing Rules N.xlsx, filling gaps...")
        bhk1_opt = []
        for idx, fp in enumerate(bhk1_plans):
            # Build the cleaned, rule-compliant layout from the raw plan, then
            # let the peak optimiser search for an even better variant.
            cleaned = optimise_bhk1(fp)
            _score_one(cleaned, selected_vastu, weights)
            opt = _make_peak_optimised(
                cleaned, selected_vastu, weights, road_side=road_side, plan_index=idx)
            _score_one(opt, selected_vastu, weights)
            bhk1_opt.append(opt)
        time.sleep(0.2)

        progress_bar.progress(100, text="Complete")
        st.session_state["bhk1_plans"] = bhk1_plans
        st.session_state["bhk1_opt"] = bhk1_opt
        st.session_state["last_top_plans"] = None
        st.session_state["last_road_side"] = road_side
        st.session_state["last_mode"] = "1BHK"
        time.sleep(0.2)

    progress_bar.empty()
    status.empty()
    top_plans = None

elif generate_btn:
    progress_bar = st.progress(0, text="Initialising generation pipeline...")
    status = st.empty()

    with st.spinner(""):
        status.markdown("**Step 1/4** - Graph VAE generates candidate room graphs")
        progress_bar.progress(20, text="Graph VAE: generating candidate topologies...")
        time.sleep(0.2)

        status.markdown("**Step 2/4** - Geometry predictor places rooms")
        progress_bar.progress(45, text="Geometry Predictor: producing raw plans...")
        plan_count = int(os.getenv("PLAN_COUNT", "10"))
        plan_pairs = generate_population(
            room_names=room_names,
            plot_w=plot_w,
            plot_h=plot_h,
            n=plan_count,
            required_rooms=required_rooms,
            optional_rooms=optional_rooms,
            road_side=road_side,
        )
        time.sleep(0.2)

        status.markdown("**Step 3/4** - Optimisation removes wasted space")
        progress_bar.progress(75, text="Optimiser: applying Vastu + space-usage objective...")
        ranked = rank_plans(
            plan_pairs,
            selected_vastu,
            w_vs=w_vs,
            w_aq=w_aq,
            w_cs=w_cs,
            w_su=w_su,
            w_ac=w_ac,
            w_lc=w_lc,
            road_side=road_side,
        )
        top_plans = ranked[:plan_count]
        st.session_state["last_top_plans"] = top_plans
        st.session_state["bhk1_plans"] = None
        st.session_state["last_road_side"] = road_side
        st.session_state["last_mode"] = "multi"

        status.markdown("**Step 4/4** - Scoring raw vs optimised plans")
        progress_bar.progress(100, text="Complete")
        time.sleep(0.2)

    progress_bar.empty()
    status.empty()

else:
    top_plans = st.session_state.get("last_top_plans")
    road_side = st.session_state.get("last_road_side", road_side)


bhk1_plans = st.session_state.get("bhk1_plans")
bhk1_opt = st.session_state.get("bhk1_opt")
if not generate_btn and st.session_state.get("last_mode") != "1BHK":
    bhk1_plans = None
    bhk1_opt = None


def bhk1_objective_table(fp):
    """5-objective + fitness breakdown for a single 1BHK plan."""
    s = fp.scores
    return pd.DataFrame(
        {
            "Objective": ["Fitness", "Vastu (VS)", "Adjacency (AQ)",
                          "Space Usage (SU)", "Area Compliance (AC)", "Cost (CS)"],
            "Score": [
                f"{s['Fitness']:.3f}",
                f"{s['VS'] * 100:.0f}%",
                f"{s['AQ'] * 100:.0f}%",
                f"{s['SU'] * 100:.0f}%",
                f"{s['AC'] * 100:.0f}%",
                f"{s['CS'] * 100:.0f}%",
            ],
        }
    )


if bhk1_plans:
    best = bhk1_plans[0]
    st.success(f"Generated {len(bhk1_plans)} 1BHK floor plans (Code 1), ranked by fitness.")

    st.markdown('<div class="section-header">Best Plan — Objective Breakdown</div>',
                unsafe_allow_html=True)
    s = best.scores
    cols = st.columns(6)
    metrics = [
        ("Fitness", f"{s['Fitness']:.3f}"),
        ("Vastu", f"{s['VS'] * 100:.0f}%"),
        ("Adjacency", f"{s['AQ'] * 100:.0f}%"),
        ("Space Usage", f"{s['SU'] * 100:.0f}%"),
        ("Area Compliance", f"{s['AC'] * 100:.0f}%"),
        ("Cost", f"{s['CS'] * 100:.0f}%"),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    st.markdown('<div class="section-header">10 Generated 1BHK Plans — AI Generated vs Optimised</div>',
                unsafe_allow_html=True)
    tabs = st.tabs([f"Plan {idx + 1}" for idx in range(len(bhk1_plans))])
    for idx, (tab, fp) in enumerate(zip(tabs, bhk1_plans)):
        with tab:
            opt = bhk1_opt[idx] if bhk1_opt and idx < len(bhk1_opt) else None

            # Headline: fitness gain from the optimisation model.
            if opt is not None:
                gain = opt.scores["Fitness"] - fp.scores["Fitness"]
                gcols = st.columns(3)
                gcols[0].metric("AI Generated Fitness", f"{fp.scores['Fitness']:.3f}")
                gcols[1].metric("Optimised Fitness", f"{opt.scores['Fitness']:.3f}",
                                f"{gain:+.3f}")
                hard_failed = opt.scores.get("hard_failed", 0)
                gcols[2].metric("Hard rules failed (opt)", f"{hard_failed}")

            left, right = st.columns(2)
            with left:
                st.markdown("**AI Generated (Code 1 — rule-based)**")
                fig = draw_floorplan(fp, rank=idx + 1, road_side=road_side,
                                     title_prefix="AI Generated")
                st.image(fig_to_bytes(fig), width="stretch")
                st.dataframe(bhk1_objective_table(fp), hide_index=True, width="stretch")
            with right:
                st.markdown("**Optimised (optimisation model — Rules N.xlsx)**")
                if opt is not None:
                    fig_o = draw_floorplan(opt, rank=idx + 1, road_side=road_side,
                                           title_prefix="Optimised")
                    st.image(fig_to_bytes(fig_o), width="stretch")
                    st.dataframe(bhk1_objective_table(opt), hide_index=True,
                                 width="stretch")
                else:
                    st.info("Optimised plan unavailable for this layout.")

    st.markdown('<div class="section-header">Ranked Comparison (all 10 plans)</div>',
                unsafe_allow_html=True)
    rows = []
    for idx, fp in enumerate(bhk1_plans):
        s = fp.scores
        rows.append({
            "Plan": f"Plan {idx + 1}",
            "Fitness": f"{s['Fitness']:.3f}",
            "Vastu": f"{s['VS'] * 100:.0f}%",
            "Adjacency": f"{s['AQ'] * 100:.0f}%",
            "Space Usage": f"{s['SU'] * 100:.0f}%",
            "Area Compliance": f"{s['AC'] * 100:.0f}%",
            "Cost": f"{s['CS'] * 100:.0f}%",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

elif top_plans:

    best_raw = top_plans[0]["optimised"]
    best_opt = top_plans[0].get("peak", top_plans[0]["optimised"])
    st.success(f"Generated {len(top_plans)} AI plans and {len(top_plans)} optimised plans for score comparison.")

    st.markdown('<div class="section-header">Best Plan Score Improvement</div>', unsafe_allow_html=True)
    metric_row(best_raw, best_opt)

    st.markdown('<div class="section-header">Generated Plans vs Optimised Plans</div>', unsafe_allow_html=True)
    tabs = st.tabs([f"Plan {idx + 1}" for idx in range(len(top_plans))])
    for idx, (tab, pair) in enumerate(zip(tabs, top_plans)):
        with tab:
            raw_fp = pair["optimised"]
            opt_fp = pair.get("peak", pair["optimised"])
            metric_row(raw_fp, opt_fp)
            comparison_fig = draw_comparison(
                raw_fp, opt_fp,
                rank=idx + 1,
                road_side=road_side,
                left_title="AI Generated",
                right_title="Optimised",
                left_subtitle="Generation + Base Constraint Model",
                right_subtitle="Best-of-N Optimisation Model",
            )
            st.image(fig_to_bytes(comparison_fig), width="stretch")

            left, right = st.columns(2)
            with left:
                st.markdown("**AI generated plan objective scores**")
                st.dataframe(score_table(raw_fp), hide_index=True, width="stretch")
            with right:
                st.markdown("**Optimised plan objective scores**")
                st.dataframe(score_table(opt_fp), hide_index=True, width="stretch")

    st.markdown('<div class="section-header">Ranked Comparison</div>', unsafe_allow_html=True)
    rows = []
    for idx, pair in enumerate(top_plans):
        raw = pair["optimised"].scores
        peak = pair.get("peak", pair["optimised"]).scores
        rows.append(
            {
                "Plan": f"Plan {idx + 1}",
            "AI Generated Fitness": f"{raw['Fitness']:.3f}",
            "Optimised Fitness": f"{peak['Fitness']:.3f}",
                "Gain": f"{(peak['Fitness'] - raw['Fitness']):+.3f}",
                "Vastu": f"{peak['VS'] * 100:.0f}%",
                "Adjacency": f"{peak['AQ'] * 100:.0f}%",
                "Space Usage": f"{peak['SU'] * 100:.0f}%",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

else:
    st.markdown(
        """
        <div style="text-align:center; padding: 3rem 2rem; color: #8B949E;">
            <h3 style="color: #4FC3F7;">Configure the plot and optional rooms in the sidebar</h3>
            <p>The demo will generate 3 raw plans, optimise them, and compare fitness scores.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-header">Model Flow</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "1. Plot + Setbacks", "Green plot rectangle, red setback line: 2 m road side and 1 m on the other sides."),
        (c2, "2. Required Rooms", "External staircase, foyer, living, kitchen+dining+utility, bathrooms, master bedroom."),
        (c3, "3. AI Generation", "Graph VAE + Geometry Predictor produce raw room placements."),
        (c4, "4. Optimisation", "Fitness improves using Vastu, adjacency, area compliance, and space-usage scores."),
    ]
    for col, title, desc in cards:
        col.markdown(
            f"""
            <div class="metric-card" style="text-align:left; min-height:145px;">
                <div style="font-size:1rem; margin-bottom:0.4rem;"><b style="color:#4FC3F7;">{title}</b></div>
                <div style="font-size:0.82rem; color:#8B949E; line-height:1.4;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
