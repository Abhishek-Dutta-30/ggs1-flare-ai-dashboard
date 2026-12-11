import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------
# PAGE CONFIG & HIGH-CONTRAST LIGHT STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="GGS-1 Geleky | AI Flare Gas Optimization",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Crisp metric cards on light slate canvas */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #0F4C81;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: #334155;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #0F172A;
        font-weight: 700;
    }

    /* High-contrast primary & download buttons */
    .stButton > button, .stDownloadButton > button {
        background-color: #0F4C81 !important;
        color: #FFFFFF !important;
        border: 1px solid #0A355C !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.1rem !important;
        box-shadow: 0 2px 4px rgba(15, 76, 129, 0.2);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #0A355C !important;
        border-color: #072540 !important;
        color: #FFFFFF !important;
    }

    /* Contrasting (i) info popover buttons */
    [data-testid="stPopoverButton"] {
        background-color: #FFFFFF !important;
        color: #0F4C81 !important;
        border: 1.5px solid #0F4C81 !important;
        border-radius: 20px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        padding: 0.25rem 0.75rem !important;
    }
    [data-testid="stPopoverButton"]:hover {
        background-color: #0F4C81 !important;
        color: #FFFFFF !important;
    }

    /* Cleaner tab bar with strong active contrast */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #CBD5E1;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #E2E8F0;
        color: #1E293B;
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F4C81 !important;
        color: #FFFFFF !important;
    }

    /* Sidebar visual separator */
    [data-testid="stSidebar"] {
        border-right: 1px solid #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 1. PHYSICS ENGINE & FUTURE ML FORECASTER HOOK
# ---------------------------------------------------------
def generate_slug_profile(n_steps: int, base_offgas: float, slug_intensity: float, seed: int = 42) -> np.ndarray:
    """Generate synthetic Heater Treater off-gas inflow (SCMD) with multiphase slugs."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    drift = 0.08 * base_offgas * np.sin(2 * np.pi * t / 60.0)
    noise = rng.normal(0, 0.03 * base_offgas, size=n_steps)
    inflow = base_offgas + drift + noise

    # Three multiphase slug events across the operating window
    slug_centers = [int(n_steps * 0.22), int(n_steps * 0.55), int(n_steps * 0.80)]
    for c in slug_centers:
        width = max(3.0, n_steps * 0.045)
        inflow += (base_offgas * slug_intensity) * np.exp(-0.5 * ((t - c) / width) ** 2)

    return np.clip(inflow, base_offgas * 0.4, None)


def forecast_offgas_surge(inflow_series: np.ndarray, step_idx: int, horizon: int = 4) -> np.ndarray:
    """
    FUTURE ML MODEL PLUG-IN HOOK (Semester 4).
    Currently returns a look-ahead surrogate forecast.
    Replace this function with your trained LSTM / XGBoost model inference later.
    """
    end_idx = min(len(inflow_series), step_idx + horizon)
    return inflow_series[step_idx:end_idx]


def souders_brown_velocity(p_kod_barg: float, t_kod_c: float, k_sb: float = 0.085) -> tuple[float, float]:
    """Return gas density (kg/m3) and Souders-Brown maximum allowable gas velocity (m/s)."""
    p_abs_bar = p_kod_barg + 1.01325
    t_k = t_kod_c + 273.15
    mw_gas = 20.5   # kg/kmol (rich Heater Treater associated off-gas)
    z_factor = 0.96
    r_const = 0.08314
    rho_g = (p_abs_bar * mw_gas) / (z_factor * r_const * t_k)
    rho_l = 820.0   # kg/m3 liquid condensate/water phase
    v_sb = k_sb * np.sqrt(max(rho_l - rho_g, 1.0) / max(rho_g, 0.1))
    return rho_g, v_sb


def valve_flow_scmd(cv_gain: float, opening: float, p_up: float, p_down: float) -> float:
    """Simplified compressible gas flow rate through a Pressure Control Valve (SCMD)."""
    if p_up <= p_down or opening <= 0.0:
        return 0.0
    dp = max(p_up - p_down, 0.0)
    return cv_gain * opening * np.sqrt((p_up + 1.01325) * dp)


@st.cache_data(show_spinner=False)
def simulate_ggs1(
    mode: str,
    inflow_tuple: tuple,
    burner_demand_scmd: float,
    d_kod: float,
    p_ht_max: float,
    t_kod_c: float = 55.0,
) -> pd.DataFrame:
    """Simulate HT-1/HT-2 -> KOD -> Split-Range PCV (Burner / Flare / S-10 Makeup)."""
    inflow_scmd = np.array(inflow_tuple, dtype=float)
    n_steps = len(inflow_scmd)
    dt = 10.0  # seconds per step

    # KOD cross-section & total vapor holdup (KOD + HT-1/HT-2 vapor domes + overhead header)
    a_kod = np.pi * (d_kod / 2.0) ** 2
    v_kod = a_kod * 3.5
    v_holdup = v_kod + 10.0

    # Initial states & boundary headers
    p_kod = 1.40
    p_burner_hdr = 0.85
    p_flare_hdr = 0.15
    cv_burner = 22000.0
    cv_flare = 30000.0

    pid_err_int = 0.0
    prev_pset1 = 1.30
    prev_pset2 = min(1.80, p_ht_max - 0.10)

    records = []

    for k in range(n_steps):
        q_in = inflow_scmd[k]

        if mode == "Baseline (Direct Flare)":
            p_set1, p_set2 = 0.0, 0.50
            u_burner, u_flare = 0.0, 1.0
            q_rec = 0.0
            q_flare = q_in
            q_s10 = burner_demand_scmd
            p_kod = 0.45 + 0.000015 * q_in
        else:
            if mode == "Fixed PID Control":
                p_set1 = 1.35
                p_set2 = min(1.80, p_ht_max - 0.15)
                err1 = p_kod - p_set1
                pid_err_int = float(np.clip(pid_err_int + err1 * 0.08, -0.5, 0.5))
                u_burner = float(np.clip(0.55 + 0.65 * err1 + pid_err_int, 0.0, 1.0))

                err2 = p_kod - p_set2
                u_flare = float(np.clip(1.6 * err2, 0.0, 1.0)) if err2 > 0 else 0.0

            else:  # AI-MPC Optimizer
                q_pred = forecast_offgas_surge(inflow_scmd, k, horizon=4)
                p_set2_upper = max(1.65, p_ht_max - 0.05)

                def cost_fn(vars_opt):
                    ps1, ps2 = vars_opt
                    p_sim = p_kod
                    j_total = 0.0
                    for q_hat in q_pred:
                        ub = np.clip(0.65 + 0.85 * (p_sim - ps1), 0.0, 1.0)
                        uf = np.clip(1.4 * (p_sim - ps2), 0.0, 1.0) if p_sim > ps2 else 0.0

                        qr = min(valve_flow_scmd(cv_burner, ub, p_sim, p_burner_hdr), burner_demand_scmd * 1.05)
                        qf = valve_flow_scmd(cv_flare, uf, p_sim, p_flare_hdr)
                        qs10 = max(burner_demand_scmd - qr, 0.0)

                        net_scmd = q_hat - qr - qf
                        dp_step = (net_scmd / 86400.0) * (dt / v_holdup) * 1.15
                        p_sim = max(0.35, p_sim + dp_step)

                        _, vsb_sim = souders_brown_velocity(p_sim, t_kod_c)
                        q_act_m3s = ((qr + qf) / 86400.0) * (1.01325 / (p_sim + 1.01325)) * ((t_kod_c + 273.15) / 288.15)
                        vg_sim = q_act_m3s / max(a_kod, 0.02)

                        over_p = max(0.0, p_sim - (p_ht_max - 0.04))
                        over_v = max(0.0, vg_sim - 0.88 * vsb_sim)
                        j_total += (
                            3.5 * (qf / 10000.0) ** 2
                            + 1.8 * (qs10 / 10000.0) ** 2
                            + 85.0 * (over_p ** 2)
                            + 50.0 * (over_v ** 2)
                        )
                    j_total += 0.4 * ((ps1 - prev_pset1) ** 2 + (ps2 - prev_pset2) ** 2)
                    return j_total

                res = minimize(
                    cost_fn,
                    x0=[np.clip(prev_pset1, 1.05, 1.55), np.clip(prev_pset2, 1.55, p_set2_upper)],
                    bounds=[(1.05, 1.55), (1.55, p_set2_upper)],
                    method="SLSQP",
                    options={"maxiter": 15, "ftol": 1e-3},
                )
                p_set1, p_set2 = float(res.x[0]), float(res.x[1])
                u_burner = float(np.clip(0.65 + 0.85 * (p_kod - p_set1), 0.0, 1.0))
                u_flare = float(np.clip(1.4 * (p_kod - p_set2), 0.0, 1.0)) if p_kod > p_set2 else 0.0

            q_rec = min(valve_flow_scmd(cv_burner, u_burner, p_kod, p_burner_hdr), burner_demand_scmd * 1.05)
            q_flare = valve_flow_scmd(cv_flare, u_flare, p_kod, p_flare_hdr)
            q_s10 = max(burner_demand_scmd - q_rec, 0.0)

            net_scmd = q_in - q_rec - q_flare
            dp = (net_scmd / 86400.0) * (dt / v_holdup) * 1.15
            p_kod = float(np.clip(p_kod + dp, 0.35, p_ht_max + 0.65))

        _, v_sb = souders_brown_velocity(p_kod, t_kod_c)
        q_total_out = q_rec + q_flare
        q_act_m3s = (q_total_out / 86400.0) * (1.01325 / (p_kod + 1.01325)) * ((t_kod_c + 273.15) / 288.15)
        v_g = q_act_m3s / max(a_kod, 0.02)

        chatter = abs(p_set1 - prev_pset1) + abs(p_set2 - prev_pset2)
        prev_pset1, prev_pset2 = p_set1, p_set2

        records.append(
            {
                "Step": k + 1,
                "Time_min": round((k * dt) / 60.0, 2),
                "Inflow_SCMD": q_in,
                "Recovered_SCMD": q_rec,
                "Flared_SCMD": q_flare,
                "S10_Makeup_SCMD": q_s10,
                "P_KOD_barg": p_kod,
                "P_set1_barg": p_set1,
                "P_set2_barg": p_set2,
                "PCV1_Burner_pct": u_burner * 100.0,
                "PCV2_Flare_pct": u_flare * 100.0,
                "Vg_ms": v_g,
                "Vsb_ms": v_sb,
                "Carryover_Ratio": v_g / max(v_sb, 0.01),
                "Overpressure": int(p_kod > p_ht_max),
                "Setpoint_Move": chatter,
            }
        )

    return pd.DataFrame(records)


def compute_kpis(df: pd.DataFrame, baseline_flare_avg: float) -> dict:
    avg_flare = df["Flared_SCMD"].mean()
    avg_rec = df["Recovered_SCMD"].mean()
    avg_s10 = df["S10_Makeup_SCMD"].mean()
    flare_red_pct = (1.0 - avg_flare / max(baseline_flare_avg, 1.0)) * 100.0
    co2e_avoided_tpy = ((baseline_flare_avg - avg_flare) * 365.0 * 2.1) / 1000.0
    inr_lakhs_yr = ((avg_rec * 365.0) * 24.0) / 1e5
    return {
        "Avg Flare (SCMD)": round(avg_flare, 1),
        "Flare Reduction (%)": round(max(flare_red_pct, 0.0), 1),
        "Recovered Gas (SCMD)": round(avg_rec, 1),
        "S-10 Makeup (SCMD)": round(avg_s10, 1),
        "Peak P_KOD (kg/cm²g)": round(df["P_KOD_barg"].max(), 2),
        "Overpressure Events": int(df["Overpressure"].sum()),
        "Max Vg/Vsb Ratio": round(df["Carryover_Ratio"].max(), 2),
        "CO₂e Avoided (t/yr)": round(max(co2e_avoided_tpy, 0.0), 1),
        "Gas Saved (₹ Lakhs/yr)": round(max(inr_lakhs_yr, 0.0), 2),
    }


def render_light_pid_svg(row: pd.Series, p_ht_max: float) -> str:
    """Render a crisp, light-theme Figure 2B P&ID schematic reflecting the selected timestamp."""
    flare_ratio = min(row["Flared_SCMD"] / 25000.0, 1.2)
    flame_scale = 0.25 + 0.85 * flare_ratio
    p_color = "#DC2626" if row["P_KOD_barg"] > p_ht_max else "#0F4C81"
    co_color = "#DC2626" if row["Carryover_Ratio"] >= 1.0 else "#059669"

    return f"""
    <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:12px; padding:12px; font-family: sans-serif;">
      <svg viewBox="0 0 920 310" width="100%" height="295" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="arrowNavy" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
            <path d="M0,0 L0,6 L7,3 z" fill="#0F4C81" />
          </marker>
          <marker id="arrowGreen" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
            <path d="M0,0 L0,6 L7,3 z" fill="#059669" />
          </marker>
          <marker id="arrowRed" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
            <path d="M0,0 L0,6 L7,3 z" fill="#DC2626" />
          </marker>
          <marker id="arrowAmber" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
            <path d="M0,0 L0,6 L7,3 z" fill="#D97706" />
          </marker>
        </defs>

        <!-- Background grid subtlety -->
        <rect x="0" y="0" width="920" height="310" fill="#F8FAFC" rx="8" />

        <!-- Heater Treaters HT-1 & HT-2 -->
        <rect x="28" y="88" width="140" height="105" rx="10" fill="#EFF6FF" stroke="#0F4C81" stroke-width="2.5" />
        <text x="98" y="122" text-anchor="middle" font-size="14" font-weight="700" fill="#0F172A">HT-1 &amp; HT-2</text>
        <text x="98" y="142" text-anchor="middle" font-size="11" fill="#475569">Heater Treaters</text>
        <text x="98" y="168" text-anchor="middle" font-size="12" font-weight="700" fill="#0F4C81">Off-Gas: {row['Inflow_SCMD']:,.0f} SCMD</text>

        <!-- Pipe: HT -> KOD -->
        <line x1="168" y1="140" x2="275" y2="140" stroke="#0F4C81" stroke-width="3.5" marker-end="url(#arrowNavy)" />
        <text x="222" y="128" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Wet Off-Gas</text>

        <!-- Knockout Drum (KOD) -->
        <rect x="282" y="65" width="125" height="155" rx="35" fill="#FFFFFF" stroke="{p_color}" stroke-width="3" />
        <line x1="285" y1="185" x2="404" y2="185" stroke="#0284C7" stroke-width="2" stroke-dasharray="4 3" />
        <text x="344" y="102" text-anchor="middle" font-size="14" font-weight="700" fill="#0F172A">KOD Vessel</text>
        <text x="344" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="{p_color}">P: {row['P_KOD_barg']:.2f} kg/cm²g</text>
        <text x="344" y="148" text-anchor="middle" font-size="11" font-weight="700" fill="{co_color}">Vg/Vsb: {row['Carryover_Ratio']:.2f}</text>
        <text x="344" y="170" text-anchor="middle" font-size="10" fill="#64748B">Mist Eliminator</text>
        <text x="344" y="203" text-anchor="middle" font-size="10" fill="#0284C7">Liquid Drain</text>

        <!-- Split Node -->
        <line x1="407" y1="140" x2="475" y2="140" stroke="#0F4C81" stroke-width="3.5" />
        <circle cx="475" cy="140" r="5" fill="#0F4C81" />

        <!-- Upper Branch: PCV-2 to Flare Stack -->
        <polyline points="475,140 475,68 555,68" fill="none" stroke="#DC2626" stroke-width="3" marker-end="url(#arrowRed)" />
        <rect x="562" y="42" width="135" height="52" rx="8" fill="#FEF2F2" stroke="#DC2626" stroke-width="2" />
        <text x="629" y="62" text-anchor="middle" font-size="12" font-weight="700" fill="#991B1B">PCV-2 (Flare)</text>
        <text x="629" y="80" text-anchor="middle" font-size="11" fill="#7F1D1D">Open: {row['PCV2_Flare_pct']:.0f}% | SP: {row['P_set2_barg']:.2f}</text>

        <line x1="697" y1="68" x2="790" y2="68" stroke="#DC2626" stroke-width="3" marker-end="url(#arrowRed)" />
        <text x="745" y="56" text-anchor="middle" font-size="11" font-weight="700" fill="#DC2626">{row['Flared_SCMD']:,.0f} SCMD</text>

        <!-- Flare Stack & Dynamic Flame -->
        <rect x="815" y="62" width="22" height="108" fill="#475569" rx="3" />
        <g transform="translate(826, 60) scale({flame_scale:.2f})">
          <path d="M0,-42 C14,-22 18,-8 0,0 C-18,-8 -14,-22 0,-42 Z" fill="#F97316" />
          <path d="M0,-26 C8,-14 10,-5 0,0 C-10,-5 -8,-14 0,-26 Z" fill="#FACC15" />
        </g>
        <text x="826" y="188" text-anchor="middle" font-size="12" font-weight="700" fill="#1E293B">FLARE STACK</text>

        <!-- Lower Branch: PCV-1 to HT Burners -->
        <polyline points="475,140 475,215 555,215" fill="none" stroke="#059669" stroke-width="3" marker-end="url(#arrowGreen)" />
        <rect x="562" y="189" width="135" height="52" rx="8" fill="#ECFDF5" stroke="#059669" stroke-width="2" />
        <text x="629" y="209" text-anchor="middle" font-size="12" font-weight="700" fill="#065F46">PCV-1 (Burner)</text>
        <text x="629" y="227" text-anchor="middle" font-size="11" fill="#064E3B">Open: {row['PCV1_Burner_pct']:.0f}% | SP: {row['P_set1_barg']:.2f}</text>

        <line x1="697" y1="215" x2="770" y2="215" stroke="#059669" stroke-width="3" marker-end="url(#arrowGreen)" />
        <text x="733" y="203" text-anchor="middle" font-size="11" font-weight="700" fill="#059669">{row['Recovered_SCMD']:,.0f}</text>

        <!-- Burner Fuel Manifold -->
        <rect x="777" y="195" width="122" height="58" rx="8" fill="#F0FDF4" stroke="#059669" stroke-width="2.5" />
        <text x="838" y="219" text-anchor="middle" font-size="12" font-weight="700" fill="#0F172A">HT BURNERS</text>
        <text x="838" y="238" text-anchor="middle" font-size="11" fill="#065F46">Fuel Header</text>

        <!-- Scrubber S-10 Make-Up Line -->
        <rect x="562" y="258" width="135" height="38" rx="8" fill="#FFFBEB" stroke="#D97706" stroke-width="2" />
        <text x="629" y="281" text-anchor="middle" font-size="11" font-weight="700" fill="#92400E">S-10 Make-Up (PCV-3)</text>
        <polyline points="697,277 838,277 838,257" fill="none" stroke="#D97706" stroke-width="2.5" marker-end="url(#arrowAmber)" />
        <text x="768" y="271" text-anchor="middle" font-size="11" font-weight="700" fill="#B45309">{row['S10_Makeup_SCMD']:,.0f} SCMD</text>
      </svg>
    </div>
    """


# ---------------------------------------------------------
# 2. SIDEBAR CONTROLS WITH (i) EXPLANATIONS
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## GGS-1 Geleky Controls")

    with st.popover("ⓘ Parameter & Control Guide"):
        st.markdown(
            """
            **Control Strategies**
            - **AI-MPC Optimizer:** Predicts incoming gas surges over a 4-step horizon and solves a constrained multi-objective cost function (SLSQP) to dynamically update `PCV-1` and `PCV-2` setpoints.
            - **Fixed PID Control:** Standard reactive feedback controller with static setpoints (`1.35` & `1.80 kg/cm²g`).
            - **Baseline (Direct Flare):** Existing GGS-1 setup where all Heater Treater off-gas is flared and Scrubber S-10 supplies 100% of burner fuel.

            **Sliders**
            - Hover over any **`?`** icon beside a slider to view its exact physical role and units.
            """
        )

    control_mode = st.radio(
        "Active Control Strategy",
        ["AI-MPC Optimizer", "Fixed PID Control", "Baseline (Direct Flare)"],
        help="Switch between the existing GGS-1 flare operation, conventional fixed-setpoint PID, and predictive AI-MPC setpoint optimization.",
    )

    st.divider()

    base_offgas = st.slider(
        "Baseline HT Off-Gas (SCMD)",
        8000, 35000, 18000, step=1000,
        help="Average gas liberated inside Heater Treaters HT-1 and HT-2 under normal emulsion throughput (Standard Cubic Meters per Day).",
    )
    burner_demand = st.slider(
        "HT-1 & HT-2 Burner Demand (SCMD)",
        8000, 30000, 17500, step=500,
        help="Total fuel gas required by the Heater Treater fire-tubes. Any shortfall below recovered gas is supplemented by Scrubber S-10.",
    )
    slug_intensity = st.slider(
        "Multiphase Slug Severity (× Baseline)",
        0.10, 1.20, 0.65, step=0.05,
        help="Amplitude of transient gas surges entering the KOD from wellhead/manifold slugging.",
    )
    d_kod = st.slider(
        "KOD Vessel Diameter D_KOD (m)",
        0.25, 1.20, 0.55, step=0.05,
        help="Internal diameter of the Knockout Drum. Smaller diameters increase superficial gas velocity (Vg) and liquid carryover risk.",
    )
    p_ht_max = st.slider(
        "HT Max Safe Back-Pressure (kg/cm²g)",
        1.90, 2.80, 2.25, step=0.05,
        help="Upper pressure boundary to protect Heater Treater emulsion separation and avoid tripping Pressure Safety Valves (PSVs).",
    )
    sim_steps = st.slider(
        "Simulation Horizon (10s Steps)",
        60, 240, 120, step=20,
        help="Total simulation length where each discrete step equals 10 seconds of plant operation (120 steps = 20 minutes).",
    )
    seed_val = st.number_input(
        "Random Noise Seed",
        min_value=1, max_value=999, value=42,
        help="Fixes stochastic sensor noise so comparisons remain reproducible across runs.",
    )

    st.divider()
    st.info("**ML Model Slot (Sem 4):** Currently running Physics Surrogate look-ahead. Ready for trained LSTM / XGBoost weights.")


# ---------------------------------------------------------
# 3. RUN SIMULATION
# ---------------------------------------------------------
inflow_series = generate_slug_profile(sim_steps, base_offgas, slug_intensity, seed=int(seed_val))
inflow_tuple = tuple(inflow_series.tolist())

df_base = simulate_ggs1("Baseline (Direct Flare)", inflow_tuple, burner_demand, d_kod, p_ht_max)
df_active = (
    df_base
    if control_mode == "Baseline (Direct Flare)"
    else simulate_ggs1(control_mode, inflow_tuple, burner_demand, d_kod, p_ht_max)
)
kpis = compute_kpis(df_active, df_base["Flared_SCMD"].mean())


# ---------------------------------------------------------
# 4. HEADER & INFO POPOVER
# ---------------------------------------------------------
head_col, info_col = st.columns([6, 1.4], vertical_alignment="center")
with head_col:
    st.title("GGS-1 Geleky: AI Flare Gas Reduction & PCV Optimizer")
    st.caption(
        "M.Tech Dissertation Decision-Support Dashboard — Integration of AI in Optimizing Technical Flare Gas Reduction for Sustainable Hydrocarbon Production"
    )
with info_col:
    with st.popover("ⓘ About Project"):
        st.markdown(
            """
            **Purpose of This Dashboard**
            - Models the recovery of low-pressure Heater Treater (`HT-1`, `HT-2`) off-gas at **GGS-1, Geleky** through a **Knockout Drum (KOD)** and split-range **Pressure Control Valves (`PCV-1`, `PCV-2`)**.
            - Demonstrates how dynamic AI setpoint optimization minimizes routine flaring and **Scrubber S-10** make-up gas consumption while respecting vessel back-pressure and **Souders-Brown** liquid carryover limits.
            """
        )

tab1, tab2 = st.tabs(["Live Process Twin & SCADA Trends", "Head-to-Head Benchmark & CSV Export"])


# ---------------------------------------------------------
# TAB 1: LIVE PROCESS TWIN
# ---------------------------------------------------------
with tab1:
    kpi_head, kpi_info = st.columns([6, 1.4], vertical_alignment="center")
    with kpi_head:
        st.subheader(f"Operational Telemetry — {control_mode}")
    with kpi_info:
        with st.popover("ⓘ KPI Formulas"):
            st.markdown(
                """
                - **Flare Reduction (%):** Percentage reduction in flared SCMD compared against the unmodified direct-flare baseline.
                - **Carryover Ratio ($V_g / V_{SB}$):** Ratio of actual superficial gas velocity inside the KOD to the Souders-Brown droplet settling velocity. Values **< 1.00** prevent liquid carryover into burner nozzles.
                - **CO₂e Avoided:** Computed using an emission factor of **2.1 kg CO₂e per Sm³** of avoided flared gas.
                - **Annual Savings:** Valued at **₹24 per Sm³** of displaced S-10 industrial fuel gas.
                """
            )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Avg Flare Gas",
        f"{kpis['Avg Flare (SCMD)']:,.0f} SCMD",
        f"-{kpis['Flare Reduction (%)']}%",
        help="Mean volume of Heater Treater off-gas routed to the flare stack across the simulation.",
    )
    c2.metric(
        "Recovered to Burners",
        f"{kpis['Recovered Gas (SCMD)']:,.0f} SCMD",
        help="Mean recovered off-gas conditioned in the KOD and recycled back to HT-1 & HT-2 burners via PCV-1.",
    )
    c3.metric(
        "Peak KOD Pressure",
        f"{kpis['Peak P_KOD (kg/cm²g)']} kg/cm²g",
        f"Limit: {p_ht_max}",
        delta_color="off",
        help="Maximum pressure recorded inside the KOD during slugging surges.",
    )
    c4.metric(
        "Max Carryover (Vg/Vsb)",
        f"{kpis['Max Vg/Vsb Ratio']:.2f}",
        "Safe < 1.00",
        delta_color="normal" if kpis["Max Vg/Vsb Ratio"] < 1.0 else "inverse",
        help="Souders-Brown ratio. Exceeding 1.00 means droplets may be entrained toward the burners.",
    )
    c5.metric(
        "Annual Gas Savings",
        f"₹{kpis['Gas Saved (₹ Lakhs/yr)']} L/yr",
        f"{kpis['CO₂e Avoided (t/yr)']} t CO₂e",
        help="Estimated annual economic value of saved S-10 fuel gas and corresponding greenhouse gas abatement.",
    )

    if kpis["Max Vg/Vsb Ratio"] >= 1.0:
        st.error(
            "Souders-Brown Carryover Alert: Superficial gas velocity exceeded the droplet settling threshold (Vg/Vsb ≥ 1.0). Increase D_KOD in the sidebar."
        )
    elif kpis["Overpressure Events"] > 0:
        st.warning(
            f"Back-Pressure Alert: KOD pressure exceeded {p_ht_max} kg/cm²g on {kpis['Overpressure Events']} time step(s)."
        )
    else:
        st.success(
            "Operating Envelope Nominal: Zero Heater Treater overpressure events and safe KOD liquid separation maintained."
        )

    st.divider()

    # Interactive Figure 2B P&ID Section
    pid_head, pid_info = st.columns([6, 1.4], vertical_alignment="center")
    with pid_head:
        st.subheader("Modified Process Flow Schematic (Figure 2B — Live State Inspector)")
    with pid_info:
        with st.popover("ⓘ How Figure 2B Works"):
            st.markdown(
                """
                **Proposed Gas Routing Logic**
                1. **HT-1 & HT-2** release wet low-pressure off-gas into the **Knockout Drum (KOD)**.
                2. The **KOD** removes bulk liquid slugs and entrained mist before fuel routing.
                3. **PCV-1** directs conditioned gas to the **HT Burners** to displace high-pressure **S-10** fuel gas.
                4. **PCV-2** remains closed during normal flow and opens dynamically during severe slugs to protect HT back-pressure.

                *Drag the timestamp slider below to inspect valve openings and flame size during a slug surge.*
                """
            )

    inspect_step = st.slider(
        "Inspect Plant Snapshot at Step (10s intervals)",
        min_value=1,
        max_value=len(df_active),
        value=min(int(len(df_active) * 0.55), len(df_active)),
        help="Move this slider to inspect real-time flow, pressure, and valve openings at any point in the simulation (default is centered on a multiphase slug peak).",
    )
    selected_row = df_active.iloc[inspect_step - 1]
    components.html(render_light_pid_svg(selected_row, p_ht_max), height=325)

    st.divider()

    # SCADA Trend Plots
    scada_head, scada_info = st.columns([6, 1.4], vertical_alignment="center")
    with scada_head:
        st.subheader("SCADA Dynamic Trend Profiles")
    with scada_info:
        with st.popover("ⓘ Reading SCADA Plots"):
            st.markdown(
                """
                - **Top Panel (Flows):** Compares total off-gas entering the KOD against gas successfully recycled to the burners, flared gas spikes, and S-10 make-up demand.
                - **Middle Panel (Pressures):** Tracks actual KOD pressure (`P_KOD`) alongside the dynamically adjusted `PCV-1` and `PCV-2` setpoints relative to the red safety line (`HT Max Limit`).
                - **Bottom Panel (Valves & Carryover):** Shows split-range valve travel (`%`) on the left axis and the **Souders-Brown ratio ($V_g / V_{SB}$)** on the right axis.
                """
            )

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "1. Gas Flow Balance (SCMD): Inflow vs. Burner Recovery vs. Flare",
            "2. KOD Pressure & Dynamic PCV Setpoints (kg/cm²g)",
            "3. Split-Range Valve Openings (%) & Souders-Brown Carryover Ratio",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]],
    )

    # Row 1
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["Inflow_SCMD"], name="HT Off-Gas Inflow", line=dict(color="#1E3A8A", dash="dot", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["Recovered_SCMD"], name="Recovered to Burners", line=dict(color="#059669", width=2.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["Flared_SCMD"], name="Flared Gas", line=dict(color="#DC2626", width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["S10_Makeup_SCMD"], name="S-10 Make-Up Gas", line=dict(color="#D97706", width=2)), row=1, col=1)

    # Row 2
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["P_KOD_barg"], name="P_KOD Actual", line=dict(color="#0F4C81", width=2.8)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["P_set1_barg"], name="PCV-1 Setpoint (Burner)", line=dict(color="#059669", dash="dash", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["P_set2_barg"], name="PCV-2 Setpoint (Flare)", line=dict(color="#DC2626", dash="dash", width=2)), row=2, col=1)
    fig.add_hline(y=p_ht_max, line_dash="dot", line_color="#B91C1C", annotation_text="HT Max Safe Limit", row=2, col=1)

    # Row 3
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["PCV1_Burner_pct"], name="PCV-1 Opening (%)", line=dict(color="#059669", width=2.2)), row=3, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["PCV2_Flare_pct"], name="PCV-2 Flare Opening (%)", line=dict(color="#DC2626", width=2.2)), row=3, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df_active["Time_min"], y=df_active["Carryover_Ratio"], name="Vg / Vsb Ratio", line=dict(color="#7C3AED", width=2.2)), row=3, col=1, secondary_y=True)

    fig.update_layout(
        height=780,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A"),
        legend=dict(orientation="h", y=-0.08, bgcolor="#FFFFFF", bordercolor="#CBD5E1", borderwidth=1),
        margin=dict(l=55, r=55, t=45, b=65),
    )
    fig.update_xaxes(title_text="Simulation Time (minutes)", showgrid=True, gridcolor="#E2E8F0", row=3, col=1)
    fig.update_yaxes(title_text="SCMD", showgrid=True, gridcolor="#E2E8F0", row=1, col=1)
    fig.update_yaxes(title_text="kg/cm²g", showgrid=True, gridcolor="#E2E8F0", row=2, col=1)
    fig.update_yaxes(title_text="Valve Opening (%)", showgrid=True, gridcolor="#E2E8F0", row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Vg / Vsb Ratio", row=3, col=1, secondary_y=True)

    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# TAB 2: HEAD-TO-HEAD BENCHMARK & CSV EXPORT
# ---------------------------------------------------------
with tab2:
    bench_head, bench_info = st.columns([6, 1.5], vertical_alignment="center")
    with bench_head:
        st.subheader("Comparative Performance on Identical Slugging Profile")
    with bench_info:
        with st.popover("ⓘ Benchmark Basis"):
            st.markdown(
                """
                **Fair Head-to-Head Evaluation**
                - All three control modes (**Baseline Direct Flare**, **Fixed PID**, and **AI-MPC Optimizer**) are exposed to the **exact same multiphase off-gas inflow profile** defined by your sidebar sliders.
                - Use the **Download CSV** button below to export the complete time-series dataset for thesis figures, LaTeX tables, or statistical validation.
                """
            )

    df_pid = simulate_ggs1("Fixed PID Control", inflow_tuple, burner_demand, d_kod, p_ht_max)
    df_ai = simulate_ggs1("AI-MPC Optimizer", inflow_tuple, burner_demand, d_kod, p_ht_max)

    base_avg = df_base["Flared_SCMD"].mean()
    summary_df = pd.DataFrame(
        [
            {"Control Strategy": "Baseline (Direct Flare)", **compute_kpis(df_base, base_avg)},
            {"Control Strategy": "Fixed PID Control", **compute_kpis(df_pid, base_avg)},
            {"Control Strategy": "AI-MPC Optimizer", **compute_kpis(df_ai, base_avg)},
        ]
    )

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    comp_fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Flared Gas Volume Comparison (SCMD)", "KOD Pressure Stability (kg/cm²g)"),
    )
    comp_fig.add_trace(go.Scatter(x=df_base["Time_min"], y=df_base["Flared_SCMD"], name="Baseline Flare", line=dict(color="#64748B", dash="dot", width=2)), row=1, col=1)
    comp_fig.add_trace(go.Scatter(x=df_pid["Time_min"], y=df_pid["Flared_SCMD"], name="Fixed PID Flare", line=dict(color="#D97706", width=2.4)), row=1, col=1)
    comp_fig.add_trace(go.Scatter(x=df_ai["Time_min"], y=df_ai["Flared_SCMD"], name="AI-MPC Flare", line=dict(color="#059669", width=2.8)), row=1, col=1)

    comp_fig.add_trace(go.Scatter(x=df_pid["Time_min"], y=df_pid["P_KOD_barg"], name="Fixed PID P_KOD", line=dict(color="#D97706", width=2.4)), row=1, col=2)
    comp_fig.add_trace(go.Scatter(x=df_ai["Time_min"], y=df_ai["P_KOD_barg"], name="AI-MPC P_KOD", line=dict(color="#059669", width=2.8)), row=1, col=2)
    comp_fig.add_hline(y=p_ht_max, line_dash="dot", line_color="#DC2626", annotation_text="Safety Limit", row=1, col=2)

    comp_fig.update_layout(
        height=440,
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A"),
        legend=dict(orientation="h", y=-0.20, bgcolor="#FFFFFF", bordercolor="#CBD5E1", borderwidth=1),
    )
    comp_fig.update_xaxes(title_text="Time (minutes)", showgrid=True, gridcolor="#E2E8F0")
    comp_fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0")
    st.plotly_chart(comp_fig, use_container_width=True)

    export_df = pd.DataFrame(
        {
            "Step": df_base["Step"],
            "Time_min": df_base["Time_min"],
            "Inflow_SCMD": df_base["Inflow_SCMD"],
            "Baseline_Flare_SCMD": df_base["Flared_SCMD"],
            "PID_Flare_SCMD": df_pid["Flared_SCMD"],
            "AI_Flare_SCMD": df_ai["Flared_SCMD"],
            "PID_P_KOD_barg": df_pid["P_KOD_barg"],
            "AI_P_KOD_barg": df_ai["P_KOD_barg"],
            "AI_P_set1_barg": df_ai["P_set1_barg"],
            "AI_P_set2_barg": df_ai["P_set2_barg"],
            "AI_Carryover_Ratio": df_ai["Carryover_Ratio"],
        }
    )

    dl_col, dl_info = st.columns([2, 6], vertical_alignment="center")
    with dl_col:
        st.download_button(
            label="Download Benchmark Telemetry (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="ggs1_geleky_flare_benchmark.csv",
            mime="text/csv",
            help="Exports time-series data for all three control modes to import into Excel, Python, or LaTeX.",
        )
    with dl_info:
        st.caption("Exports all 11 telemetry columns across the active simulation horizon for thesis documentation.")
