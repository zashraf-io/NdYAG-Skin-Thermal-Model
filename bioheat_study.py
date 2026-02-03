"""
Bioheat Temperature Calculator for Laser-Skin Interaction
Systematic Parameter Study with Publication-Ready Output

================================================================================
This script runs a comprehensive parameter study across:
- 6 Fitzpatrick skin types
- 2 perfusion cases:
    1. all_vascular: perfusion throughout entire thickness
    2. with_avascular_layer: avascular epidermis + vascular dermis
- Fluence sweep

All parameters are controlled via EXPERIMENT_CONFIG.
Do NOT use command-line arguments — edit the config directly.

SOLVER LOGIC: Identical to bioheat_calc.py (no changes to numerics)
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os

# =============================================================================
# EXPERIMENT CONFIGURATION — EDIT THIS SECTION TO CONTROL ALL EXPERIMENTS
# =============================================================================
EXPERIMENT_CONFIG = {
    # ===== Laser parameters =====
    "wavelength_nm": 1064,
    "pulse_duration_s": 0.05,       # 50 ms pulse
    "total_simulation_time_s": 1.0,  # 1 s (to observe cooling)

    # Fluence sweep (J/cm²)
    "fluence_range_j_cm2": {
        "start": 1.0,
        "stop": 100.0,
        "step": 2.0
    },

    # ===== Skin / optical parameters =====
    # absorbed_fraction: total fraction of incident fluence absorbed (from MC)
    # avascular_thickness_m: thickness of avascular epidermis layer
    # csv_file: path to absorption profile from MC simulation
    "fitzpatrick_types": {
        "I": {
            "csv_file": "A(z)_results/absorption_fitz1_1064nm.csv",
            "absorbed_fraction": 0.15,  # Typical for Fitz I at 1064 nm
            "avascular_thickness_m": 0.00006  # 60 μm
        },
        "II": {
            "csv_file": "A(z)_results/absorption_fitz2_1064nm.csv",
            "absorbed_fraction": 0.18,
            "avascular_thickness_m": 0.00007  # 70 μm
        },
        "III": {
            "csv_file": "A(z)_results/absorption_fitz3_1064nm.csv",
            "absorbed_fraction": 0.22,
            "avascular_thickness_m": 0.00008  # 80 μm
        },
        "IV": {
            "csv_file": "A(z)_results/absorption_fitz4_1064nm.csv",
            "absorbed_fraction": 0.28,
            "avascular_thickness_m": 0.00009  # 90 μm
        },
        "V": {
            "csv_file": "A(z)_results/absorption_fitz5_1064nm.csv",
            "absorbed_fraction": 0.35,
            "avascular_thickness_m": 0.0001  # 100 μm
        },
        "VI": {
            "csv_file": "A(z)_results/absorption_fitz6_1064nm.csv",
            "absorbed_fraction": 0.42,
            "avascular_thickness_m": 0.00011  # 110 μm
        }
    },

    # ===== Thermal properties (constant across runs) =====
    "thermal": {
        "rho": 1050.0,      # tissue density [kg/m³]
        "c": 3600.0,        # specific heat [J/(kg·K)]
        "k": 0.37           # thermal conductivity [W/(m·K)]
    },

    # ===== Blood parameters =====
    "blood": {
        "omega_b": 0.003,   # perfusion rate [1/s] — heated/vasodilated skin
                            # Justification: Laser heating causes vasodilation,
                            # increasing local blood perfusion to dissipate heat.
                            # Literature values:
                            #   Resting skin: 0.0002 – 0.0008 1/s
                            #   Heated/vasodilated: 0.001 – 0.005 1/s
                            # Perfusion time constant τ = 1/ω_b ≈ 333 s
        "rho_b": 1050.0,    # blood density [kg/m³]
        "c_b": 3600.0       # blood specific heat [J/(kg·K)]
    },

    # ===== Initial / boundary conditions =====
    "initial_temperature_c": 34.0,
    "arterial_temperature_c": 37.0,

    # ===== Safety thresholds =====
    "safety_thresholds_c": {
        "pain": 43.0,
        "damage": 60.0
    },

    # ===== Output control =====
    "output_dir": "results/",
    "save_csv": True,
    "save_figures": True,
    
    # ===== Representative case for time/depth plots =====
    "representative_case": {
        "fitzpatrick": "III",
        "fluence_j_cm2": 25.0  # Near damage threshold
    },
    
    # ==========================================================================
    # PARAMETER SWEEP MODE
    # ==========================================================================
    # Set to True to enable sweeping over pulse duration, perfusion, and 
    # avascular thickness. When False, uses the original single-value logic.
    "enable_parameter_sweep": True,
    
    # Sweep ranges (only used when enable_parameter_sweep = True)
    "sweep_ranges": {
        # Pulse duration sweep [s]
        "pulse_durations_s": [0.005, 0.01, 0.05, 0.1, 0.5],
        
        # Perfusion rate sweep [1/s]
        # Realistic physiological range:
        #   0.0: No perfusion (control)
        #   0.0005: Resting skin
        #   0.001: Low perfusion
        #   0.003: Heated/vasodilated skin
        #   0.005: High perfusion
        "omega_b_values": [0.0, 0.0005, 0.001, 0.003, 0.005],
        
        # Avascular (epidermal) thickness sweep [m]
        # 0: fully vascular, 50-150 μm: realistic epidermis
        "avascular_thicknesses_m": [0.0, 0.00005, 0.00008, 0.0001, 0.00015],
        
        # Fluence values for sweep mode [J/cm²]
        "fluences_j_cm2": [5, 10, 15, 20, 25, 30],
        
        # Total simulation time for sweep mode [s]
        "total_simulation_time_s": 5.0
    },
    
    # Output directory for sweep mode
    "sweep_output_dir": "results/parameter_sweep/"
}


# =============================================================================
# THERMAL PARAMETERS (SI units) — From config
# =============================================================================
def _get_thermal_params():
    """Get thermal parameters from config."""
    th = EXPERIMENT_CONFIG["thermal"]
    blood = EXPERIMENT_CONFIG["blood"]
    return {
        "RHO": th["rho"],
        "C": th["c"],
        "K": th["k"],
        "ALPHA": th["k"] / (th["rho"] * th["c"]),
        "OMEGA_B": blood["omega_b"],
        "RHO_B": blood["rho_b"],
        "C_B": blood["c_b"],
        "T_ARTERIAL": EXPERIMENT_CONFIG["arterial_temperature_c"],
        "T_INITIAL": EXPERIMENT_CONFIG["initial_temperature_c"]
    }


# =============================================================================
# LOAD AND PROCESS MC ABSORPTION DATA
# (Identical to bioheat_calc.py)
# =============================================================================
def load_absorption_data(csv_path: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Load MC absorption data.
    
    Returns:
        z: depth array [m]
        A_norm: normalized absorption shape (sum = 1) [dimensionless]
        dz: bin width [m]
        absorbed_fraction: total fraction of incident fluence absorbed [-]
    """
    df = pd.read_csv(csv_path)
    z_mm = df["depth_mm"].values
    A_raw = df["absorption_norm"].values
    
    z_m = z_mm * 1e-3  # mm → m
    dz_m = z_m[1] - z_m[0]
    
    absorbed_fraction = A_raw.sum()
    A_norm = A_raw / absorbed_fraction
    
    return z_m, A_norm, dz_m, absorbed_fraction


# =============================================================================
# VOLUMETRIC HEAT SOURCE
# (Identical to bioheat_calc.py)
# =============================================================================
def compute_energy_density(
    A_norm: np.ndarray,
    dz_m: float,
    fluence_J_cm2: float,
    absorbed_fraction: float
) -> np.ndarray:
    """
    Compute deposited energy density H(z) from MC absorption data.
    
    Formula: H(z) = F × absorbed_fraction × A_norm(z) / Δz  [J/m³]
    """
    fluence_J_m2 = fluence_J_cm2 * 1e4
    H = fluence_J_m2 * absorbed_fraction * A_norm / dz_m
    return H


def compute_heat_source(
    A_norm: np.ndarray,
    dz_m: float,
    fluence_J_cm2: float,
    pulse_duration_s: float,
    absorbed_fraction: float
) -> np.ndarray:
    """
    Compute volumetric heat source Q(z) during the laser pulse.
    
    Formula: Q(z) = H(z) / t_p  [W/m³]
    """
    H = compute_energy_density(A_norm, dz_m, fluence_J_cm2, absorbed_fraction)
    Q = H / pulse_duration_s
    return Q


# =============================================================================
# 1D PENNES BIOHEAT SOLVER (Explicit Finite Difference - FTCS)
# (Identical to bioheat_calc.py)
# =============================================================================
def solve_bioheat_1d(
    z: np.ndarray,
    A_norm: np.ndarray,
    dz_m: float,
    fluence_J_cm2: float,
    pulse_duration_s: float,
    total_time_s: float,
    absorbed_fraction: float,
    include_perfusion: bool = False,
    avascular_thickness_m: float = 0.0001,
    dt_factor: float = 0.4,
    return_history: bool = False
) -> tuple:
    """
    Solve 1D Pennes bioheat equation using explicit finite differences.
    
    Scheme: T[i,n+1] = T[i,n] + α(Δt/Δz²)(T[i+1] - 2T[i] + T[i-1])
                      - (ωb ρb cb / ρc) Δt (T[i] - Ta)  [vascular region only]
                      + Q[i] Δt / (ρc)
    
    Returns:
        T_final: temperature at end of simulation [°C]
        T_max_z: maximum temperature at each depth [°C]
        t: time array [s]
        (optional) T_history: full temperature history [nz x nt]
    """
    p = _get_thermal_params()
    RHO, C, K, ALPHA = p["RHO"], p["C"], p["K"], p["ALPHA"]
    OMEGA_B, RHO_B, C_B = p["OMEGA_B"], p["RHO_B"], p["C_B"]
    T_ARTERIAL, T_INITIAL = p["T_ARTERIAL"], p["T_INITIAL"]
    
    nz = len(z)
    dz = z[1] - z[0]
    
    # Time step (stability-limited)
    dt_max = dz**2 / (2 * ALPHA)
    dt = dt_factor * dt_max
    
    # Use arange so that t[n] = n*dt exactly
    t = np.arange(0, total_time_s + dt, dt)
    nt = len(t)
    
    # Initialize temperature field
    T = np.ones(nz) * T_INITIAL
    T_max_z = T.copy()
    
    if return_history:
        T_history = np.zeros((nz, nt))
        T_history[:, 0] = T
    
    # Heat source during pulse [W/m³]
    Q_pulse = compute_heat_source(A_norm, dz_m, fluence_J_cm2,
                                  pulse_duration_s, absorbed_fraction)
    
    # Precompute coefficients
    diff_coeff = ALPHA * dt / dz**2
    source_coeff = dt / (RHO * C)
    
    # Depth-dependent perfusion coefficient (vascular mask)
    # Vascular region: z >= avascular_thickness_m (has blood vessels)
    # Avascular region: z < avascular_thickness_m (no blood vessels)
    if include_perfusion:
        base_perf_coeff = OMEGA_B * RHO_B * C_B * dt / (RHO * C)
        vascular_mask = (z >= avascular_thickness_m).astype(float)
        perf_coeff = base_perf_coeff * vascular_mask
    else:
        perf_coeff = np.zeros(nz)
    
    # Time integration
    for n in range(nt - 1):
        T_new = T.copy()
        current_time = t[n]
        
        # Heat source (on during pulse only)
        Q = Q_pulse if current_time < pulse_duration_s else np.zeros(nz)
        
        # Bin 0: adiabatic BC (dT/dz = 0 at surface)
        T_new[0] = T[0] + diff_coeff * (T[1] - T[0]) + source_coeff * Q[0]
        if include_perfusion:
            T_new[0] += -perf_coeff[0] * (T[0] - T_ARTERIAL)
        
        # Interior points (FTCS scheme)
        for i in range(1, nz - 1):
            diffusion = diff_coeff * (T[i+1] - 2*T[i] + T[i-1])
            perfusion = -perf_coeff[i] * (T[i] - T_ARTERIAL)
            source = source_coeff * Q[i]
            T_new[i] = T[i] + diffusion + perfusion + source
        
        # Boundary conditions
        T_new[-1] = T_INITIAL  # z=zmax: fixed temperature
        
        T = T_new
        T_max_z = np.maximum(T_max_z, T)
        
        if return_history:
            T_history[:, n+1] = T
    
    if return_history:
        return T, T_max_z, t, T_history
    return T, T_max_z, t


# =============================================================================
# MAXIMUM SAFE FLUENCE DETERMINATION
# (Identical to bioheat_calc.py)
# =============================================================================
def find_max_safe_fluence(
    z: np.ndarray,
    A_norm: np.ndarray,
    dz_m: float,
    pulse_duration_s: float,
    total_time_s: float,
    absorbed_fraction: float,
    T_threshold: float = 60.0,
    fluence_range: tuple = (1.0, 100.0),
    num_points: int = 50,
    include_perfusion: bool = False,
    avascular_thickness_m: float = 0.0001
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Sweep fluence values to find maximum safe fluence below damage threshold.
    
    Returns:
        max_safe_fluence: maximum fluence with T_peak < T_threshold [J/cm²]
        fluences: tested fluence values [J/cm²]
        peak_temps: peak temperature for each fluence [°C]
    """
    fluences = np.linspace(fluence_range[0], fluence_range[1], num_points)
    peak_temps = np.zeros(num_points)
    
    for i, F in enumerate(fluences):
        _, T_max_z, _ = solve_bioheat_1d(
            z, A_norm, dz_m, F, pulse_duration_s, total_time_s,
            absorbed_fraction, include_perfusion, avascular_thickness_m
        )
        peak_temps[i] = T_max_z.max()
    
    # Find maximum safe fluence
    safe_mask = peak_temps < T_threshold
    if safe_mask.any():
        max_safe_fluence = fluences[safe_mask].max()
    else:
        max_safe_fluence = 0.0
    
    return max_safe_fluence, fluences, peak_temps


# =============================================================================
# FLUENCE SWEEP WRAPPER (returns structured data)
# =============================================================================
def run_fluence_sweep(
    z: np.ndarray,
    A_norm: np.ndarray,
    dz_m: float,
    fluences: np.ndarray,
    absorbed_fraction: float,
    include_perfusion: bool,
    avascular_thickness_m: float
) -> dict:
    """
    Run bioheat simulation for each fluence value.
    
    Returns dict with arrays:
        fluence_j_cm2, T_max_c, z_T_max_m
    """
    cfg = EXPERIMENT_CONFIG
    pulse_s = cfg["pulse_duration_s"]
    total_s = cfg["total_simulation_time_s"]
    
    n = len(fluences)
    T_max_arr = np.zeros(n)
    z_T_max_arr = np.zeros(n)
    
    for i, F in enumerate(fluences):
        _, T_max_z, _ = solve_bioheat_1d(
            z, A_norm, dz_m, F, pulse_s, total_s,
            absorbed_fraction, include_perfusion, avascular_thickness_m
        )
        T_max_arr[i] = T_max_z.max()
        z_T_max_arr[i] = z[T_max_z.argmax()]
    
    return {
        "fluence_j_cm2": fluences,
        "T_max_c": T_max_arr,
        "z_T_max_m": z_T_max_arr
    }


# =============================================================================
# PLOTTING FUNCTIONS (Publication-Ready)
# =============================================================================
def setup_plot_style():
    """Configure matplotlib for publication-quality plots."""
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'legend.fontsize': 10,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'lines.linewidth': 2
    })


def plot_absorption_depth(z: np.ndarray, A_norm: np.ndarray, 
                         fitzpatrick: str, output_dir: str):
    """FIGURE 1: Absorption vs Depth (one per Fitzpatrick type)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(z * 1e3, A_norm * 100, 'b-', linewidth=2)
    ax.set_xlabel("Depth (mm)")
    ax.set_ylabel("Normalized Absorption (%/bin)")
    ax.set_title(f"Monte Carlo Absorption Profile — Fitzpatrick {fitzpatrick}")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, z[-1] * 1e3)
    ax.set_ylim(bottom=0)
    
    filepath = os.path.join(output_dir, f"absorption_depth_fitzpatrick_{fitzpatrick}.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_tmax_vs_fluence(results_all_vascular: dict, results_with_avascular: dict,
                         fitzpatrick: str, output_dir: str):
    """FIGURE 2: Tmax vs Fluence (one per Fitzpatrick, two curves)."""
    cfg = EXPERIMENT_CONFIG
    T_pain = cfg["safety_thresholds_c"]["pain"]
    T_damage = cfg["safety_thresholds_c"]["damage"]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    fluences = results_all_vascular["fluence_j_cm2"]
    
    ax.plot(fluences, results_with_avascular["T_max_c"], 'r-', 
            label="Avascular epidermis", linewidth=2)
    ax.plot(fluences, results_all_vascular["T_max_c"], 'b--', 
            label="All vascular", linewidth=2)
    
    ax.axhline(T_pain, color='orange', linestyle=':', linewidth=1.5,
               label=f"Pain threshold ({T_pain}°C)")
    ax.axhline(T_damage, color='red', linestyle=':', linewidth=1.5,
               label=f"Damage threshold ({T_damage}°C)")
    
    ax.set_xlabel("Fluence (J/cm²)")
    ax.set_ylabel("Maximum Temperature (°C)")
    ax.set_title(f"Temperature Response — Fitzpatrick {fitzpatrick}")
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(fluences[0], fluences[-1])
    
    filepath = os.path.join(output_dir, f"tmax_vs_fluence_fitzpatrick_{fitzpatrick}.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_safe_fluence_vs_fitzpatrick(all_results: dict, output_dir: str):
    """FIGURE 3: Safe Fluence vs Fitzpatrick Type (single figure)."""
    cfg = EXPERIMENT_CONFIG
    T_damage = cfg["safety_thresholds_c"]["damage"]
    
    fitz_types = list(cfg["fitzpatrick_types"].keys())
    
    safe_all_vascular = []
    safe_with_avascular = []
    
    for ft in fitz_types:
        res_av = all_results[ft]["all_vascular"]
        fluences_av = res_av["fluence_j_cm2"]
        safe_mask_av = res_av["T_max_c"] < T_damage
        sf_av = fluences_av[safe_mask_av].max() if safe_mask_av.any() else 0.0
        safe_all_vascular.append(sf_av)
        
        res_wa = all_results[ft]["with_avascular_layer"]
        fluences_wa = res_wa["fluence_j_cm2"]
        safe_mask_wa = res_wa["T_max_c"] < T_damage
        sf_wa = fluences_wa[safe_mask_wa].max() if safe_mask_wa.any() else 0.0
        safe_with_avascular.append(sf_wa)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    x = np.arange(len(fitz_types))
    
    ax.plot(x, safe_with_avascular, 'rs-', markersize=8, linewidth=2,
            label="Avascular epidermis")
    ax.plot(x, safe_all_vascular, 'bo--', markersize=8, linewidth=2,
            label="All vascular")
    
    ax.set_xlabel("Fitzpatrick Skin Type")
    ax.set_ylabel(f"Maximum Safe Fluence (J/cm²)\n[T < {T_damage}°C]")
    ax.set_title("Safe Fluence Threshold by Skin Type")
    ax.set_xticks(x)
    ax.set_xticklabels(fitz_types)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    
    filepath = os.path.join(output_dir, "safe_fluence_vs_fitzpatrick.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_temperature_vs_time(z: np.ndarray, A_norm: np.ndarray, dz_m: float,
                             fitzpatrick: str, fitz_params: dict,
                             fluence: float, output_dir: str):
    """FIGURE 4: Temperature vs Time (representative case)."""
    cfg = EXPERIMENT_CONFIG
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # With avascular epidermis layer
    _, _, t, T_history_avascular = solve_bioheat_1d(
        z, A_norm, dz_m, fluence,
        cfg["pulse_duration_s"], cfg["total_simulation_time_s"],
        fitz_params["absorbed_fraction"],
        include_perfusion=True,
        avascular_thickness_m=fitz_params["avascular_thickness_m"],
        return_history=True
    )
    
    # All vascular (perfusion everywhere)
    _, _, _, T_history_all_vascular = solve_bioheat_1d(
        z, A_norm, dz_m, fluence,
        cfg["pulse_duration_s"], cfg["total_simulation_time_s"],
        fitz_params["absorbed_fraction"],
        include_perfusion=True,
        avascular_thickness_m=0.0,  # No avascular layer
        return_history=True
    )
    
    t_ms = t * 1e3
    T_surface_avascular = T_history_avascular[0, :]
    T_surface_all_vascular = T_history_all_vascular[0, :]
    
    ax.plot(t_ms, T_surface_avascular, 'r-', label="Avascular epidermis")
    ax.plot(t_ms, T_surface_all_vascular, 'b--', label="All vascular")
    
    T_pain = cfg["safety_thresholds_c"]["pain"]
    T_damage = cfg["safety_thresholds_c"]["damage"]
    ax.axhline(T_pain, color='orange', linestyle=':', label=f"Pain ({T_pain}°C)")
    ax.axhline(T_damage, color='red', linestyle=':', label=f"Damage ({T_damage}°C)")
    
    pulse_ms = cfg["pulse_duration_s"] * 1e3
    ax.axvline(pulse_ms, color='gray', linestyle='--', alpha=0.5, 
               label=f"Pulse end ({pulse_ms:.1f} ms)")
    
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Surface Temperature (°C)")
    ax.set_title(f"Temperature vs Time — Fitzpatrick {fitzpatrick}, F = {fluence} J/cm²")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    filepath = os.path.join(output_dir, f"temperature_vs_time_fitzpatrick_{fitzpatrick}.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"  Saved: {filepath}")


def plot_temperature_vs_depth(z: np.ndarray, A_norm: np.ndarray, dz_m: float,
                              fitzpatrick: str, fitz_params: dict,
                              fluence: float, output_dir: str):
    """FIGURE 5: Temperature vs Depth at peak time."""
    cfg = EXPERIMENT_CONFIG
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # With avascular epidermis layer
    _, T_max_z_avascular, _ = solve_bioheat_1d(
        z, A_norm, dz_m, fluence,
        cfg["pulse_duration_s"], cfg["total_simulation_time_s"],
        fitz_params["absorbed_fraction"],
        include_perfusion=True,
        avascular_thickness_m=fitz_params["avascular_thickness_m"]
    )
    
    # All vascular (perfusion everywhere)
    _, T_max_z_all_vascular, _ = solve_bioheat_1d(
        z, A_norm, dz_m, fluence,
        cfg["pulse_duration_s"], cfg["total_simulation_time_s"],
        fitz_params["absorbed_fraction"],
        include_perfusion=True,
        avascular_thickness_m=0.0  # No avascular layer
    )
    
    z_mm = z * 1e3
    
    ax.plot(z_mm, T_max_z_avascular, 'r-', label="Avascular epidermis")
    ax.plot(z_mm, T_max_z_all_vascular, 'b--', label="All vascular")
    
    T_pain = cfg["safety_thresholds_c"]["pain"]
    T_damage = cfg["safety_thresholds_c"]["damage"]
    ax.axhline(T_pain, color='orange', linestyle=':', label=f"Pain ({T_pain}°C)")
    ax.axhline(T_damage, color='red', linestyle=':', label=f"Damage ({T_damage}°C)")
    
    epi_mm = fitz_params["avascular_thickness_m"] * 1e3
    ax.axvline(epi_mm, color='gray', linestyle='--', alpha=0.5,
               label=f"Epidermis ({epi_mm:.2f} mm)")
    
    ax.set_xlabel("Depth (mm)")
    ax.set_ylabel("Peak Temperature (°C)")
    ax.set_title(f"Temperature Profile — Fitzpatrick {fitzpatrick}, F = {fluence} J/cm²")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, min(5, z[-1] * 1e3))
    
    filepath = os.path.join(output_dir, f"temperature_vs_depth_fitzpatrick_{fitzpatrick}.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"  Saved: {filepath}")


# =============================================================================
# CSV EXPORT
# =============================================================================
def export_csv(all_results: dict, output_dir: str):
    """Export one CSV per Fitzpatrick type."""
    for fitz_type, perf_results in all_results.items():
        rows = []
        
        for perf_case, data in perf_results.items():
            n = len(data["fluence_j_cm2"])
            for i in range(n):
                rows.append({
                    "fluence_j_cm2": data["fluence_j_cm2"][i],
                    "T_max_c": data["T_max_c"][i],
                    "z_T_max_mm": data["z_T_max_m"][i] * 1e3,
                    "perfusion_case": perf_case
                })
        
        df = pd.DataFrame(rows)
        filepath = os.path.join(output_dir, f"results_fitzpatrick_{fitz_type}.csv")
        df.to_csv(filepath, index=False)
        print(f"  Saved: {filepath}")


# =============================================================================
# VALIDATION
# =============================================================================
def validate_results(all_results: dict):
    """Run validation checks on results."""
    print("\n" + "="*60)
    print("VALIDATION CHECKS")
    print("="*60)
    
    warnings = []
    
    for fitz_type, perf_results in all_results.items():
        for perf_case, data in perf_results.items():
            fluences = data["fluence_j_cm2"]
            T_max = data["T_max_c"]
            
            # Check: Tmax should increase monotonically with fluence
            if not np.all(np.diff(T_max) >= -0.01):
                warnings.append(
                    f"WARNING: {fitz_type}/{perf_case}: "
                    f"Tmax not monotonically increasing with fluence"
                )
    
    # Check: All vascular should have lower temps than avascular epidermis
    for fitz_type, perf_results in all_results.items():
        if "all_vascular" in perf_results and "with_avascular_layer" in perf_results:
            T_all_vascular = perf_results["all_vascular"]["T_max_c"]
            T_with_avascular = perf_results["with_avascular_layer"]["T_max_c"]
            
            if not np.all(T_all_vascular <= T_with_avascular + 0.1):
                warnings.append(
                    f"WARNING: {fitz_type}: "
                    f"All-vascular case not cooler than avascular epidermis case"
                )
    
    if warnings:
        for w in warnings:
            print(f"  {w}")
    else:
        print("  ✓ All validation checks passed")
    
    return len(warnings) == 0


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    """Run the complete parameter study."""
    cfg = EXPERIMENT_CONFIG
    
    setup_plot_style()
    
    # Create output directory
    output_dir = cfg["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Generate fluence array
    fl_cfg = cfg["fluence_range_j_cm2"]
    fluences = np.arange(fl_cfg["start"], fl_cfg["stop"] + fl_cfg["step"], fl_cfg["step"])
    
    print("="*60)
    print("LASER-TISSUE INTERACTION PARAMETER STUDY")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Wavelength: {cfg['wavelength_nm']} nm")
    print(f"  Pulse duration: {cfg['pulse_duration_s']*1e3:.1f} ms")
    print(f"  Simulation time: {cfg['total_simulation_time_s']*1e3:.1f} ms")
    print(f"  Fluence range: {fl_cfg['start']} - {fl_cfg['stop']} J/cm² (step {fl_cfg['step']})")
    print(f"  Fitzpatrick types: {list(cfg['fitzpatrick_types'].keys())}")
    print(f"  Output directory: {output_dir}")
    
    # Store all results
    all_results = {}
    absorption_data = {}
    
    print("\n" + "-"*60)
    print("RUNNING SIMULATIONS")
    print("-"*60)
    
    T_damage = cfg["safety_thresholds_c"]["damage"]
    
    for fitz_type, fitz_params in cfg["fitzpatrick_types"].items():
        print(f"\nFitzpatrick {fitz_type}:")
        
        # Load absorption data
        csv_path = fitz_params["csv_file"]
        z, A_norm, dz, _ = load_absorption_data(csv_path)
        
        # Use absorbed_fraction from config (override CSV if pre-normalized)
        absorbed_fraction = fitz_params["absorbed_fraction"]
        avascular_thickness = fitz_params["avascular_thickness_m"]
        
        absorption_data[fitz_type] = {"z": z, "A_norm": A_norm, "dz": dz}
        print(f"  Loaded: {csv_path}")
        print(f"  Absorbed fraction: {absorbed_fraction:.2%}")
        
        all_results[fitz_type] = {}
        
        # Case 1: All vascular (perfusion throughout entire thickness)
        print(f"  Running: all vascular...", end=" ")
        results_all_vascular = run_fluence_sweep(
            z, A_norm, dz, fluences,
            absorbed_fraction,
            include_perfusion=True,
            avascular_thickness_m=0.0  # No avascular layer
        )
        all_results[fitz_type]["all_vascular"] = results_all_vascular
        safe_mask_av = results_all_vascular["T_max_c"] < T_damage
        sf_av = fluences[safe_mask_av].max() if safe_mask_av.any() else 0.0
        print(f"Safe fluence: {sf_av:.1f} J/cm²")
        
        # Case 2: With avascular epidermis layer
        print(f"  Running: with avascular epidermis ({avascular_thickness*1e6:.0f} μm)...", end=" ")
        results_with_avascular = run_fluence_sweep(
            z, A_norm, dz, fluences,
            absorbed_fraction,
            include_perfusion=True,
            avascular_thickness_m=avascular_thickness
        )
        all_results[fitz_type]["with_avascular_layer"] = results_with_avascular
        safe_mask_wa = results_with_avascular["T_max_c"] < T_damage
        sf_wa = fluences[safe_mask_wa].max() if safe_mask_wa.any() else 0.0
        print(f"Safe fluence: {sf_wa:.1f} J/cm²")
    
    # Generate figures
    if cfg["save_figures"]:
        print("\n" + "-"*60)
        print("GENERATING FIGURES")
        print("-"*60)
        
        for fitz_type, fitz_params in cfg["fitzpatrick_types"].items():
            print(f"\nFitzpatrick {fitz_type}:")
            
            ad = absorption_data[fitz_type]
            
            # Figure 1: Absorption vs Depth
            plot_absorption_depth(ad["z"], ad["A_norm"], fitz_type, output_dir)
            
            # Figure 2: Tmax vs Fluence
            plot_tmax_vs_fluence(
                all_results[fitz_type]["all_vascular"],
                all_results[fitz_type]["with_avascular_layer"],
                fitz_type, output_dir
            )
        
        # Figure 3: Safe Fluence vs Fitzpatrick
        print(f"\nSummary figure:")
        plot_safe_fluence_vs_fitzpatrick(all_results, output_dir)
        
        # Figures 4 & 5: Representative case
        rep = cfg["representative_case"]
        rep_fitz = rep["fitzpatrick"]
        rep_fluence = rep["fluence_j_cm2"]
        print(f"\nRepresentative case (Fitzpatrick {rep_fitz}, F={rep_fluence} J/cm²):")
        
        ad = absorption_data[rep_fitz]
        fitz_params = cfg["fitzpatrick_types"][rep_fitz]
        
        plot_temperature_vs_time(
            ad["z"], ad["A_norm"], ad["dz"],
            rep_fitz, fitz_params, rep_fluence, output_dir
        )
        
        plot_temperature_vs_depth(
            ad["z"], ad["A_norm"], ad["dz"],
            rep_fitz, fitz_params, rep_fluence, output_dir
        )
    
    # Export CSV
    if cfg["save_csv"]:
        print("\n" + "-"*60)
        print("EXPORTING CSV DATA")
        print("-"*60)
        export_csv(all_results, output_dir)
    
    # Validation
    validate_results(all_results)
    
    print("\n" + "="*60)
    print("STUDY COMPLETE")
    print("="*60)
    print(f"Results saved to: {output_dir}")
    
    return all_results


# =============================================================================
# PARAMETER SWEEP MODE
# =============================================================================
def run_parameter_sweep():
    """
    Run comprehensive parameter sweep over pulse duration, perfusion rate,
    and avascular thickness. Only called when enable_parameter_sweep = True.
    """
    cfg = EXPERIMENT_CONFIG
    sweep = cfg["sweep_ranges"]
    
    setup_plot_style()
    
    # Create output directory
    output_dir = cfg["sweep_output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("PARAMETER SWEEP MODE")
    print("="*70)
    print(f"\nSweep Configuration:")
    print(f"  Pulse durations: {[p*1000 for p in sweep['pulse_durations_s']]} ms")
    print(f"  Perfusion rates: {sweep['omega_b_values']} 1/s")
    print(f"  Avascular thicknesses: {[a*1e6 for a in sweep['avascular_thicknesses_m']]} μm")
    print(f"  Fluences: {sweep['fluences_j_cm2']} J/cm²")
    print(f"  Fitzpatrick types: {list(cfg['fitzpatrick_types'].keys())}")
    print(f"  Output directory: {output_dir}")
    
    # Preload absorption data
    absorption_cache = {}
    for fitz_type, fitz_params in cfg["fitzpatrick_types"].items():
        try:
            z, A_norm, dz, _ = load_absorption_data(fitz_params["csv_file"])
            absorption_cache[fitz_type] = {
                "z": z, "A_norm": A_norm, "dz": dz,
                "absorbed_fraction": fitz_params["absorbed_fraction"]
            }
        except FileNotFoundError as e:
            print(f"  Warning: {e}")
    
    # Count total simulations
    n_total = (
        len(sweep["fluences_j_cm2"]) *
        len(sweep["pulse_durations_s"]) *
        len(absorption_cache) *
        len(sweep["omega_b_values"]) *
        len(sweep["avascular_thicknesses_m"])
    )
    print(f"\nTotal simulations: {n_total}")
    
    # Store results
    all_results = []
    count = 0
    
    print("\n" + "-"*60)
    print("RUNNING SIMULATIONS")
    print("-"*60)
    
    T_pain = cfg["safety_thresholds_c"]["pain"]
    
    for fitz_type in absorption_cache.keys():
        ad = absorption_cache[fitz_type]
        
        for pulse in sweep["pulse_durations_s"]:
            for fluence in sweep["fluences_j_cm2"]:
                for omega in sweep["omega_b_values"]:
                    for avascular in sweep["avascular_thicknesses_m"]:
                        # Temporarily override omega_b for this run
                        original_omega = cfg["blood"]["omega_b"]
                        cfg["blood"]["omega_b"] = omega
                        
                        # Run with history to compute extra metrics
                        T_final, T_max_z, t, T_history = solve_bioheat_1d(
                            ad["z"], ad["A_norm"], ad["dz"],
                            fluence, pulse,
                            sweep["total_simulation_time_s"],
                            ad["absorbed_fraction"],
                            include_perfusion=(omega > 0),
                            avascular_thickness_m=avascular,
                            return_history=True
                        )
                        
                        # Restore original
                        cfg["blood"]["omega_b"] = original_omega
                        
                        # Compute extra metrics from temperature history
                        T_surface = T_history[0, :]
                        dt = t[1] - t[0]
                        
                        # Time above pain threshold (43°C)
                        above_pain = T_surface > T_pain
                        time_above_43C_s = np.sum(above_pain) * dt
                        
                        # Cooling time: time to drop 5°C from peak
                        T_max_surface = T_surface.max()
                        idx_peak = np.argmax(T_surface)
                        T_target = T_max_surface - 5.0
                        cooling_time_5C_s = None
                        for i in range(idx_peak, len(T_surface)):
                            if T_surface[i] <= T_target:
                                cooling_time_5C_s = t[i] - t[idx_peak]
                                break
                        if cooling_time_5C_s is None:
                            cooling_time_5C_s = t[-1] - t[idx_peak]
                        
                        # Store result with extra metrics
                        all_results.append({
                            "fitzpatrick": fitz_type,
                            "pulse_duration_ms": pulse * 1000,
                            "fluence_j_cm2": fluence,
                            "omega_b_1_s": omega,
                            "avascular_thickness_um": avascular * 1e6,
                            "T_max_surface_c": T_max_z[0],
                            "T_max_overall_c": T_max_z.max(),
                            "depth_of_T_max_um": ad["z"][T_max_z.argmax()] * 1e6,
                            "time_above_43C_ms": time_above_43C_s * 1000,
                            "cooling_time_5C_ms": cooling_time_5C_s * 1000
                        })
                        
                        count += 1
                        if count % 100 == 0:
                            print(f"  Completed {count}/{n_total}...")
    
    print(f"  Completed all {n_total} simulations.")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Export CSV
    csv_path = os.path.join(output_dir, "sweep_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")
    
    # Generate sweep figures
    print("\n" + "-"*60)
    print("GENERATING SWEEP FIGURES")
    print("-"*60)
    
    _plot_sweep_figures(df, sweep, cfg, output_dir)
    
    print("\n" + "="*70)
    print("PARAMETER SWEEP COMPLETE")
    print("="*70)
    print(f"Results saved to: {output_dir}")
    
    return df


def _plot_sweep_figures(df: pd.DataFrame, sweep: dict, cfg: dict, output_dir: str):
    """Generate publication figures for parameter sweep results."""
    T_damage = cfg["safety_thresholds_c"]["damage"]
    T_pain = cfg["safety_thresholds_c"]["pain"]
    
    # --- Figure 1: Thermal Confinement (Pulse Duration Effect) ---
    print("\n  Generating thermal confinement plots...")
    for fitz in df["fitzpatrick"].unique():
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Fix: omega=0.003, avascular=80μm, vary pulse duration
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["omega_b_1_s"] == 0.003) &
                    (np.isclose(df["avascular_thickness_um"], 80))]
        
        if subset.empty:
            # Try with available avascular thickness
            subset = df[(df["fitzpatrick"] == fitz) & 
                        (df["omega_b_1_s"] == 0.003)]
            if not subset.empty:
                av = subset["avascular_thickness_um"].iloc[0]
                subset = subset[np.isclose(subset["avascular_thickness_um"], av)]
        
        if subset.empty:
            plt.close(fig)
            continue
        
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(sweep["fluences_j_cm2"])))
        
        for i, fluence in enumerate(sweep["fluences_j_cm2"]):
            f_data = subset[subset["fluence_j_cm2"] == fluence].sort_values("pulse_duration_ms")
            if not f_data.empty:
                ax.plot(f_data["pulse_duration_ms"], f_data["T_max_surface_c"],
                        'o-', color=colors[i], label=f"F={fluence} J/cm²")
        
        ax.axhline(T_damage, color='red', linestyle=':', label='60°C')
        ax.set_xlabel("Pulse Duration (ms)")
        ax.set_ylabel("Peak Surface Temperature (°C)")
        ax.set_title(f"Thermal Confinement — Fitzpatrick {fitz}")
        ax.set_xscale('log')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(output_dir, f"thermal_confinement_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")
    
    # --- Figure 2: Perfusion Effect ---
    print("\n  Generating perfusion effect plots...")
    for fitz in df["fitzpatrick"].unique():
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Fix: pulse=50ms, avascular=80μm, vary omega
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["pulse_duration_ms"] == 50)]
        
        if subset.empty:
            plt.close(fig)
            continue
        
        colors = plt.cm.plasma(np.linspace(0, 0.9, len(sweep["omega_b_values"])))
        omega_labels = {0.0: "No perfusion", 0.0005: "Resting perfusion", 0.001: "Low perfusion", 
                        0.003: "Vasodilated perfusion", 0.005: "High perfusion"}
        
        for i, omega in enumerate(sweep["omega_b_values"]):
            o_data = subset[subset["omega_b_1_s"] == omega].sort_values("fluence_j_cm2")
            if not o_data.empty:
                label = omega_labels.get(omega, f"ω={omega}")
                ax.plot(o_data["fluence_j_cm2"], o_data["T_max_surface_c"],
                        'o-', color=colors[i], label=label)
        
        ax.axhline(T_damage, color='red', linestyle=':', label='60°C')
        ax.set_xlabel("Fluence (J/cm²)")
        ax.set_ylabel("Peak Surface Temperature (°C)")
        ax.set_title(f"Perfusion Effect — Fitzpatrick {fitz}, τ=50 ms")
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(output_dir, f"perfusion_effect_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")
    
    # --- Figure 3: Avascular Thickness Effect ---
    print("\n  Generating avascular thickness effect plots...")
    for fitz in df["fitzpatrick"].unique():
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Fix: pulse=50ms, omega=0.003, vary avascular thickness
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["pulse_duration_ms"] == 50) &
                    (df["omega_b_1_s"] == 0.003)]
        
        if subset.empty:
            plt.close(fig)
            continue
        
        colors = plt.cm.coolwarm(np.linspace(0, 1, len(sweep["avascular_thicknesses_m"])))
        
        for i, av in enumerate(sweep["avascular_thicknesses_m"]):
            av_um = av * 1e6
            a_data = subset[np.isclose(subset["avascular_thickness_um"], av_um)].sort_values("fluence_j_cm2")
            if not a_data.empty:
                ax.plot(a_data["fluence_j_cm2"], a_data["T_max_surface_c"],
                        'o-', color=colors[i], label=f"{av_um:.0f} μm")
        
        ax.axhline(T_damage, color='red', linestyle=':', label='60°C')
        ax.set_xlabel("Fluence (J/cm²)")
        ax.set_ylabel("Peak Surface Temperature (°C)")
        ax.set_title(f"Avascular Thickness Effect — Fitzpatrick {fitz}")
        ax.legend(title="Epidermis", loc='best')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(output_dir, f"avascular_effect_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")
    
    # --- Figure 4: Fitzpatrick Comparison ---
    print("\n  Generating Fitzpatrick comparison plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Fix: pulse=50ms, omega=0.003, avascular=80μm
    fitz_colors = {'I': '#FFE4C4', 'II': '#DEB887', 'III': '#D2691E',
                   'IV': '#8B4513', 'V': '#654321', 'VI': '#3D2314'}
    
    for fitz in df["fitzpatrick"].unique():
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["pulse_duration_ms"] == 50) &
                    (df["omega_b_1_s"] == 0.003)]
        
        if subset.empty:
            continue
        
        # Use first available avascular thickness
        av = subset["avascular_thickness_um"].iloc[0]
        f_data = subset[np.isclose(subset["avascular_thickness_um"], av)].sort_values("fluence_j_cm2")
        
        if not f_data.empty:
            ax.plot(f_data["fluence_j_cm2"], f_data["T_max_surface_c"],
                    'o-', color=fitz_colors.get(fitz, 'gray'), 
                    label=f"Type {fitz}", linewidth=2.5)
    
    ax.axhline(T_damage, color='red', linestyle=':', label='60°C')
    ax.set_xlabel("Fluence (J/cm²)")
    ax.set_ylabel("Peak Surface Temperature (°C)")
    ax.set_title("Fitzpatrick Comparison — τ=50 ms, ω=0.003 1/s")
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    filepath = os.path.join(output_dir, "fitzpatrick_comparison.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"    Saved: {filepath}")
    
    # --- Figure 5: 3D Heatmap (Fluence vs Pulse vs Tmax) ---
    print("\n  Generating heatmaps...")
    for fitz in df["fitzpatrick"].unique():
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["omega_b_1_s"] == 0.003)]
        
        if subset.empty:
            continue
        
        # Use first available avascular thickness
        av = subset["avascular_thickness_um"].iloc[0]
        subset = subset[np.isclose(subset["avascular_thickness_um"], av)]
        
        fluences = sorted(subset["fluence_j_cm2"].unique())
        pulses = sorted(subset["pulse_duration_ms"].unique())
        
        T_matrix = np.zeros((len(pulses), len(fluences)))
        for i, p in enumerate(pulses):
            for j, f in enumerate(fluences):
                match = subset[(subset["pulse_duration_ms"] == p) & 
                               (subset["fluence_j_cm2"] == f)]
                if not match.empty:
                    T_matrix[i, j] = match["T_max_surface_c"].values[0]
        
        fig, ax = plt.subplots(figsize=(10, 7))
        
        im = ax.imshow(T_matrix, aspect='auto', origin='lower', cmap='hot',
                       extent=[min(fluences), max(fluences), 
                               min(pulses), max(pulses)])
        
        # Safety contours
        F_grid, P_grid = np.meshgrid(fluences, pulses)
        cs = ax.contour(F_grid, P_grid, T_matrix, levels=[T_pain, T_damage], 
                        colors=['yellow', 'white'], linewidths=2)
        ax.clabel(cs, inline=True, fontsize=9, fmt={T_pain: '43°C', T_damage: '60°C'})
        
        ax.set_xlabel("Fluence (J/cm²)")
        ax.set_ylabel("Pulse Duration (ms)")
        ax.set_yscale('log')
        ax.set_title(f"Temperature Heatmap — Fitzpatrick {fitz}")
        plt.colorbar(im, ax=ax, label="Tmax (°C)")
        
        filepath = os.path.join(output_dir, f"heatmap_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")
    
    # --- Figure 6: Time Above 43°C vs Fluence (Thermal Dose) ---
    print("\n  Generating thermal dose plots...")
    for fitz in df["fitzpatrick"].unique():
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Fix: pulse=50ms, vary omega
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["pulse_duration_ms"] == 50)]
        
        if subset.empty or "time_above_43C_ms" not in subset.columns:
            plt.close(fig)
            continue
        
        colors = plt.cm.plasma(np.linspace(0, 0.9, len(sweep["omega_b_values"])))
        omega_labels = {0.0: "No perfusion", 0.0005: "Resting perfusion", 0.001: "Low perfusion", 
                        0.003: "Vasodilated perfusion", 0.005: "High perfusion"}
        
        for i, omega in enumerate(sweep["omega_b_values"]):
            o_data = subset[subset["omega_b_1_s"] == omega].sort_values("fluence_j_cm2")
            if not o_data.empty:
                label = omega_labels.get(omega, f"ω={omega}")
                ax.plot(o_data["fluence_j_cm2"], o_data["time_above_43C_ms"],
                        's-', color=colors[i], label=label, markersize=6)
        
        ax.set_xlabel("Fluence (J/cm²)")
        ax.set_ylabel("Time Above 43°C (ms)")
        ax.set_title(f"Thermal Dose Duration — Fitzpatrick {fitz}, τ=50 ms")
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(output_dir, f"thermal_dose_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")
    
    # --- Figure 7: Cooling Time vs Fluence ---
    print("\n  Generating cooling time plots...")
    for fitz in df["fitzpatrick"].unique():
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Fix: pulse=50ms, vary omega
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["pulse_duration_ms"] == 50)]
        
        if subset.empty or "cooling_time_5C_ms" not in subset.columns:
            plt.close(fig)
            continue
        
        colors = plt.cm.plasma(np.linspace(0, 0.9, len(sweep["omega_b_values"])))
        omega_labels = {0.0: "No perfusion", 0.0005: "Resting perfusion", 0.001: "Low perfusion", 
                        0.003: "Vasodilated perfusion", 0.005: "High perfusion"}
        
        for i, omega in enumerate(sweep["omega_b_values"]):
            o_data = subset[subset["omega_b_1_s"] == omega].sort_values("fluence_j_cm2")
            if not o_data.empty:
                label = omega_labels.get(omega, f"ω={omega}")
                ax.plot(o_data["fluence_j_cm2"], o_data["cooling_time_5C_ms"],
                        'd-', color=colors[i], label=label, markersize=6)
        
        ax.set_xlabel("Fluence (J/cm²)")
        ax.set_ylabel("Cooling Time (5°C drop) (ms)")
        ax.set_title(f"Cooling Rate — Fitzpatrick {fitz}, τ=50 ms")
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        filepath = os.path.join(output_dir, f"cooling_time_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")
    
    # --- Figure 8: Thermal Dose Heatmap (Fluence vs Pulse vs Time Above 43°C) ---
    print("\n  Generating thermal dose heatmaps...")
    for fitz in df["fitzpatrick"].unique():
        subset = df[(df["fitzpatrick"] == fitz) & 
                    (df["omega_b_1_s"] == 0.003)]
        
        if subset.empty or "time_above_43C_ms" not in subset.columns:
            continue
        
        # Use first available avascular thickness
        av = subset["avascular_thickness_um"].iloc[0]
        subset = subset[np.isclose(subset["avascular_thickness_um"], av)]
        
        fluences = sorted(subset["fluence_j_cm2"].unique())
        pulses = sorted(subset["pulse_duration_ms"].unique())
        
        dose_matrix = np.zeros((len(pulses), len(fluences)))
        for i, p in enumerate(pulses):
            for j, f in enumerate(fluences):
                match = subset[(subset["pulse_duration_ms"] == p) & 
                               (subset["fluence_j_cm2"] == f)]
                if not match.empty:
                    dose_matrix[i, j] = match["time_above_43C_ms"].values[0]
        
        fig, ax = plt.subplots(figsize=(10, 7))
        
        im = ax.imshow(dose_matrix, aspect='auto', origin='lower', cmap='YlOrRd',
                       extent=[min(fluences), max(fluences), 
                               min(pulses), max(pulses)])
        
        ax.set_xlabel("Fluence (J/cm²)")
        ax.set_ylabel("Pulse Duration (ms)")
        ax.set_yscale('log')
        ax.set_title(f"Thermal Dose Heatmap — Fitzpatrick {fitz}")
        plt.colorbar(im, ax=ax, label="Time Above 43°C (ms)")
        
        filepath = os.path.join(output_dir, f"thermal_dose_heatmap_fitz{fitz}.png")
        plt.savefig(filepath)
        plt.close(fig)
        print(f"    Saved: {filepath}")


if __name__ == "__main__":
    cfg = EXPERIMENT_CONFIG
    
    if cfg.get("enable_parameter_sweep", False):
        results = run_parameter_sweep()
    else:
        results = main()
