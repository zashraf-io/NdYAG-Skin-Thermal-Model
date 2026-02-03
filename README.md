# Laser-Skin Thermal Interaction Simulation

A comprehensive simulation framework for modeling laser-induced heating in human skin, combining Monte Carlo photon transport with the Pennes bioheat equation.

---

## ⚠️ Disclaimer

> **This code was developed by undergraduate students as part of a physics research competition under the Measurements and Calibration Laboratory, Faculty of Engineering, Cairo University.**
>
> **This work was NOT supervised by a professor and should be used for educational and research purposes only. The authors make no guarantees about the accuracy of the simulations for clinical or safety-critical applications.**

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Workflow](#workflow)
  - [Step 1: Monte Carlo Simulation](#step-1-monte-carlo-simulation)
  - [Step 2: Convert MCO to CSV](#step-2-convert-mco-to-csv)
  - [Step 3: Bioheat Simulation](#step-3-bioheat-simulation)
- [Configuration Reference](#configuration-reference)
- [Output Files](#output-files)
- [Physics Background](#physics-background)
- [Acknowledgments](#acknowledgments)

---

## Overview

This project simulates the thermal response of human skin to laser irradiation, specifically for Nd:YAG lasers at 1064 nm wavelength. The simulation pipeline consists of:

1. **Monte Carlo (MC) Photon Transport** — Simulates light propagation through layered skin tissue to determine the absorption profile A(z)
2. **Pennes Bioheat Equation Solver** — Computes the temperature distribution over time, accounting for thermal diffusion and blood perfusion

### Key Features

- Support for **Fitzpatrick skin types I-VI** with different melanin absorption
- **Avascular epidermis** modeling (no blood perfusion in top layer)
- **Parameter sweep mode** for systematic studies
- Figures generation for easy visualisation of the results
- Thermal dose metrics (time above x°C, indicating cooling time)

---

## Project Structure

```
NdYAG-Skin-Thermal-Model/
├── MC simulation/           # Monte Carlo photon transport
│   ├── mcml_run.py              # MC simulation entry point
│   ├── sample.mci           # Sample input file
│   ├── sample_fitz*.mco     # Output files for each Fitzpatrick type
│   └── mcml/                # Core MC library
│       ├── defs.py          # Data structures
│       ├── go.py            # Photon propagation logic
│       ├── photon.py        # Photon class
│       ├── proc.py          # Post-processing
│       └── rand.py          # Random number generation
│
├── A(z)_results/            # Processed absorption profiles (CSV)
│   └── absorption_fitz*_1064nm.csv
│
├── results/                 # Bioheat simulation outputs
│   └── parameter_sweep/     # Sweep mode outputs
│
├── mco2csv.py               # Convert MCO files to readable CSV
├── bioheat_study.py         # Main bioheat simulation script
└── README.md                # This file
```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Install Dependencies

```bash
pip install numpy pandas matplotlib numba tqdm
```

### Clone the Repository

```bash
git clone <repository-url>
cd NdYAG-Skin-Thermal-Model
```

---

## Quick Start

```bash
# 1. Run Monte Carlo simulation (if needed)
cd "MC simulation"
python mcml_run.py sample.mci

# 2. Convert MCO to CSV
cd ..
python mco2csv.py

# 3. Run bioheat study (default mode)
python bioheat_study.py
```

---

## Workflow

### Step 1: Monte Carlo Simulation

The Monte Carlo simulation computes the depth-dependent absorption profile A(z) for light penetrating the skin.

#### Input File Format (`.mci`)

Create or edit the input file `MC simulation/sample.mci`:

```
1.0                      # Version
6                        # Number of simulations

# Simulation 1: Fitzpatrick Type I
sample_fitz1.mco         # Output filename
1000000                  # Number of photons
0.01 0.01                # dz, dr grid spacing [cm]
500 100 10               # nz, nr, na grid dimensions
3                        # Number of layers

# Layer format: n, mua, mus, g, d
# n = refractive index
# mua = absorption coefficient [1/cm]
# mus = scattering coefficient [1/cm]
# g = anisotropy factor
# d = thickness [cm]

1.0                      # Ambient (above)
1.4  30   200  0.9  0.006   # Epidermis (Fitz I: low melanin)
1.4  0.5  150  0.8  0.2     # Dermis
1.0                      # Ambient (below)

# ... repeat for other Fitzpatrick types
```

#### Optical Parameters by Fitzpatrick Type

| Type | Melanin Level | Epidermis μa [1/cm] | Epidermis Thickness [μm] |
|------|---------------|---------------------|--------------------------|
| I    | Very low      | 30                  | 60                       |
| II   | Low           | 50                  | 70                       |
| III  | Medium        | 80                  | 80                       |
| IV   | High          | 120                 | 90                       |
| V    | Very high     | 180                 | 100                      |
| VI   | Highest       | 250                 | 110                      |

#### Run the Simulation

```bash
cd "MC simulation"
python main.py sample.mci
```

**Output:** `.mco` files are saved in the `MC simulation/` folder.

---

### Step 2: Convert MCO to CSV

The `.mco` files are in a legacy format that's hard to read. Use `mco2csv.py` to extract the absorption profile A(z) into a clean CSV format.

```bash
python mco2csv.py
```

This script:
1. Reads all `sample_fitz*.mco` files from `MC simulation/`
2. Extracts the 1D absorption profile A(z)
3. Normalizes the data (sum = 1)
4. Saves to `A(z)_results/absorption_fitz*_1064nm.csv`

#### Output CSV Format

```csv
depth_mm,absorption_norm
0.005,0.0234
0.015,0.0189
0.025,0.0156
...
```

- `depth_mm`: Center of each depth bin [mm]
- `absorption_norm`: Normalized absorption (fraction per bin)

---

### Step 3: Bioheat Simulation

The main simulation script `bioheat_study.py` solves the 1D Pennes bioheat equation to compute temperature rise from laser heating.

#### Running Modes

##### Mode 1: Standard Study (Default)

```python
# In bioheat_study.py, in the EXPERIMENT_CONFIG set:
"enable_parameter_sweep": False
```

```bash
python bioheat_study.py
```

**What it does:**
- Sweeps fluence for a range (default 1-100 J/cm²) for all 6 Fitzpatrick types
- Compares two perfusion cases:
  - `all_vascular`: Blood perfusion throughout
  - `with_avascular_layer`: Avascular epidermis + vascular dermis
- Fixed pulse duration (50 ms)

**Outputs:**
***it gives the following graphs + a csv file with the numerical data***
- Absorption profiles
- Temperature vs fluence
- Safe fluence by skin type
- Time evolution
- Depth profiles

##### Mode 2: Parameter Sweep

```python
# In bioheat_study.py, in EXPERIMENT_CONFIG set:
"enable_parameter_sweep": True
```

```bash
python bioheat_study.py
```

**What it does:**
- Comprehensive sweep over:
  - Pulse durations range: (default: [5, 10, 50, 100, 500]) ms
  - Perfusion rates range: (default: [0, 0.5, 1, 3, 5]) mHz
  - Avascular thicknesses range: (default: [0, 50, 80, 100, 150]) μm
  - Fluences range: (default: [5, 10, 15, 20, 25, 30]) J/cm²
  - All 6 Fitzpatrick types

**Outputs (in `results/parameter_sweep/`):**
***it gives the following graphs + a csv file with the results numerical data***
- Pulse duration effects
- Perfusion rate effects
- Epidermis thickness effects
- Cross-type comparison
- Fluence × Pulse heatmaps with safety contours
- Time above 43°C
- Cooling rate analysis
- Thermal dose heatmaps

---

## Configuration Reference in `EXPERIMENT_CONFIG` dict

### Laser Parameters

```python
"wavelength_nm": 1064,           # Nd:YAG wavelength
"pulse_duration_s": 0.05,        # Pulse duration [s]
"total_simulation_time_s": 1.0,  # Total simulation time [s]
```

### Fluence Sweep

```python
"fluence_range_j_cm2": {
    "start": 1.0,    # Minimum fluence [J/cm²]
    "stop": 100.0,   # Maximum fluence [J/cm²]
    "step": 2.0      # Step size [J/cm²]
}
```

### Thermal Properties

```python
"thermal": {
    "rho": 1050.0,   # Tissue density [kg/m³]
    "c": 3600.0,     # Specific heat [J/(kg·K)]
    "k": 0.37        # Thermal conductivity [W/(m·K)]
}
```

### Blood Perfusion

```python
"blood": {
    "omega_b": 0.003,   # Perfusion rate [1/s] (0.003 = vasodilated)
    "rho_b": 1050.0,    # Blood density [kg/m³]
    "c_b": 3600.0       # Blood specific heat [J/(kg·K)]
}
```

**Perfusion Rate Guidelines:**
| Condition | ω_b [1/s] | Time Constant τ = 1/ω_b |
|-----------|-----------|-------------------------|
| No perfusion | 0.0 | ∞ |
| Resting skin | 0.0005 | 2000 s |
| Normal | 0.001 | 1000 s |
| Vasodilated (heated) | 0.003 | 333 s |
| Maximum | 0.005-0.008 | 125-200 s |

### Safety Thresholds

```python
"safety_thresholds_c": {
    "pain": 43.0,     # Pain threshold [°C]
    "damage": 60.0    # Tissue damage threshold [°C]
}
```

### Parameter Sweep Ranges

```python
"sweep_ranges": {
    "pulse_durations_s": [0.005, 0.01, 0.05, 0.1, 0.5],
    "omega_b_values": [0.0, 0.0005, 0.001, 0.003, 0.005],
    "avascular_thicknesses_m": [0.0, 0.00005, 0.00008, 0.0001, 0.00015],
    "fluences_j_cm2": [5, 10, 15, 20, 25, 30],
    "total_simulation_time_s": 5.0
}
```

---

## Output Files

### CSV Data Files

| File | Description |
|------|-------------|
| `absorption_fitz*_1064nm.csv` | Normalized A(z) from Monte Carlo |
| `results_fitzpatrick_*.csv` | Tmax vs fluence for each skin type |
| `sweep_results.csv` | Full parameter sweep results |

### Sweep Results Columns

| Column | Unit | Description |
|--------|------|-------------|
| `fitzpatrick` | - | Skin type (I-VI) |
| `pulse_duration_ms` | ms | Laser pulse duration |
| `fluence_j_cm2` | J/cm² | Radiant exposure |
| `omega_b_1_s` | 1/s | Blood perfusion rate |
| `avascular_thickness_um` | μm | Epidermis thickness |
| `T_max_surface_c` | °C | Peak surface temperature |
| `T_max_overall_c` | °C | Peak temperature at any depth |
| `depth_of_T_max_um` | μm | Depth of maximum temperature |
| `time_above_43C_ms` | ms | Duration above pain threshold |
| `cooling_time_5C_ms` | ms | Time to cool 5°C from peak |

---

## Physics Background

### Monte Carlo Photon Transport

The MC simulation tracks individual photons as they propagate through the tissue, undergoing:
- **Absorption** (Beer-Lambert law, μa)
- **Scattering** (Henyey-Greenstein phase function, μs, g)
- **Reflection/Refraction** at layer boundaries (Fresnel equations)

### Pennes Bioheat Equation

The temperature T(z,t) is governed by:

$$
\rho c \frac{\partial T}{\partial t} = k \nabla^2 T - \omega_b \rho_b c_b (T - T_a) + Q(z,t)
$$

Where:
- First term: Heat diffusion
- Second term: Blood perfusion cooling
- Third term: Laser heat source

### Thermal Confinement

When the pulse duration τ_p is shorter than the thermal relaxation time τ_th:

$$
\tau_{th} = \frac{d^2}{\alpha} \approx 10 \text{ ms for } d = 100 \text{ μm}
$$

Heat doesn't have time to diffuse during the pulse, leading to:
- Higher peak temperatures
- More localized heating
- Potential for selective damage

---

## Acknowledgments

### Monte Carlo Simulation

The Monte Carlo photon transport code in this repository is based on:

> **[MCML-py: Python Implementation of MCML]**
> 
> Original repository: [MCML-py](https://github.com/kwsp/mcml-py)
>
> Based on the original MCML (Monte Carlo Multi-Layered) by Wang, Jacques, and Zheng (1995).


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or issues, please open an issue on GitHub or contact the development team.

Ziad Ashraf (dev. and team member): ziad.abd-elawad06@eng-st.cu.edu.eg

**Biomedical department, Faculty of Engineering, Cairo University**  
Measurements and Calibration Laboratory  
Physics Research Competition 2026
