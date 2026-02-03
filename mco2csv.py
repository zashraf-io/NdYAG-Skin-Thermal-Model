# this code extracts the needed data from mco files and saves it as csv files
# the needded data are depth - Absorption relation
import numpy as np
import pandas as pd


def load_mco(fname: str) -> dict:
    """Parse an MCML .mco output file and return relevant arrays."""
    with open(fname, "r") as f:
        lines = f.read().splitlines()
    
    result = {}
    i = 0
    nz = nr = 0
    dz = 0.0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # Parse dz, dr
        if "# dz, dr [cm]" in line:
            parts = line.split("#")[0].split()
            dz = float(parts[0])
        
        # Parse grid dimensions
        if "# No. of dz, dr, da." in line:
            parts = line.split("#")[0].split()
            nz, nr = int(parts[0]), int(parts[1])
        
        # Parse A_z section (absorption vs depth)
        if line.startswith("A_z"):
            i += 1
            a_z = []
            for _ in range(nz):
                a_z.append(float(lines[i].strip()))
                i += 1
            result["A_z"] = np.array(a_z)
            continue
        
        i += 1
    
    # Create z array (depth coordinates - center of each bin)
    result["z"] = np.arange(nz) * dz + dz / 2
    
    return result

# Load Monte Carlo output
for i in range(1, 7):
    mco = load_mco(f"MC simulation/sample_fitz{i}.mco")

    A_z = mco["A_z"]        # absorption vs depth
    z = mco["z"]            # depth in cm

    # Normalize so sum = 1 (fraction of total absorbed energy per bin)
    A_z_norm = A_z / A_z.sum()

    # Convert depth to mm
    z_mm = z * 10.0

    # Save clean CSV
    df = pd.DataFrame({
        "depth_mm": z_mm,
        "absorption_norm": A_z_norm
    })
    df.to_csv(f"A(z)_results/absorption_fitz{i}_1064nm.csv", index=False)
    print(f"Saved absorption_fitz{i}_1064nm.csv")
