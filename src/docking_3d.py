import os
import subprocess
import urllib.request
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy
from vina import Vina

RDLogger.DisableLog("rdApp.*")

PDB_ID = "7ALV"
REF_LIGAND_RESNAME = "RM5"
#Co-crystallized NLRP3 inhibitor NP3-146 (RM5 in PDB 7ALV)
REF_LIGAND_SMILES = "CC(C)c1cc(Cl)cc(C(C)C)c1NC(=O)NS(=O)(=O)c1cc(C(C)(C)O)co1"

WORK_DIR = "data/docking"
POSES_DIR = os.path.join(WORK_DIR, "poses")
os.makedirs(POSES_DIR, exist_ok=True)
os.makedirs("figures", exist_ok=True)

def download_pdb(pdb_id: str, out_path: str):
    if not os.path.exists(out_path):
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, out_path)

def prepare_receptor_and_box(pdb_path: str, lig_resname: str) -> tuple[str, list[float]]:
    """Extracts Chain A protein atoms, computes binding box center from co-crystallized ligand,
    and converts receptor to PDBQT via Open Babel."""
    clean_pdb = os.path.join(WORK_DIR, f"{PDB_ID}_receptor_clean.pdb")
    receptor_pdbqt = os.path.join(WORK_DIR, f"{PDB_ID}_receptor.pdbqt")

    lig_coords = []
    with open(pdb_path, "r") as fin, open(clean_pdb, "w") as fout:
        for line in fin:
            if line.startswith("ATOM") and line[21] == "A":
                #Skip alternate conformations other than ' ' or 'A'
                if line[16] in (" ", "A"):
                    fout.write(line)
            elif line.startswith("HETATM") and line[21] == "A" and line[17:20].strip() == lig_resname:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                lig_coords.append([x, y, z])

    if not lig_coords:
        raise RuntimeError(f"Could not find ligand '{lig_resname}' in {pdb_path}.")

    center = np.mean(lig_coords, axis=0).tolist()
    print(f"Binding pocket center ({lig_resname}): [{center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f}]")

    if not os.path.exists(receptor_pdbqt):
        cmd = ["obabel", clean_pdb, "-O", receptor_pdbqt, "-xr", "-p", "7.4"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Prepared receptor PDBQT: {receptor_pdbqt}")

    return receptor_pdbqt, center

def smiles_to_pdbqt(smiles: str, seed: int = 42) -> tuple[str, int]:
    """Generates a 3D MMFF94-minimized conformer and returns (pdbqt_string, n_heavy_atoms)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    n_heavy = mol.GetNumHeavyAtoms()

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True)
    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)

    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(mol_h)
    pdbqt_string, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT error: {err_msg}")

    return pdbqt_string, n_heavy

def dock_ligand(
    vina_engine: Vina,
    name: str,
    group: str,
    smiles: str,
    exhaustiveness: int = 8,
    save_pose: bool = False,
) -> dict:
    pdbqt_str, n_heavy = smiles_to_pdbqt(smiles)
    vina_engine.set_ligand_from_string(pdbqt_str)
    vina_engine.dock(exhaustiveness=exhaustiveness, n_poses=5)
    energies = vina_engine.energies(n_poses=5)
    best_affinity = float(energies[0][0])  # kcal/mol (more negative = stronger)
    ligand_efficiency = -best_affinity / max(n_heavy, 1)

    if save_pose:
        pose_path = os.path.join(POSES_DIR, f"{name}.pdbqt")
        vina_engine.write_poses(pose_path, n_poses=1, overwrite=True)

    return {
        "name": name,
        "group": group,
        "smiles": smiles,
        "n_heavy_atoms": n_heavy,
        "affinity_kcal_mol": round(best_affinity, 3),
        "ligand_efficiency": round(ligand_efficiency, 3),
    }

def plot_docking_results(df: pd.DataFrame):
    """Figure 6: Side-by-side comparison of Binding Affinity (Delta G) and Ligand Efficiency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    groups = ["Prior (Control)", "Top 10 Candidates"]
    colors = ["#8DA0CB", "#1B9E77"]
    ref_row = df[df["group"] == "Reference (RM5)"].iloc[0]

    #Panel 1: Raw Binding Affinity (Delta G)
    data_aff = [df.loc[df["group"] == g, "affinity_kcal_mol"].values for g in groups]
    bp1 = ax1.boxplot(
        data_aff,
        positions=[1, 2],
        widths=0.45,
        patch_artist=True,
        medianprops={"color": "#222222", "linewidth": 1.8},
    )
    for patch, c in zip(bp1["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    for i, vals in enumerate(data_aff, start=1):
        jitter = np.random.default_rng(42).normal(0, 0.04, size=len(vals))
        ax1.scatter(np.full_like(vals, i) + jitter, vals, color="#222222", s=28, alpha=0.8, zorder=4)

    ax1.axhline(
        ref_row["affinity_kcal_mol"],
        color="#E41A1C",
        linestyle="--",
        lw=1.6,
        label=f"Co-crystallized RM5 ({ref_row['affinity_kcal_mol']:.2f} kcal/mol)",
    )
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Vina Binding Affinity ΔG (kcal/mol) — lower is better")
    ax1.set_title("3D Docking Affinity (PDB: 7ALV)", fontweight="bold")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(alpha=0.25)

    #Panel 2: Ligand Efficiency (LE = -Delta G / N_heavy)
    data_le = [df.loc[df["group"] == g, "ligand_efficiency"].values for g in groups]
    bp2 = ax2.boxplot(
        data_le,
        positions=[1, 2],
        widths=0.45,
        patch_artist=True,
        medianprops={"color": "#222222", "linewidth": 1.8},
    )
    for patch, c in zip(bp2["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    for i, vals in enumerate(data_le, start=1):
        jitter = np.random.default_rng(42).normal(0, 0.04, size=len(vals))
        ax2.scatter(np.full_like(vals, i) + jitter, vals, color="#222222", s=28, alpha=0.8, zorder=4)

    ax2.axhline(
        ref_row["ligand_efficiency"],
        color="#E41A1C",
        linestyle="--",
        lw=1.6,
        label=f"Co-crystallized RM5 (LE = {ref_row['ligand_efficiency']:.2f})",
    )
    ax2.axhline(0.30, color="#555555", linestyle=":", lw=1.2, label="Fragment Hit Threshold (LE >= 0.30)")
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Ligand Efficiency (-ΔG / Heavy Atoms) — higher is better")
    ax2.set_title("Size-Normalized Ligand Efficiency", fontweight="bold")
    ax2.legend(loc="best", fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("Independent 3D Docking Validation on Human NLRP3 NACHT Domain (PDB: 7ALV)", fontsize=12, fontweight="bold")
    plt.tight_layout()

    out_path = "figures/fig6_docking_3d.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

def main():
    pdb_path = os.path.join(WORK_DIR, f"{PDB_ID}.pdb")
    download_pdb(PDB_ID, pdb_path)
    receptor_pdbqt, center = prepare_receptor_and_box(pdb_path, REF_LIGAND_RESNAME)

    # Initialize Vina once and precompute affinity maps for the 22x22x22 A pocket
    v = Vina(sf_name="vina", cpu=0, seed=42, verbosity=0)
    v.set_receptor(receptor_pdbqt)
    v.compute_vina_maps(center=center, box_size=[22, 22, 22])

    df_top10 = pd.read_csv("data/top10_candidates.csv")
    df_comp = pd.read_csv("data/generated_comparison.csv")
    prior_sample = df_comp[df_comp["model"] == "prior"].sample(n=10, random_state=42)

    results = []

    print("\nDocking co-crystallized reference ligand (RM5 / NP3-146)...")
    res_ref = dock_ligand(v, "ref_RM5", "Reference (RM5)", REF_LIGAND_SMILES, save_pose=True)
    results.append(res_ref)
    print(f"  RM5          | Heavy: {res_ref['n_heavy_atoms']:2d} | ΔG: {res_ref['affinity_kcal_mol']:6.2f} kcal/mol | LE: {res_ref['ligand_efficiency']:.3f}")

    print("\nDocking Top 10 novel candidates...")
    for i, row in df_top10.iterrows():
        res = dock_ligand(v, f"candidate_{i+1}", "Top 10 Candidates", row["smiles"], save_pose=True)
        results.append(res)
        print(f"  Candidate #{i+1:<2d} | Heavy: {res['n_heavy_atoms']:2d} | ΔG: {res['affinity_kcal_mol']:6.2f} kcal/mol | LE: {res['ligand_efficiency']:.3f}")

    print("\nDocking 10 random Prior molecules (negative control)...")
    for j, (_, row) in enumerate(prior_sample.iterrows(), start=1):
        res = dock_ligand(v, f"prior_{j}", "Prior (Control)", row["smiles"], save_pose=False)
        results.append(res)
        print(f"  Prior #{j:<2d}     | Heavy: {res['n_heavy_atoms']:2d} | ΔG: {res['affinity_kcal_mol']:6.2f} kcal/mol | LE: {res['ligand_efficiency']:.3f}")

    df_res = pd.DataFrame(results)
    out_csv = "data/docking_results.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n=== DOCKING SUMMARY ===")
    summary = df_res.groupby("group")[["n_heavy_atoms", "affinity_kcal_mol", "ligand_efficiency"]].mean()
    print(summary.round(3))

    plot_docking_results(df_res)
    print(f"\nSaved docking CSV   : {out_csv}")
    print(f"Saved 3D poses dir  : {POSES_DIR}/")


if __name__ == "__main__":
    main()