import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdFingerprintGenerator
from sklearn.decomposition import PCA

RDLogger.DisableLog("rdApp.*")

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)

def plot_rl_ablation():
    """Figure 1: RL learning curves (Naive vs Constrained over 800 steps)."""
    df_naive = pd.read_csv("data/rl_history_naive.csv")
    df_const = pd.read_csv("data/rl_history_constrained.csv")

    metrics = [
        ("nlrp3", "NLRP3 Activity Score", (0.0, 1.05)),
        ("bbb", "BBB Permeability Score", (0.65, 1.02)),
        ("cns_mpo", "Pfizer CNS MPO Score", (0.60, 0.95)),
        ("qed", "Drug-likeness (QED)", (0.48, 0.90)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    window = 20

    for ax, (col, title, ylim) in zip(axes.flat, metrics):
        # Raw curves (translucent)
        ax.plot(df_naive["step"], df_naive[col], color="#D95F02", alpha=0.20, lw=1.0)
        ax.plot(df_const["step"], df_const[col], color="#1B9E77", alpha=0.20, lw=1.0)

        # Rolling average (bold)
        ax.plot(
            df_naive["step"],
            df_naive[col].rolling(window, min_periods=1).mean(),
            color="#D95F02",
            lw=2.2,
            label="Naive RL (NLRP3 + BBB only)",
        )
        ax.plot(
            df_const["step"],
            df_const[col].rolling(window, min_periods=1).mean(),
            color="#1B9E77",
            lw=2.2,
            label="Constrained RL (MPO + Diversity Filter)",
        )

        ax.set_title(title, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_ylabel("Batch Mean")

    for ax in axes[1]:
        ax.set_xlabel("RL Step")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("REINVENT Ablation Study: Naive vs Constrained RL (800 Steps)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(OUT_DIR, "fig1_rl_ablation.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_property_distributions():
    """Figure 2: Property distributions across Prior, Naive, and Constrained."""
    df = pd.read_csv("data/generated_comparison.csv")
    order = ["prior", "agent_naive", "agent_constrained"]
    display_labels = ["Prior\n(ZINC250k)", "Agent\nNaive", "Agent\nConstrained"]
    colors = ["#8DA0CB", "#FC8D62", "#66C2A5"]

    panels = [
        ("nlrp3", "NLRP3 Activity", 0.70, ">="),
        ("bbb", "BBB Permeability", 0.80, ">="),
        ("cns_mpo", "CNS MPO", None, None),
        ("qed", "QED", 0.60, ">="),
        ("sa_raw", "SA Score (lower is better)", 4.0, "<="),
        ("herg", "hERG Risk (lower is better)", 0.50, "<"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    for ax, (col, title, thresh, op) in zip(axes.flat, panels):
        data = [df.loc[df["model"] == m, col].dropna().values for m in order]
        bp = ax.boxplot(
            data,
            positions=[1, 2, 3],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.8},
        )
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.80)

        if thresh is not None:
            ax.axhline(thresh, color="#C0392B", linestyle="--", lw=1.2, label=f"Threshold ({op} {thresh})")
            ax.legend(loc="best", fontsize=8, frameon=True)

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(display_labels)
        ax.set_title(title, fontweight="bold")

    fig.suptitle("Generated Chemical Distributions: Prior vs Naive RL vs Constrained RL", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, "fig2_property_distributions.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def _smiles_to_fp_matrix(smiles_list: list[str], mfpgen) -> np.ndarray:
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fps.append(mfpgen.GetFingerprintAsNumPy(mol))
    return np.asarray(fps, dtype=np.float32)

def plot_chemical_space_and_funnel():
    """Figure 3: Morgan FP PCA chemical space + ADMET/Safety filtering funnel."""
    df_gen = pd.read_csv("data/generated_comparison.csv")
    df_chembl = pd.read_csv("data/nlrp3_ic50_curated.csv")
    df_top10 = pd.read_csv("data/top10_candidates.csv")
    df_funnel = pd.read_csv("data/funnel_summary.csv")

    rng = np.random.default_rng(42)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    prior_smis = df_gen.loc[df_gen["model"] == "prior", "smiles"].tolist()
    const_smis = df_gen.loc[df_gen["model"] == "agent_constrained", "smiles"].tolist()
    chembl_smis = df_chembl["clean_smiles"].dropna().astype(str).tolist()
    top10_smis = df_top10["smiles"].tolist()

    # Subsample for clean PCA visualization
    if len(const_smis) > 1000:
        idx = rng.choice(len(const_smis), size=1000, replace=False)
        const_smis = [const_smis[i] for i in idx]
    if len(chembl_smis) > 1000:
        idx = rng.choice(len(chembl_smis), size=1000, replace=False)
        chembl_smis = [chembl_smis[i] for i in idx]

    X_prior = _smiles_to_fp_matrix(prior_smis, mfpgen)
    X_chembl = _smiles_to_fp_matrix(chembl_smis, mfpgen)
    X_const = _smiles_to_fp_matrix(const_smis, mfpgen)
    X_top10 = _smiles_to_fp_matrix(top10_smis, mfpgen)

    pca = PCA(n_components=2, random_state=42)
    pca.fit(np.vstack([X_prior, X_chembl, X_const]))

    Z_prior = pca.transform(X_prior)
    Z_chembl = pca.transform(X_chembl)
    Z_const = pca.transform(X_const)
    Z_top10 = pca.transform(X_top10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Chemical space PCA
    ax1.scatter(Z_prior[:, 0], Z_prior[:, 1], s=14, alpha=0.30, color="#B0B0B0", label="Prior (ZINC250k)")
    ax1.scatter(Z_chembl[:, 0], Z_chembl[:, 1], s=18, alpha=0.45, color="#377EB8", label="Known ChEMBL NLRP3")
    ax1.scatter(Z_const[:, 0], Z_const[:, 1], s=16, alpha=0.40, color="#1B9E77", label="Agent Constrained")
    ax1.scatter(
        Z_top10[:, 0],
        Z_top10[:, 1],
        s=150,
        marker="*",
        color="#E41A1C",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
        label="Top 10 Novel Candidates",
    )

    var1, var2 = pca.explained_variance_ratio_ * 100
    ax1.set_xlabel(f"PC1 ({var1:.1f}% variance)")
    ax1.set_ylabel(f"PC2 ({var2:.1f}% variance)")
    ax1.set_title("Chemical Space (PCA on 2048-bit Morgan Fingerprints)", fontweight="bold")
    ax1.legend(loc="best", frameon=True, fontsize=9)

    # Right: ADMET/Safety Funnel (log scale for visibility of final stages)
    short_labels = [
        "1. Generated (raw)",
        "2. Valid SMILES",
        "3. Unique canonical",
        "4. Target & CNS filters",
        "5. + Solubility (logS>=-4)",
        "6. + CYP3A4 & P-gp (<0.5)",
        "7. + hERG, DILI, AMES (<0.5)",
        "8. + Novel vs ChEMBL",
        "9. Unique Murcko Scaffolds",
    ]
    counts = df_funnel["count"].values
    pcts = df_funnel["pct_of_generated"].values
    y_pos = np.arange(len(counts))[::-1]
    bar_colors = plt.cm.viridis(np.linspace(0.20, 0.85, len(counts)))

    ax2.barh(y_pos, counts, color=bar_colors, edgecolor="#333333", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=9)
    ax2.set_xlim(1, max(counts) * 5.5)
    ax2.set_xlabel("Molecule Count (log scale)")
    ax2.set_title("ADMET & Safety Filtering Funnel (agent_constrained)", fontweight="bold")

    for y, c, p in zip(y_pos, counts, pcts):
        ax2.text(c * 1.15, y, f"{int(c):,} ({p:.1f}%)", va="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig3_chemical_space_and_funnel.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_top10_grid():
    """Figure 4: 2D molecular structure grid of the Top 10 novel candidates."""
    df_top10 = pd.read_csv("data/top10_candidates.csv")
    mols = []
    legends = []

    for i, row in df_top10.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue
        mols.append(mol)
        leg = (
            f"#{i+1} | NLRP3:{row['nlrp3']:.2f} | BBB:{row['bbb']:.2f}\n"
            f"MPO:{row['cns_mpo']:.2f} | QED:{row['qed']:.2f} | SA:{row['sa_raw']:.2f}\n"
            f"hERG:{row['herg']:.2f} | DILI:{row['dili']:.2f} | Sim:{row['max_tanimoto_chembl']:.2f}"
        )
        legends.append(leg)

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=5,
        subImgSize=(380, 320),
        legends=legends,
        useSVG=False,
    )

    out_path = os.path.join(OUT_DIR, "fig4_top10_molecules.png")
    if isinstance(img, bytes):
        with open(out_path, "wb") as f:
            f.write(img)
    else:
        img.save(out_path)
    print(f"Saved {out_path}")


def main():
    print("Generating figures...")
    plot_rl_ablation()
    plot_property_distributions()
    plot_chemical_space_and_funnel()
    plot_top10_grid()
    print(f"\nAll 4 figures saved in '{OUT_DIR}/'.")


if __name__ == "__main__":
    main()