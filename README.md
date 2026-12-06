# *De Novo* Design of CNS-Penetrant NLRP3 Inhibitors via Reinforcement Learning

This project implements an end-to-end generative chemistry pipeline for the *de novo* design of blood-brain barrier (BBB) penetrant **NLRP3** inflammasome inhibitors. The workflow combines a SMILES-based autoregressive language model optimized via reinforcement learning (REINVENT architecture), a multi-stage ADMET and toxicity filtering funnel, a medicinal chemistry structural audit, and an independent 3D molecular docking validation.

## 1. Scientific Context and Motivation

The NLRP3 inflammasome is an intracellular multiprotein complex responsible for caspase-1 activation and the maturation of pro-inflammatory cytokines $\text{IL-1}\beta$ and IL-18. Chronic microglial NLRP3 activation is a key driver of neuroinflammation in neurodegenerative disorders such as Alzheimer's and Parkinson's diseases.

First-generation NLRP3 inhibitors based on diarylsulfonylurea scaffolds (such as MCC950) demonstrated strong preclinical potency but faced two major translational hurdles: limited central nervous system (CNS) penetration and drug-induced liver injury (DILI) signals in clinical trials. Current medicinal chemistry efforts therefore focus on non-sulfonylurea scaffolds optimized simultaneously for NACHT-domain potency, CNS exposure, and safety.

The objective of this work is to evaluate how a constrained multi-objective reinforcement learning agent can discover novel, synthetically accessible CNS-like chemical series, while explicitly assessing the limitations of 2D ligand-based optimization through independent 3D structural validation.

## 2. Pipeline Architecture and Models

The workflow is organized into four sequential stages, from chemical language modeling to 3D structural prioritization.

### Generative Prior and Reinforcement Learning Agents

The base generator is a recurrent autoregressive language model pretrained on SMILES strings from **ZINC250k** (`checkpoints/prior.pt`), learning valid chemical syntax and drug-like distributions without target bias.

Starting from this Prior, two agents are fine-tuned over **800 RL steps** using the **REINVENT** formulation, which minimizes the squared error between the agent log-likelihood and the Prior log-likelihood augmented by the reward term $\sigma R(x)$. The `naive` agent optimizes a simple arithmetic mean of predicted NLRP3 activity and BBB permeability. The `constrained` agent optimizes a geometric mean combining five objectives (NLRP3 activity, BBB permeability, **Pfizer CNS MPO**, **QED**, and **SA Score**), coupled with a diversity filter that zeroes out the reward for any Bemis-Murcko scaffold generated more than 25 times.

### Predictive Oracles and ADMET Filters

NLRP3 activity is estimated using a classifier trained on curated experimental $IC_{50}$ data from **ChEMBL** (`data/nlrp3_ic50_curated.csv`) represented by 2048-bit Morgan fingerprints (radius 2). BBB permeability is predicted by a hybrid **GINE Graph Neural Network** (`src/bbb_oracle.py`, combining 3-layer graph convolutions with 8 standardized physicochemical descriptors) trained on TDC `BBB_Martins` from the companion repository [simonhuang1909/bbb-permeability-gnn](https://github.com/simonhuang1909/bbb-permeability-gnn). CNS MPO, QED, and SA Score are computed deterministically with RDKit.

Downstream of generation, six independent models trained on **TDC** (*Therapeutics Data Commons*, `checkpoints/admet_oracles.joblib`) combine Morgan fingerprints with eight physicochemical descriptors to evaluate aqueous solubility (`Solubility_AqSolDB`), metabolism (`CYP3A4_Veith`), efflux (`Pgp_Broccatelli`), cardiotoxicity (`hERG`), hepatotoxicity (`DILI`), and mutagenicity (`AMES`).

## 3. Results

### RL Ablation Study: Reward Hacking in the Naive Agent

Comparing the 800-step learning trajectories demonstrates the necessity of physicochemical and diversity constraints. Between steps 500 and 700, the `naive` agent maximizes the two target scores (`NLRP3` up to 0.901 and `BBB` up to 0.988) at the expense of medicinal chemistry quality: QED collapses from 0.721 to 0.532 and CNS MPO drops from 0.825 to 0.678. In contrast, the `constrained` agent improves steadily across all objectives, finishing with a higher NLRP3 score (0.838) while simultaneously raising CNS MPO to 0.894 and QED to 0.827.

![RL Ablation Study](figures/fig1_rl_ablation.png)

| Model / Step | NLRP3 | BBB | CNS MPO | QED | SA (reward) | Validity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prior (Step 1) | 0.142 | 0.810 | 0.825 | 0.721 | 0.901 | 96.9% |
| Agent Naive (Step 700, drift peak) | 0.865 | 0.983 | 0.678 | 0.532 | 0.953 | 100.0% |
| Agent Naive (Step 800) | 0.787 | 0.974 | 0.788 | 0.657 | 0.935 | 98.4% |
| Agent Constrained (Step 800) | **0.838** | **0.951** | **0.894** | **0.827** | **0.967** | **98.4%** |

Large-scale post-training sampling (1,000 molecules for `prior` and `agent_naive`; 10,000 molecules for `agent_constrained`) confirms this distribution shift. The constrained agent outperforms the naive baseline on mean NLRP3 activity (0.769 vs. 0.758), CNS MPO (0.877 vs. 0.776), and QED (0.811 vs. 0.661), whereas the Prior alone produces zero molecules passing the full pipeline (0.0%).

![Property Distributions](figures/fig2_property_distributions.png)

### ADMET Funnel, Chemical Space, and the hERG Bottleneck

Out of 10,000 raw SMILES sampled from `agent_constrained`, 9,786 are syntactically valid (97.9%) and 7,440 represent unique canonical structures (74.4%). Nearly half of the pool (4,621 molecules) satisfies the target and CNS criteria (`NLRP3 >= 0.70`, `BBB >= 0.80`, `QED >= 0.60`, `SA <= 4.0`), and 2,401 molecules (24.0%) remain after filtering on aqueous solubility ($\log S \ge -4.0$), CYP3A4, and P-gp ($< 0.50$).

| Funnel Stage (`agent_constrained`) | Count | % Generated |
| :--- | :---: | :---: |
| 1. Generated (raw) | 10,000 | 100.0% |
| 2. Valid SMILES | 9,786 | 97.9% |
| 3. Unique canonical SMILES | 7,440 | 74.4% |
| 4. Target & CNS (NLRP3, BBB, QED, SA) | 4,621 | 46.2% |
| 5. + Aqueous Solubility ($\log S \ge -4.0$) | 2,618 | 26.2% |
| 6. + Metabolism & Efflux (CYP3A4, P-gp $< 0.5$) | 2,401 | 24.0% |
| 7. + Safety / Toxicity (hERG, DILI, AMES $< 0.5$) | 29 | 0.3% |
| 8. + Structural Novelty (Max Tanimoto $< 1.0$) | 29 | 0.3% |
| 9. Unique Bemis-Murcko Scaffolds | 24 | 0.2% |

Toxicity filtering is the dominant bottleneck, reducing the pool from 2,401 to 29 candidates. Endpoint-level diagnostics on the 2,401 pre-filtered compounds identify **hERG** cardiotoxicity as the primary attrition driver: only 160 molecules fall below the 0.50 threshold (mean probability 0.656), compared to 589 for DILI (mean 0.557) and 2,036 for AMES (mean 0.436). This reflects both the class imbalance of the TDC `hERG` dataset and a well-known CNS medicinal chemistry trade-off, as basic amines and nitrogen heterocycles that favor BBB permeability also tend to interact with the hERG potassium channel.

PCA projection of 2048-bit Morgan fingerprints confirms that `agent_constrained` and the final Top 10 candidates (one representative per unique Bemis-Murcko scaffold) explore a distinct region of chemical space relative to known ChEMBL inhibitors, with maximum Tanimoto similarities ranging from 0.253 to 0.404.

![Chemical Space and ADMET Funnel](figures/fig3_chemical_space_and_funnel.png)

The 10 selected candidates exhibit consistent physicochemical profiles, low synthetic accessibility scores (2.74 to 3.13 for nine out of ten molecules), and high $sp^3$ carbon fractions.

![Top 10 Novel Candidates](figures/fig4_top10_molecules.png)

### Medicinal Chemistry Audit and ChEMBL Nearest Neighbors

An independent structural audit using RDKit **PAINS** and **Brenk** catalogs (`src/medchem_audit.py`) was applied to the Top 10 to flag reactive or assay-interfering substructures. All 10 candidates pass PAINS with zero alerts, and 9 out of 10 pass Brenk. Only Candidate #9 triggers a Brenk warning (`cyanate_/aminonitrile_/thiocyanate`) due to its *N*-cyano / $\alpha$-aminonitrile motif and should be deprioritized prior to synthesis.

| Rank | MW (Da) | LogP | TPSA ($\text{\AA}^2$) | $F_{sp^3}$ | PAINS | Brenk | NN Tanimoto | ChEMBL NN $pIC_{50}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 248.4 | 2.38 | 41.0 | 0.71 | PASS | PASS | 0.358 | 8.20 |
| 2 | 218.3 | 1.13 | 70.8 | 0.55 | PASS | PASS | 0.390 | 6.57 |
| 3 | 232.3 | 1.52 | 70.8 | 0.58 | PASS | PASS | 0.308 | 6.57 |
| 4 | 226.7 | 2.63 | 34.1 | 0.55 | PASS | PASS | 0.404 | 6.57 |
| 5 | 228.2 | 2.34 | 34.2 | 0.55 | PASS | PASS | 0.333 | 6.57 |
| 6 | 246.3 | 1.91 | 70.8 | 0.62 | PASS | PASS | 0.267 | 6.72 |
| 7 | 249.3 | 2.46 | 57.9 | 0.54 | PASS | PASS | 0.267 | 6.72 |
| 8 | 236.4 | 2.01 | 33.1 | 0.77 | PASS | PASS | 0.349 | 8.55 |
| 9 | 243.3 | 1.59 | 68.6 | 0.62 | PASS | WARN (1) | 0.253 | 8.50 |
| 10 | 208.3 | 1.16 | 59.9 | 0.70 | PASS | PASS | 0.362 | 6.57 |

Nearest-neighbor analysis against the curated ChEMBL dataset shows that every candidate maps to an experimentally potent NLRP3 inhibitor (mean $pIC_{50} = 7.15$, up to 8.55). Candidate #1 in particular recovers the *aminopyridazine–3-aminopiperidine* core found in modern non-sulfonylurea series. However, the mean molecular weight of the Top 10 remains low (**233.7 Da**, compared to 312–422 Da for their ChEMBL neighbors). Because the 2D oracle assigns high scores as soon as the central pharmacophore is present, the RL agent pruned bulky lipophilic substituents to maximize QED, CNS MPO, and SA Score. The resulting compounds are therefore clean **fragment-like hits** rather than full lead-sized drugs.

![Medicinal Chemistry Audit and Nearest Neighbors](figures/fig5_medchem_audit_nn.png)

### Independent 3D Molecular Docking Validation

To evaluate these fragments outside the 2D oracle domain, the Top 10 candidates were docked with **AutoDock Vina** into the allosteric NACHT-domain pocket of human NLRP3 (crystal structure **PDB `7ALV`**, Chain A), benchmarked against the co-crystallized inhibitor **RM5 (NP3-146)** as a positive control and 10 random molecules from the Prior as a negative control.

| Group | Mean Heavy Atoms | Binding Affinity $\Delta G$ (kcal/mol) | Ligand Efficiency (LE) |
| :--- | :---: | :---: | :---: |
| Co-crystallized Reference (`RM5`) | 29.0 | -9.101 | 0.314 |
| Negative Control (`Prior`, $n=10$) | 20.8 | -7.211 | 0.356 |
| Top 10 Candidates (`agent_constrained`) | 16.8 | -6.662 | **0.397** |

All 10 candidates fit cleanly into the allosteric pocket without steric clashes, achieving binding energies between -6.07 and -7.08 kcal/mol and uniform Ligand Efficiency ($\text{LE} = -\Delta G / N_{\text{heavy}}$) between 0.357 and 0.420, well above the standard 0.30 threshold used in Fragment-Based Drug Discovery.

A rigorous interpretation requires acknowledging the size bias in both metrics: the stronger raw $\Delta G$ of the Prior is driven by its larger average molecular size (20.8 vs. 16.8 heavy atoms), while the LE advantage of the Top 10 narrows when compared specifically against Prior molecules of matched size (15 heavy atoms, LE around 0.41). This independent 3D benchmark highlights the inherent limitation of a purely 2D ligand-based oracle, which constrains neither molecular volume nor 3D pocket complementarity.

![3D Docking Validation](figures/fig6_docking_3d.png)

## 4. Limitations and Future Directions

This pipeline operates effectively as an upstream hit-generation and prioritization engine, while pointing to clear next steps before transitioning toward *in vitro* testing.

Algorithmically, incorporating a direct `hERG` penalty into the RL reward function would prevent the 98% attrition observed at the final toxicity stage. Structurally, the natural follow-up is a dedicated **structure-based fragment growing** project: taking the cleanest fragment cores (such as Candidate #1) and growing them into the `7ALV` pocket under GPU-accelerated 3D docking (GNINA or Uni-Dock) and explicit protein–ligand interaction analysis. Prior to wet-lab synthesis or biophysical screening (SPR or thermal shift assays), manual inspection of the 3D poses saved in `data/docking/poses/`, commercial availability checks (e.g., Enamine REAL), and freedom-to-operate searches remain necessary.

## 5. Installation and Reproducibility

### Repository Structure

```text
.
├── checkpoints/               # Saved models (Prior, RL Agents, Oracles — gitignored)
├── data/                      # Curated datasets, RL histories, funnel & docking CSVs
├── figures/                   # Figures 1 to 6 generated by analysis scripts
├── src/
│   ├── bbb_oracle.py          # Hybrid GINE GNN oracle for BBB permeability
│   ├── prior_model.py         # SMILES generator architecture and tokenizer
│   ├── scoring.py             # Multi-objective reward function and diversity filter
│   ├── train_rl.py            # REINVENT RL training (naive and constrained modes)
│   ├── generate_and_filter.py # Large-scale sampling, ADMET funnel, Top 10 selection
│   ├── visualize.py           # Generation of Figures 1 to 4
│   ├── medchem_audit.py       # PAINS/Brenk audit and ChEMBL nearest neighbors (Figure 5)
│   └── docking_3d.py          # AutoDock Vina 3D validation on PDB 7ALV (Figure 6)
├── .gitignore
├── requirements.txt
└── README.md
```

### Core Environment Setup

The main pipeline runs on Python 3.10+ locally or on Google Colab (a GPU is recommended for Prior and RL training).

```bash
git clone [https://github.com/simonhuang1909/nlrp3-cns-generation.git](https://github.com/simonhuang1909/nlrp3-cns-generation.git)
cd nlrp3-cns-generation
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running the Pipeline

**1. Upstream Models and BBB Prerequisite**

Before running reinforcement learning, the following checkpoints must be present in `checkpoints/`:

1. **BBB Permeability GNN (`checkpoints/bbb_gnn.pt`)**: Train the hybrid GINE model from [simonhuang1909/bbb-permeability-gnn](https://github.com/simonhuang1909/bbb-permeability-gnn) and copy the resulting `best_model.pt` into `checkpoints/bbb_gnn.pt`. The physicochemical scaler (`checkpoints/bbb_scaler.joblib`) is automatically fitted and cached from TDC `BBB_Martins` on the first run. You can verify the oracle with:
   ```bash
   python src/bbb_oracle.py
   ```
2. **Generative Prior (`checkpoints/prior.pt`)**: Pretrain the autoregressive SMILES language model on ZINC250k.
3. **NLRP3 & ADMET Oracles (`checkpoints/nlrp3_oracle.joblib`, `checkpoints/admet_oracles.joblib`)**: Curate ChEMBL NLRP3 $IC_{50}$ data (`data/nlrp3_ic50_curated.csv`) and train the NLRP3 classifier along with the six TDC ADMET/toxicity predictors (`Solubility_AqSolDB`, `CYP3A4_Veith`, `Pgp_Broccatelli`, `hERG`, `DILI`, `AMES`).

**2. Reinforcement Learning (REINVENT Ablation)**

Training both RL agents for 800 steps takes approximately 5 minutes per run on an NVIDIA T4 GPU:

```bash
python src/train_rl.py --mode naive --steps 800 --batch-size 64 --log-every 50
python src/train_rl.py --mode constrained --steps 800 --batch-size 64 --log-every 50
```

**3. Candidate Generation, ADMET Filtering, Visualization, and Audit**

Comparative generation, ADMET/Safety filtering, figure plotting, and the medicinal chemistry audit run on CPU in a few minutes:

```bash
python src/generate_and_filter.py --n-constrained 10000
python src/visualize.py
python src/medchem_audit.py
```

### 3D Docking Validation (Optional — Linux / Google Colab)

Because docking dependencies (`openbabel`, `vina`, `meeko`, `gemmi`) are most easily installed on Linux, `src/docking_3d.py` is designed to run on Ubuntu or a free Google Colab CPU runtime:

```bash
apt-get -qq update
apt-get -qq install -y openbabel swig libboost-all-dev autodock-vina
pip install -q meeko gemmi rdkit vina
python src/docking_3d.py
```
