import argparse
import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from prior_model import SMILESPrior, SMILESTokenizer
from scoring import MultiObjectiveScorer

RDLogger.DisableLog("rdApp.*")

def load_generator(ckpt_path: str, device: torch.device) -> tuple[SMILESPrior, SMILESTokenizer]:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    tokenizer = SMILESTokenizer.from_dict(ckpt["tokenizer"])
    model = SMILESPrior(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tokenizer

@torch.no_grad()
def sample_molecules(
    model: SMILESPrior,
    tokenizer: SMILESTokenizer,
    n_samples: int,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> list[str]:
    smiles = []
    while len(smiles) < n_samples:
        bs = min(batch_size, n_samples - len(smiles))
        _, batch_smis = model.sample(tokenizer, batch_size=bs, max_len=120, device=device)
        smiles.extend(batch_smis)
    return smiles

def get_physchem_vector(mol) -> np.ndarray:
    return np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.FractionCSP3(mol),
        ],
        dtype=np.float32,
    )

def predict_admet(mols: list, admet_artifact: dict) -> dict[str, np.ndarray]:
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(
        radius=admet_artifact["fp_radius"],
        fpSize=admet_artifact["fp_size"],
    )
    use_physchem = bool(admet_artifact.get("physchem_names"))

    feats = []
    for mol in mols:
        fp = mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
        if use_physchem:
            feats.append(np.concatenate([fp, get_physchem_vector(mol)]))
        else:
            feats.append(fp)
    X = np.asarray(feats, dtype=np.float32)

    preds = {}
    for name, info in admet_artifact["oracles"].items():
        model = info["model"]
        if info["task"] == "regression":
            preds[name] = model.predict(X).astype(np.float32)
        else:
            preds[name] = model.predict_proba(X)[:, 1].astype(np.float32)
    return preds

def compute_max_tanimoto(mols: list, ref_smiles: list[str], radius: int = 2, fp_size: int = 2048) -> np.ndarray:
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    ref_fps = []
    for smi in ref_smiles:
        m = Chem.MolFromSmiles(str(smi))
        if m is not None:
            ref_fps.append(mfpgen.GetFingerprint(m))

    max_sims = np.zeros(len(mols), dtype=np.float32)
    for i, mol in enumerate(mols):
        fp = mfpgen.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
        max_sims[i] = float(max(sims)) if sims else 0.0
    return max_sims

def evaluate_pool(
    model_name: str,
    ckpt_path: str,
    n_samples: int,
    scorer: MultiObjectiveScorer,
    admet_artifact: dict,
    chembl_smiles: list[str],
    device: torch.device,
) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    model, tokenizer = load_generator(ckpt_path, device)
    raw_smiles = sample_molecules(model, tokenizer, n_samples=n_samples, device=device)

    valid_count = 0
    seen_canon = set()
    unique_smiles = []
    unique_mols = []
    scaffolds = []

    for smi in raw_smiles:
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        valid_count += 1
        canon = Chem.MolToSmiles(mol, canonical=True)
        if canon not in seen_canon:
            seen_canon.add(canon)
            unique_smiles.append(canon)
            unique_mols.append(mol)
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            scaffolds.append(scaf if scaf else canon)

    #Target, BBB, MPO, SA, QED scores
    score_res = scorer.score(unique_smiles, apply_diversity=False)
    #ADMET & Safety oracles
    admet_res = predict_admet(unique_mols, admet_artifact)
    #Structural novelty vs known ChEMBL NLRP3 inhibitors
    max_tanimoto = compute_max_tanimoto(unique_mols, chembl_smiles)
    #Basic physicochemical properties for reporting
    mw = np.array([Descriptors.MolWt(m) for m in unique_mols], dtype=np.float32)
    logp = np.array([Descriptors.MolLogP(m) for m in unique_mols], dtype=np.float32)
    tpsa = np.array([Descriptors.TPSA(m) for m in unique_mols], dtype=np.float32)
    hbd = np.array([Descriptors.NumHDonors(m) for m in unique_mols], dtype=np.int32)

    df = pd.DataFrame(
        {
            "model": model_name,
            "smiles": unique_smiles,
            "scaffold": scaffolds,
            "total_mpo": score_res["total"],
            "nlrp3": score_res["nlrp3"],
            "bbb": score_res["bbb"],
            "cns_mpo": score_res["cns_mpo"],
            "qed": score_res["qed"],
            "sa_raw": score_res["sa_raw"],
            "sa_reward": score_res["sa"],
            "mw": mw,
            "logp": logp,
            "tpsa": tpsa,
            "hbd": hbd,
            "solubility": admet_res["Solubility_AqSolDB"],
            "cyp3a4": admet_res["CYP3A4_Veith"],
            "pgp": admet_res["Pgp_Broccatelli"],
            "herg": admet_res["hERG"],
            "dili": admet_res["DILI"],
            "ames": admet_res["AMES"],
            "max_tanimoto_chembl": max_tanimoto,
        }
    )

    #Funnel pass flags
    df["pass_target_cns"] = (
        (df["nlrp3"] >= 0.70)
        & (df["bbb"] >= 0.80)
        & (df["qed"] >= 0.60)
        & (df["sa_raw"] <= 4.0)
    )
    df["pass_adme"] = (
        (df["solubility"] >= -4.0)
        & (df["cyp3a4"] < 0.50)
        & (df["pgp"] < 0.50)
    )
    df["pass_safety"] = (
        (df["herg"] < 0.50)
        & (df["dili"] < 0.50)
        & (df["ames"] < 0.50)
    )
    df["pass_novel"] = df["max_tanimoto_chembl"] < 1.0
    df["pass_all"] = (
        df["pass_target_cns"] & df["pass_adme"] & df["pass_safety"] & df["pass_novel"]
    )

    stats = {
        "model": model_name,
        "n_generated": n_samples,
        "n_valid": valid_count,
        "validity_pct": 100.0 * valid_count / n_samples,
        "n_unique": len(df),
        "uniqueness_pct": 100.0 * len(df) / max(valid_count, 1),
        "n_scaffolds": df["scaffold"].nunique(),
        "mean_nlrp3": float(df["nlrp3"].mean()),
        "mean_bbb": float(df["bbb"].mean()),
        "mean_mpo": float(df["cns_mpo"].mean()),
        "mean_qed": float(df["qed"].mean()),
        "mean_sa": float(df["sa_raw"].mean()),
        "mean_tanimoto": float(df["max_tanimoto_chembl"].mean()),
        "n_pass_all": int(df["pass_all"].sum()),
        "pass_all_pct": 100.0 * float(df["pass_all"].mean()),
        "elapsed_s": time.time() - t0,
    }
    return df, stats

def build_funnel_summary(df: pd.DataFrame, n_generated: int, n_valid: int) -> pd.DataFrame:
    stages = [
        ("1. Generated (raw)", n_generated),
        ("2. Valid SMILES", n_valid),
        ("3. Unique canonical SMILES", len(df)),
    ]

    cur = df.copy()
    filters = [
        ("4. Target & CNS (NLRP3>=0.70, BBB>=0.80, QED>=0.60, SA<=4.0)", cur["pass_target_cns"]),
        ("5. + Solubility (logS >= -4.0)", cur["solubility"] >= -4.0),
        ("6. + Metabolism & Efflux (CYP3A4<0.5, P-gp<0.5)", (cur["cyp3a4"] < 0.5) & (cur["pgp"] < 0.5)),
        ("7. + Safety/Tox (hERG<0.5, DILI<0.5, AMES<0.5)", cur["pass_safety"]),
        ("8. + Novel vs ChEMBL (Max Tanimoto < 1.0)", cur["pass_novel"]),
    ]

    mask = pd.Series(True, index=df.index)
    for label, cond in filters:
        mask = mask & cond
        stages.append((label, int(mask.sum())))

    passed_df = df[mask]
    stages.append(("9. Unique Murcko Scaffolds (passing all)", int(passed_df["scaffold"].nunique())))

    funnel_df = pd.DataFrame(stages, columns=["stage", "count"])
    funnel_df["pct_of_generated"] = 100.0 * funnel_df["count"] / n_generated
    return funnel_df

def select_diverse_top_k(df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    passed = df[df["pass_all"]].copy()
    if passed.empty:
        return passed

    #Composite ranking score combining target/CNS MPO and safety margin
    safety_margin = (
        (1.0 - passed["herg"])
        + (1.0 - passed["dili"])
        + (1.0 - passed["ames"])
        + (1.0 - passed["cyp3a4"])
        + (1.0 - passed["pgp"])
    ) / 5.0
    passed["final_rank_score"] = 0.70 * passed["total_mpo"] + 0.30 * safety_margin

    passed = passed.sort_values("final_rank_score", ascending=False)
    #Keep only the single best molecule per unique Murcko scaffold
    diverse = passed.drop_duplicates(subset=["scaffold"], keep="first")
    return diverse.head(k).reset_index(drop=True)

def parse_args():
    parser = argparse.ArgumentParser(description="Phase 4: Generate candidates and apply ADMET/Safety funnel.")
    parser.add_argument("--n-prior", type=int, default=1000)
    parser.add_argument("--n-naive", type=int, default=1000)
    parser.add_argument("--n-constrained", type=int, default=3000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Candidate Generation & ADMET Funnel on {device}\n")

    scorer = MultiObjectiveScorer(mode="constrained", device=str(device))
    admet_artifact = joblib.load("checkpoints/admet_oracles.joblib")
    chembl_df = pd.read_csv("data/nlrp3_ic50_curated.csv")
    chembl_smiles = chembl_df["clean_smiles"].dropna().astype(str).tolist()

    configs = [
        ("prior", "checkpoints/prior.pt", args.n_prior),
        ("agent_naive", "checkpoints/agent_naive.pt", args.n_naive),
        ("agent_constrained", "checkpoints/agent_constrained.pt", args.n_constrained),
    ]

    all_dfs = []
    all_stats = []
    constrained_df = None
    constrained_stats = None

    for name, ckpt, n_samp in configs:
        print(f"Generating & scoring {n_samp:,} molecules from {name}...")
        df_m, st_m = evaluate_pool(
            name, ckpt, n_samp, scorer, admet_artifact, chembl_smiles, device
        )
        all_dfs.append(df_m)
        all_stats.append(st_m)
        if name == "agent_constrained":
            constrained_df = df_m
            constrained_stats = st_m

    #Print comparative summary across Prior, Naive, and Constrained
    print("\n=== MODEL COMPARISON (Unique Valid Molecules) ===")
    print(
        f"{'Model':18s} | {'Valid%':6s} | {'Uniq%':6s} | {'NLRP3':5s} | {'BBB':5s} | "
        f"{'MPO':5s} | {'QED':5s} | {'SA':4s} | {'MaxSim':6s} | {'PassAll':11s}"
    )
    print("-" * 98)
    for s in all_stats:
        pass_str = f"{s['n_pass_all']:4d} ({s['pass_all_pct']:4.1f}%)"
        print(
            f"{s['model']:18s} | {s['validity_pct']:5.1f}% | {s['uniqueness_pct']:5.1f}% | "
            f"{s['mean_nlrp3']:5.3f} | {s['mean_bbb']:5.3f} | {s['mean_mpo']:5.3f} | "
            f"{s['mean_qed']:5.3f} | {s['mean_sa']:4.2f} | {s['mean_tanimoto']:6.3f} | {pass_str}"
        )

    #Print sequential funnel for agent_constrained
    funnel_df = build_funnel_summary(
        constrained_df, constrained_stats["n_generated"], constrained_stats["n_valid"]
    )
    print("\n=== ADMET & SAFETY FUNNEL (agent_constrained) ===")
    print(f"{'Funnel Stage':62s} | {'Count':6s} | {'% Gen':6s}")
    print("-" * 80)
    for _, row in funnel_df.iterrows():
        print(f"{row['stage']:62s} | {int(row['count']):6d} | {row['pct_of_generated']:5.1f}%")

    #Extract diverse Top-K candidates
    top_k_df = select_diverse_top_k(constrained_df, k=args.top_k)
    print(f"\n=== TOP {len(top_k_df)} DIVERSE NOVEL CANDIDATES (agent_constrained) ===")
    if top_k_df.empty:
        print("No molecules passed all filters. Consider relaxing one threshold.")
    else:
        print(
            f"{'#':2s} | {'Rank':5s} | {'NLRP3':5s} | {'BBB':5s} | {'MPO':5s} | "
            f"{'QED':5s} | {'SA':4s} | {'logS':5s} | {'hERG':4s} | {'DILI':4s} | "
            f"{'AMES':4s} | {'MaxSim':6s} | {'SMILES'}"
        )
        print("-" * 115)
        for i, row in top_k_df.iterrows():
            print(
                f"{i+1:2d} | {row['final_rank_score']:5.3f} | {row['nlrp3']:5.3f} | "
                f"{row['bbb']:5.3f} | {row['cns_mpo']:5.3f} | {row['qed']:5.3f} | "
                f"{row['sa_raw']:4.2f} | {row['solubility']:5.2f} | {row['herg']:4.2f} | "
                f"{row['dili']:4.2f} | {row['ames']:4.2f} | {row['max_tanimoto_chembl']:6.3f} | "
                f"{row['smiles']}"
            )

    #Save all artifacts for analysis & visualization
    os.makedirs("data", exist_ok=True)
    full_df = pd.concat(all_dfs, ignore_index=True)
    full_df.to_csv("data/generated_comparison.csv", index=False)
    funnel_df.to_csv("data/funnel_summary.csv", index=False)
    top_k_df.to_csv("data/top10_candidates.csv", index=False)

    print("\nSaved Phase 4 outputs:")
    print("  - data/generated_comparison.csv")
    print("  - data/funnel_summary.csv")
    print("  - data/top10_candidates.csv")

if __name__ == "__main__":
    main()