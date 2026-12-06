import os
import sys
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, RDConfig, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from bbb_oracle import BBBOracle

# Load RDKit's built-in Synthetic Accessibility (SA) scorer
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer # type: ignore # noqa: E402

RDLogger.DisableLog("rdApp.*")

def _ramp_down(val: float, low: float, high: float) -> float:
    """Returns 1.0 if val <= low, 0.0 if val >= high, linear in between."""
    if val <= low:
        return 1.0
    if val >= high:
        return 0.0
    return (high - val) / (high - low)

def compute_cns_mpo(mol) -> float:
    """4-parameter RDKit Pfizer CNS MPO (MW, LogP, TPSA, HBD), normalized to [0, 1]."""
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)

    s_mw = _ramp_down(mw, 360.0, 500.0)
    s_logp = _ramp_down(logp, 3.0, 5.0)
    s_hbd = _ramp_down(float(hbd), 0.5, 3.5)

    # Optimal TPSA window for CNS drugs: 40–90 A^2
    if 40.0 <= tpsa <= 90.0:
        s_tpsa = 1.0
    elif tpsa <= 20.0 or tpsa >= 120.0:
        s_tpsa = 0.0
    elif tpsa < 40.0:
        s_tpsa = (tpsa - 20.0) / 20.0
    else:
        s_tpsa = (120.0 - tpsa) / 30.0

    return float(0.25 * (s_mw + s_logp + s_tpsa + s_hbd))

def compute_sa_reward(mol) -> tuple[float, float]:
    """Returns (raw_sa in [1, 10], normalized reward in [0, 1])."""
    raw_sa = float(sascorer.calculateScore(mol))
    reward = _ramp_down(raw_sa, 3.0, 7.0)
    return raw_sa, float(reward)

class ScaffoldDiversityFilter:
    """Penalizes mode collapse by zeroing reward once a Murcko scaffold fills its bucket."""

    def __init__(self, bucket_size: int=25, min_score: float=0.4):
        self.bucket_size = bucket_size
        self.min_score = min_score
        self.counts: dict[str, int] = {}

    def reset(self):
        self.counts.clear()

    def apply(self, smiles_list: list[str], scores: np.ndarray) -> np.ndarray:
        adjusted = scores.copy()
        for i, (smi, sc) in enumerate(zip(smiles_list, scores)):
            if sc < self.min_score:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                adjusted[i] = 0.0
                continue
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

            key = scaffold if scaffold else Chem.MolToSmiles(mol, canonical=True)
            count = self.counts.get(key, 0)
            if count >= self.bucket_size:
                adjusted[i] = 0.0
            else:
                self.counts[key] = count + 1
        return adjusted

class MultiObjectiveScorer:
    """Unified scoring function for Naive vs Constrained REINVENT RL."""

    DEFAULT_WEIGHTS = {
        "nlrp3": 0.35,
        "bbb": 0.25,
        "cns_mpo": 0.15,
        "sa": 0.15,
        "qed": 0.10,
    }

    def __init__(
        self,
        mode: str = "constrained",
        nlrp3_path: str = "checkpoints/nlrp3_oracle.joblib",
        bbb_weights_path: str = "checkpoints/bbb_gnn.pt",
        bbb_scaler_path: str = "checkpoints/bbb_scaler.joblib",
        device: str | None = None,
        bucket_size: int = 25,
        min_diversity_score: float = 0.4,
    ):
        if mode not in ("naive", "constrained"):
            raise ValueError(f"Unknown mode '{mode}'. Use 'naive' or 'constrained'.")

        self.mode = mode
        self.weights = dict(self.DEFAULT_WEIGHTS)

        nlrp3_artifact = joblib.load(nlrp3_path)
        self.nlrp3_model = nlrp3_artifact["model"]
        self.mfpgen = rdFingerprintGenerator.GetMorganGenerator(
            radius=nlrp3_artifact["fp_radius"],
            fpSize=nlrp3_artifact["fp_size"],
        )

        self.bbb_oracle = BBBOracle(
            weights_path=bbb_weights_path,
            scaler_path=bbb_scaler_path,
            device=device,
        )

        self.diversity_filter = (
            ScaffoldDiversityFilter(bucket_size=bucket_size, min_score=min_diversity_score)
            if mode == "constrained"
            else None
        )

    def score(self, smiles_list: list[str], apply_diversity: bool = True) -> dict[str, np.ndarray]:
        n = len(smiles_list)
        valid_mask = np.zeros(n, dtype=bool)
        nlrp3_scores = np.zeros(n, dtype=np.float32)
        bbb_scores = np.zeros(n, dtype=np.float32)
        cns_mpo_scores = np.zeros(n, dtype=np.float32)
        qed_scores = np.zeros(n, dtype=np.float32)
        sa_scores = np.zeros(n, dtype=np.float32)
        sa_raw_vals = np.full(n, 10.0, dtype=np.float32)

        valid_indices = []
        valid_smiles = []
        valid_fps = []

        for i, smi in enumerate(smiles_list):
            if not smi:
                continue
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                continue
            valid_mask[i] = True
            valid_indices.append(i)
            valid_smiles.append(str(smi))
            valid_fps.append(self.mfpgen.GetFingerprintAsNumPy(mol))

            cns_mpo_scores[i] = compute_cns_mpo(mol)
            qed_scores[i] = float(QED.qed(mol))
            raw_sa, sa_rew = compute_sa_reward(mol)
            sa_raw_vals[i] = raw_sa
            sa_scores[i] = sa_rew

        if valid_indices:
            X_fp = np.asarray(valid_fps, dtype=np.float32)
            nlrp3_preds = self.nlrp3_model.predict_proba(X_fp)[:, 1]
            bbb_preds = self.bbb_oracle.predict_proba(valid_smiles)

            for idx, p_nlrp3, p_bbb in zip(valid_indices, nlrp3_preds, bbb_preds):
                nlrp3_scores[idx] = float(p_nlrp3)
                bbb_scores[idx] = float(p_bbb)

        if self.mode == "naive":
            total = np.where(valid_mask, 0.5 * nlrp3_scores + 0.5 * bbb_scores, 0.0)
        else:
            eps = 1e-6
            w = self.weights
            geom = (
                np.maximum(nlrp3_scores, eps) ** w["nlrp3"]
                * np.maximum(bbb_scores, eps) ** w["bbb"]
                * np.maximum(cns_mpo_scores, eps) ** w["cns_mpo"]
                * np.maximum(sa_scores, eps) ** w["sa"]
                * np.maximum(qed_scores, eps) ** w["qed"]
            )
            total = np.where(valid_mask, geom, 0.0).astype(np.float32)

            if apply_diversity and self.diversity_filter is not None:
                total = self.diversity_filter.apply(smiles_list, total)

        return {
            "total": total.astype(np.float32),
            "nlrp3": nlrp3_scores,
            "bbb": bbb_scores,
            "cns_mpo": cns_mpo_scores,
            "sa": sa_scores,
            "sa_raw": sa_raw_vals,
            "qed": qed_scores,
            "valid": valid_mask,
        }
if __name__ == "__main__":

    #Grab one real potent NLRP3 inhibitor from our curated ChEMBL dataset
    nlrp3_df = pd.read_csv("data/nlrp3_ic50_curated.csv")
    top_nlrp3_smi = nlrp3_df.sort_values("pIC50", ascending=False).iloc[0]["clean_smiles"]

    samples = [
        ("Top ChEMBL NLRP3", top_nlrp3_smi),
        ("Donepezil (BBB+)", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2"),
        ("Caffeine (BBB+)", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("Penicillin G (BBB-)", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
        ("Invalid SMILES", "C1(CC===invalid"),
    ]

    names = [n for n, _ in samples]
    smis = [s for _, s in samples]

    scorer = MultiObjectiveScorer(mode="constrained", bucket_size=2)
    res = scorer.score(smis, apply_diversity=False)

    print(
        f"{'Molecule':20s} | {'Total':5s} | {'NLRP3':5s} | {'BBB':5s} | "
        f"{'MPO':5s} | {'SA':5s} | {'QED':5s}"
    )
    print("-" * 70)
    for i, name in enumerate(names):
        print(
            f"{name:20s} | {res['total'][i]:5.3f} | {res['nlrp3'][i]:5.3f} | "
            f"{res['bbb'][i]:5.3f} | {res['cns_mpo'][i]:5.3f} | "
            f"{res['sa'][i]:5.3f} | {res['qed'][i]:5.3f}"
        )

    # Quick sanity check on the ScaffoldDiversityFilter (bucket_size=2)
    repeated = [top_nlrp3_smi, top_nlrp3_smi, top_nlrp3_smi]
    rep_scores = scorer.score(repeated, apply_diversity=True)["total"]
    print(f"\nDiversity filter test (bucket_size=2, 3x same scaffold): {rep_scores.round(3)}")