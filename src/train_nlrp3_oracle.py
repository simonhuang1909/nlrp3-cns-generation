import os
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import(
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

DATA_PATH = "data/nlrp3_ic50_curated.csv"
CHECKPOINT_PATH = "checkpoints/nlrp3_oracle.joblib"
ACTIVITY_THRESHOLD = 6.0  # pIC50 >= 6.0 (IC50 <= 1 uM)
FP_RADIUS = 2
FP_SIZE = 2048

def featurize_morgan(smiles_list, radius=FP_RADIUS, fp_size=FP_SIZE):
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES encountered: {smi}")
        fps.append(mfpgen.GetFingerprintAsNumPy(mol))
    return np.asarray(fps, dtype=np.float32)

def get_candidate_models(seed=42):
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=500, max_features="sqrt", random_state=seed, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500, max_features="sqrt", random_state=seed, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            C=0.5, max_iter=1000, random_state=seed
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=6, random_state=seed
        ),
    }

def evaluate_models(X, y, groups, n_splits=5):
    cv = StratifiedGroupKFold(n_splits=n_splits)
    results = {}

    print(f"Running {n_splits}-fold Stratified Scaffold CV on {len(y)} molecules...\n")
    print(f"{'Model':22s} | {'ROC-AUC':17s} | {'PR-AUC':17s} | {'Brier (↓)':15s}")
    print("-" * 80)

    for name, model in get_candidate_models().items():
        roc_scores, pr_scores, brier_scores = [], [], []
        for train_idx, val_idx in cv.split(X, y, groups):
            model.fit(X[train_idx], y[train_idx])
            probs = model.predict_proba(X[val_idx])[:, 1]

            roc_scores.append(roc_auc_score(y[val_idx], probs))
            pr_scores.append(average_precision_score(y[val_idx], probs))
            brier_scores.append(brier_score_loss(y[val_idx], probs))

        results[name] = {
            "roc_mean": float(np.mean(roc_scores)),
            "roc_std": float(np.std(roc_scores)),
            "pr_mean": float(np.mean(pr_scores)),
            "pr_std": float(np.std(pr_scores)),
            "brier_mean": float(np.mean(brier_scores)),
            "brier_std": float(np.std(brier_scores)),
        }

        r = results[name]
        print(
            f"{name:22s} | "
            f"{r['roc_mean']:.4f} ± {r['roc_std']:.4f} | "
            f"{r['pr_mean']:.4f} ± {r['pr_std']:.4f} | "
            f"{r['brier_mean']:.4f} ± {r['brier_std']:.4f}"
        )

    return results

def main():
    df = pd.read_csv(DATA_PATH)
    y = (df["pIC50"] >= ACTIVITY_THRESHOLD).astype(int).values

    scaffolds = df["scaffold"].fillna("").astype(str)
    groups = np.where(scaffolds == "", df["clean_smiles"], scaffolds)

    X = featurize_morgan(df["clean_smiles"].tolist())
    results = evaluate_models(X, y, groups, n_splits=5)

    best_name = max(results, key=lambda k: results[k]["roc_mean"])
    best_metrics = results[best_name]
    print(f"\nBest model: {best_name} (Scaffold CV ROC-AUC: {best_metrics['roc_mean']:.4f})")

    final_model = get_candidate_models()[best_name]
    final_model.fit(X, y)

    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    artifact = {
        "model": final_model,
        "model_name": best_name,
        "fp_radius": FP_RADIUS,
        "fp_size": FP_SIZE,
        "activity_threshold": ACTIVITY_THRESHOLD,
        "cv_metrics": best_metrics,
        "n_train_samples": len(y),
    }
    joblib.dump(artifact, CHECKPOINT_PATH)
    print(f"Saved final NLRP3 oracle to {CHECKPOINT_PATH}")

if __name__ == "__main__":
    main()