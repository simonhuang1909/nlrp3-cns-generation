import os
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from tdc.single_pred import ADME, Tox
import contextlib
import io

RDLogger.DisableLog("rdApp.*")

CHECKPOINT_PATH = "checkpoints/admet_oracles.joblib"
FP_RADIUS = 2
FP_SIZE = 2048
SEED = 42

PHYSCHEM_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
]

ENDPOINTS = [
    {"name": "Solubility_AqSolDB", "group": ADME, "task": "regression"},
    {"name": "CYP3A4_Veith", "group": ADME, "task": "classification"},
    {"name": "Pgp_Broccatelli", "group": ADME, "task": "classification"},
    {"name": "hERG", "group": Tox, "task": "classification"},
    {"name": "DILI", "group": Tox, "task": "classification"},
    {"name": "AMES", "group": Tox, "task": "classification"},
]

def get_physchem(mol):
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

def featurize_df(df, mfpgen):
    df = df.dropna(subset=["Drug", "Y"])
    X, y = [], []
    for smi, label in zip(df["Drug"], df["Y"]):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fp = mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
            physchem = get_physchem(mol)
            X.append(np.concatenate([fp, physchem]))
            y.append(float(label))
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

def build_model(task):
    if task == "regression":
        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=8,
            random_state=SEED,
        )
    return RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        random_state=SEED,
        n_jobs=-1,
    )

def main():
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_SIZE
    )
    os.makedirs("data/tdc", exist_ok=True)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)

    oracles = {}

    print("Training and evaluating ADMET & Safety oracles (TDC Scaffold Split)...\n")
    print(f"{'Endpoint':20s} | {'Task':14s} | {'N (total)':9s} | {'Test Metrics'}")
    print("-" * 82)

    for cfg in ENDPOINTS:
        name = cfg["name"]
        task = cfg["task"]

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            data = cfg["group"](name=name, path="data/tdc")
            splits = data.get_split(method="scaffold")

        train_val_df = pd.concat([splits["train"], splits["valid"]], ignore_index=True)
        test_df = splits["test"]

        X_tr, y_tr = featurize_df(train_val_df, mfpgen)
        X_te, y_te = featurize_df(test_df, mfpgen)

        if task == "classification":
            y_tr = y_tr.astype(int)
            y_te = y_te.astype(int)

        eval_model = build_model(task)
        eval_model.fit(X_tr, y_tr)

        if task == "regression":
            preds = eval_model.predict(X_te)
            mae = float(mean_absolute_error(y_te, preds))
            r2 = float(r2_score(y_te, preds))
            metrics = {"test_mae": mae, "test_r2": r2}
            metrics_str = f"MAE: {mae:.4f} | R2: {r2:.4f}"
        else:
            probs = eval_model.predict_proba(X_te)[:, 1]
            roc = float(roc_auc_score(y_te, probs))
            pr = float(average_precision_score(y_te, probs))
            metrics = {"test_roc_auc": roc, "test_pr_auc": pr}
            metrics_str = f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}"

        X_all = np.vstack([X_tr, X_te])
        y_all = np.concatenate([y_tr, y_te])
        final_model = build_model(task)
        final_model.fit(X_all, y_all)

        oracles[name] = {
            "model": final_model,
            "task": task,
            "metrics": metrics,
            "n_samples": int(len(y_all)),
        }

        print(f"{name:20s} | {task:14s} | {len(y_all):9d} | {metrics_str}")

    artifact = {
        "fp_radius": FP_RADIUS,
        "fp_size": FP_SIZE,
        "use_physchem": True,
        "physchem_names": PHYSCHEM_NAMES,
        "oracles": oracles,
    }
    joblib.dump(artifact, CHECKPOINT_PATH, compress=3)
    print(f"\nSaved all 6 ADMET/Safety Oracles to {CHECKPOINT_PATH}")

if __name__ == "__main__":
    main()
