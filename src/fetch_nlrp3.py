import os
import requests
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

TARGET_ID = "CHEMBL1741208"  # Human NLRP3
URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"

def fetch_nlrp3_activities(target_id=TARGET_ID, limit=1000):
    records = []
    offset = 0
    while True:
        params = {
            "target_chembl_id": target_id,
            "standard_type": "IC50",
            "limit": limit,
            "offset": offset, 
        }
        resp = requests.get(URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        activities = data["activities"]
        if not activities:
            break
        records.extend(activities)
        if data["page_meta"]["next"] is None:
            break
        offset += limit
    return pd.DataFrame(records)

def curate_dataset(df):
    df = df.dropna(subset=["canonical_smiles", "standard_value", "standard_units"]).copy()
    df = df[df["standard_units"] == "nM"]
    df = df[df["standard_relation"] == "="]

    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"] > 0]

    df["pIC50"] = 9.0 - np.log10(df["standard_value"])

    def clean_smiles(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        frags = Chem.GetMolFrags(mol, asMols=True)
        largest = max(frags, key=lambda m: m.GetNumAtoms())
        return Chem.MolToSmiles(largest, canonical=True)

    df["clean_smiles"] = df["canonical_smiles"].apply(clean_smiles)
    df = df.dropna(subset=["clean_smiles"])

    curated = (
        df.groupby("clean_smiles", as_index=False)
        .agg(pIC50=("pIC50", "median"), n_assays=("pIC50", "count"))
    )

    def get_scaffold(smi):
        mol = Chem.MolFromSmiles(smi)
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)

    curated["scaffold"] = curated["clean_smiles"].apply(get_scaffold)
    return curated

if __name__ == "__main__":
    raw_df = fetch_nlrp3_activities()
    print(f"Raw IC50 measures downloaded: {len(raw_df)}")

    clean_df = curate_dataset(raw_df)
    print(f"Unique exploitable molecules              : {len(clean_df)}")
    print(f"Unique scaffolds (diversity)              : {clean_df['scaffold'].nunique()}")
    print(f"Active (pIC50 >= 6.0, i.e. <= 1 uM)       : {(clean_df['pIC50'] >= 6.0).sum()}")
    print(f"Very active (pIC50 >= 7.0)                : {(clean_df['pIC50'] >= 7.0).sum()}")
    print(f"Weakly active / Inactive (pIC50 < 6.0)    : {(clean_df['pIC50'] < 6.0).sum()}")

    os.makedirs("data", exist_ok=True)
    clean_df.to_csv("data/nlrp3_ic50_curated.csv", index=False)
    print("File saved: data/nlrp3_ic50_curated.csv")

