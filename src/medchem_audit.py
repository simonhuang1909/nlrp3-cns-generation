import os
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Draw, FilterCatalog, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

def build_catalog(catalog_type) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(catalog_type)
    return FilterCatalog.FilterCatalog(params)

def get_alerts(mol, catalog: FilterCatalog.FilterCatalog) -> list[str]:
    return [entry.GetDescription() for entry in catalog.GetMatches(mol)]

def main():
    top10_path = "data/top10_candidates.csv"
    chembl_path = "data/nlrp3_ic50_curated.csv"

    df_top10 = pd.read_csv(top10_path)
    df_chembl = pd.read_csv(chembl_path)

    #Identify ChEMBL columns robustly
    smi_col = "clean_smiles" if "clean_smiles" in df_chembl.columns else df_chembl.columns[0]
    has_pic50 = "pIC50" in df_chembl.columns
    has_id = "molecule_chembl_id" in df_chembl.columns

    #Prepare PAINS and Brenk structural alert catalogs
    pains_cat = build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_cat = build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)

    #Precompute Morgan fingerprints for known ChEMBL NLRP3 inhibitors
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    chembl_records = []
    chembl_fps = []

    for idx, row in df_chembl.iterrows():
        smi = str(row[smi_col])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        chembl_fps.append(mfpgen.GetFingerprint(mol))
        chembl_records.append(
            {
                "smiles": smi,
                "mol": mol,
                "pIC50": float(row["pIC50"]) if has_pic50 and pd.notna(row["pIC50"]) else np.nan,
                "chembl_id": str(row["molecule_chembl_id"]) if has_id and pd.notna(row["molecule_chembl_id"]) else f"ChEMBL_{idx}",
            }
        )

    audit_rows = []
    grid_mols = []
    grid_legends = []

    print("=== MEDICINAL CHEMISTRY AUDIT (TOP 10 CANDIDATES) ===")
    print(
        f"{'#':2s} | {'MW':5s} | {'LogP':5s} | {'TPSA':5s} | {'HBD':3s} | {'Fsp3':4s} | "
        f"{'PAINS':5s} | {'Brenk':5s} | {'NN Sim':6s} | {'NN pIC50':8s} | {'Brenk Alerts'}"
    )
    print("-" * 105)

    for i, row in df_top10.iterrows():
        smi = row["smiles"]
        mol = Chem.MolFromSmiles(smi)
        fp = mfpgen.GetFingerprint(mol)

        # Structural alerts
        pains_alerts = get_alerts(mol, pains_cat)
        brenk_alerts = get_alerts(mol, brenk_cat)

        # Physicochemical descriptors
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        tpsa = float(Descriptors.TPSA(mol))
        hbd = int(Descriptors.NumHDonors(mol))
        hba = int(Descriptors.NumHAcceptors(mol))
        rot = int(Descriptors.NumRotatableBonds(mol))
        fsp3 = float(Descriptors.FractionCSP3(mol))

        # Nearest neighbor in curated ChEMBL NLRP3 set
        sims = DataStructs.BulkTanimotoSimilarity(fp, chembl_fps)
        nn_idx = int(np.argmax(sims))
        nn_sim = float(sims[nn_idx])
        nn = chembl_records[nn_idx]

        pains_str = "PASS" if not pains_alerts else f"FAIL({len(pains_alerts)})"
        brenk_str = "PASS" if not brenk_alerts else f"WARN({len(brenk_alerts)})"
        brenk_desc = "; ".join(brenk_alerts) if brenk_alerts else "None"
        pic50_str = f"{nn['pIC50']:8.2f}" if not np.isnan(nn["pIC50"]) else "     N/A"

        print(
            f"{i+1:2d} | {mw:5.1f} | {logp:5.2f} | {tpsa:5.1f} | {hbd:3d} | {fsp3:4.2f} | "
            f"{pains_str:5s} | {brenk_str:5s} | {nn_sim:6.3f} | {pic50_str} | {brenk_desc}"
        )

        audit_rows.append(
            {
                "rank": i + 1,
                "smiles": smi,
                "mw": round(mw, 2),
                "logp": round(logp, 2),
                "tpsa": round(tpsa, 2),
                "hbd": hbd,
                "hba": hba,
                "rot_bonds": rot,
                "fsp3": round(fsp3, 3),
                "pains_pass": len(pains_alerts) == 0,
                "pains_alerts": "; ".join(pains_alerts),
                "brenk_pass": len(brenk_alerts) == 0,
                "brenk_alerts": "; ".join(brenk_alerts),
                "nn_chembl_id": nn["chembl_id"],
                "nn_tanimoto": round(nn_sim, 3),
                "nn_pIC50": round(nn["pIC50"], 2) if not np.isnan(nn["pIC50"]) else np.nan,
                "nn_smiles": nn["smiles"],
            }
        )

        #Pair candidate with its ChEMBL nearest neighbor for side-by-side figure
        alert_tag = "Clean" if (not pains_alerts and not brenk_alerts) else f"Brenk:{len(brenk_alerts)}"
        grid_mols.append(mol)
        grid_legends.append(
            f"Candidate #{i+1} ({alert_tag})\n"
            f"MW:{mw:.0f} | LogP:{logp:.1f} | TPSA:{tpsa:.0f}\n"
            f"NLRP3:{row['nlrp3']:.2f} | BBB:{row['bbb']:.2f}"
        )

        nn_pic50_txt = f"pIC50:{nn['pIC50']:.2f}" if not np.isnan(nn["pIC50"]) else "pIC50:N/A"
        grid_mols.append(nn["mol"])
        grid_legends.append(
            f"Nearest ChEMBL ({nn['chembl_id']})\n"
            f"Tanimoto: {nn_sim:.2f} | {nn_pic50_txt}\n"
            f"MW:{Descriptors.MolWt(nn['mol']):.0f} | LogP:{Descriptors.MolLogP(nn['mol']):.1f}"
        )

    audit_df = pd.DataFrame(audit_rows)
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    audit_csv = "data/top10_medchem_audit.csv"
    audit_df.to_csv(audit_csv, index=False)

    #Save side-by-side comparison grid (2 pairs per row = 4 molecules per row)
    img = Draw.MolsToGridImage(
        grid_mols,
        molsPerRow=4,
        subImgSize=(350, 270),
        legends=grid_legends,
        useSVG=False,
    )
    fig_path = "figures/fig5_medchem_audit_nn.png"
    if isinstance(img, bytes):
        with open(fig_path, "wb") as f:
            f.write(img)
    else:
        img.save(fig_path)

    print("\n=== SUMMARY ===")
    print(f"PAINS clean : {audit_df['pains_pass'].sum()} / {len(audit_df)}")
    print(f"Brenk clean : {audit_df['brenk_pass'].sum()} / {len(audit_df)}")
    print(f"Mean MW     : {audit_df['mw'].mean():.1f} Da (min={audit_df['mw'].min():.1f}, max={audit_df['mw'].max():.1f})")
    print(f"Mean Fsp3   : {audit_df['fsp3'].mean():.2f}")
    if has_pic50:
        print(f"Mean NN pIC50: {audit_df['nn_pIC50'].mean():.2f} (active threshold >= 6.0)")
    print(f"\nSaved audit CSV : {audit_csv}")
    print(f"Saved NN figure : {fig_path}")


if __name__ == "__main__":
    main()