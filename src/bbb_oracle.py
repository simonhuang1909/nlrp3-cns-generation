import contextlib
import io
import os
import joblib
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tdc.single_pred import ADME
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool

RDLogger.DisableLog("rdApp.*")

ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C, N, O, F, P, S, Cl, Br, I
HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]

def one_hot_with_unknown(value, allowed_values):
    encoding = [int(value == v) for v in allowed_values]
    encoding.append(int(value not in allowed_values))
    return encoding

def compute_physchem(mol) -> np.ndarray:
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

def smiles_to_graph(smiles: str) -> Data | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    node_features = []
    for atom in mol.GetAtoms():
        atom_one_hot = one_hot_with_unknown(atom.GetAtomicNum(), ATOM_LIST)
        hyb_one_hot = one_hot_with_unknown(atom.GetHybridization(), HYBRIDIZATION_LIST)
        node_features.append(
            atom_one_hot
            + hyb_one_hot
            + [
                atom.GetTotalDegree(),
                atom.GetFormalCharge(),
                atom.GetTotalNumHs(),
                int(atom.GetIsAromatic()),
                int(atom.IsInRing()),
            ]
        )
    x = torch.tensor(node_features, dtype=torch.float)

    edges, edge_features = [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = [
            bond.GetBondTypeAsDouble(),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
        ]
        edges.append([i, j])
        edges.append([j, i])
        edge_features.append(bond_type)
        edge_features.append(bond_type)

    if len(edges) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.float)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

    physchem = torch.tensor(compute_physchem(mol), dtype=torch.float).unsqueeze(0)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, physchem=physchem)

class MolecularGNN(nn.Module):
    """Hybrid GINE GNN from simonhuang1909/bbb-permeability-gnn."""

    def __init__(
        self,
        node_dim: int = 19,
        edge_dim: int = 3,
        physchem_dim: int = 8,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = dropout
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, edge_dim=hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        physchem_hidden = 32
        self.physchem_encoder = nn.Sequential(
            nn.Linear(physchem_dim, physchem_hidden),
            nn.LayerNorm(physchem_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        head_in_dim = 2 * hidden_dim + physchem_hidden
        self.head = nn.Sequential(
            nn.Linear(head_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch, physchem):
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index, edge_attr)
            x = bn(x)
            x = torch.relu(x)
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        mean_emb = global_mean_pool(x, batch)
        add_emb = global_add_pool(x, batch)
        phys_emb = self.physchem_encoder(physchem)
        combined = torch.cat([mean_emb, add_emb, phys_emb], dim=1)
        return self.head(combined).view(-1)

def fit_and_cache_bbb_scaler(
    scaler_path: str = "checkpoints/bbb_scaler.joblib",
    tdc_dir: str = "data/tdc",
) -> StandardScaler:
    os.makedirs(tdc_dir, exist_ok=True)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        data = ADME(name="BBB_Martins", path=tdc_dir)
        train_df = data.get_split(method="scaffold")["train"]

    physchem_rows = []
    for smi in train_df["Drug"]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            physchem_rows.append(compute_physchem(mol))

    scaler = StandardScaler()
    scaler.fit(np.vstack(physchem_rows))
    joblib.dump(scaler, scaler_path)
    return scaler

class BBBOracle:
    def __init__(
        self,
        weights_path: str = "checkpoints/bbb_gnn.pt",
        scaler_path: str = "checkpoints/bbb_scaler.joblib",
        device: str | None = None,
    ):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"BBB GNN weights not found at '{weights_path}'. "
                "Copy best_model.pt from bbb-permeability-gnn into checkpoints/bbb_gnn.pt."
            )

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        else:
            self.scaler = fit_and_cache_bbb_scaler(scaler_path)

        self.model = MolecularGNN(
            node_dim=19, edge_dim=3, physchem_dim=8, hidden_dim=64, num_layers=3, dropout=0.2
        ).to(self.device)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def predict_proba(self, smiles_list: list[str], batch_size: int = 128) -> np.ndarray:
        probs = np.zeros(len(smiles_list), dtype=np.float32)
        valid_indices, valid_graphs = [], []
        for idx, smi in enumerate(smiles_list):
            g = smiles_to_graph(str(smi))
            if g is not None:
                valid_indices.append(idx)
                valid_graphs.append(g)
        if not valid_graphs:
            return probs

        raw_physchem = np.vstack([g.physchem.numpy() for g in valid_graphs])
        scaled_physchem = self.scaler.transform(raw_physchem)
        for g, row in zip(valid_graphs, scaled_physchem):
            g.physchem = torch.tensor(row, dtype=torch.float).unsqueeze(0)

        preds = []
        for start in range(0, len(valid_graphs), batch_size):
            batch = Batch.from_data_list(valid_graphs[start : start + batch_size]).to(self.device)
            logits = self.model(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.physchem
            )
            preds.append(torch.sigmoid(logits).cpu().numpy())

        all_preds = np.concatenate(preds)
        for idx, p in zip(valid_indices, all_preds):
            probs[idx] = float(p)
        return probs

if __name__ == "__main__":
    oracle = BBBOracle()
    print(f"Loaded BBB GNN Oracle on {oracle.device}")

    #Sanity check on BBB_Martins test split (should match ~0.89 ROC-AUC)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        test_df = ADME(name="BBB_Martins", path="data/tdc").get_split(method="scaffold")["test"]

    test_probs = oracle.predict_proba(test_df["Drug"].tolist())
    test_auc = roc_auc_score(test_df["Y"].values, test_probs)
    print(f"BBB_Martins Test ROC-AUC verification: {test_auc:.4f}")

    #Sanity check on reference drugs (CNS-active vs peripheral)
    examples = [
        ("Caffeine (BBB+)", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("Diazepam (BBB+)", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"),
        ("Donepezil (BBB+ / Alzheimer)", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2"),
        ("Atenolol (BBB-)", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
        ("Penicillin G (BBB-)", "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O"),
    ]
    ex_probs = oracle.predict_proba([smi for _, smi in examples])
    print("\nReference drugs check:")
    for (name, _), p in zip(examples, ex_probs):
        print(f"  {name:30s}: P(BBB+) = {p:.4f}")
