import argparse
import contextlib
import io
import os
import random
import time
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED
from torch.utils.data import DataLoader, Dataset
from tdc.generation import MolGen

from prior_model import SMILESPrior, SMILESTokenizer

RDLogger.DisableLog("rdApp.*")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_zinc_smiles(
    tdc_dir: str = "data/tdc",
    max_len: int = 100,
    max_samples: int | None = None,
    seed: int = 42,
) -> list[str]:
    os.makedirs(tdc_dir, exist_ok=True)
    print("Loading ZINC250k dataset via PyTDC...")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        data = MolGen(name="ZINC", path=tdc_dir)
        df = data.get_data()

    smiles_col = "smiles" if "smiles" in df.columns else df.columns[0]
    raw_smiles = df[smiles_col].dropna().astype(str).tolist()

    cleaned = []
    seen = set()
    for smi in raw_smiles:
        smi = smi.strip()
        if not smi or "." in smi or len(smi) > max_len:
            continue
        if smi not in seen:
            seen.add(smi)
            cleaned.append(smi)

    rng = random.Random(seed)
    rng.shuffle(cleaned)
    if max_samples is not None and max_samples < len(cleaned):
        cleaned = cleaned[:max_samples]

    print(f"Loaded {len(cleaned):,} unique clean SMILES.")
    return cleaned

class SMILESDataset(Dataset):
    def __init__(self, smiles_list: list[str], tokenizer: SMILESTokenizer):
        self.encoded = [tokenizer.encode(smi) for smi in smiles_list]

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> list[int]:
        return self.encoded[idx]

def make_collate_fn(pad_idx: int):
    def collate_fn(batch: list[list[int]]) -> torch.Tensor:
        max_len = max(len(seq) for seq in batch)
        tensor = torch.full((len(batch), max_len), pad_idx, dtype=torch.long)
        for i, seq in enumerate(batch):
            tensor[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return tensor
    return collate_fn

@torch.no_grad()
def evaluate_validation_loss(model: SMILESPrior, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        batch = batch.to(device)
        loss = model.nll_loss(batch)
        total_loss += loss.item()
        total_batches += 1
    return total_loss / max(total_batches, 1)

@torch.no_grad()
def evaluate_generation(
    model: SMILESPrior,
    tokenizer: SMILESTokenizer,
    train_canonical_set: set[str],
    n_samples: int = 500,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> dict:
    model.eval()
    generated = []
    while len(generated) < n_samples:
        bs = min(batch_size, n_samples - len(generated))
        _, smis = model.sample(tokenizer, batch_size=bs, max_len=120, device=device)
        generated.extend(smis)

    valid_canon = []
    qeds, mws = [], []
    for smi in generated:
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            valid_canon.append(Chem.MolToSmiles(mol, canonical=True))
            qeds.append(QED.qed(mol))
            mws.append(Descriptors.MolWt(mol))

    n_valid = len(valid_canon)
    unique_valid = set(valid_canon)
    n_unique = len(unique_valid)
    n_novel = sum(1 for smi in unique_valid if smi not in train_canonical_set)

    return {
        "validity": n_valid / n_samples,
        "uniqueness": n_unique / max(n_valid, 1),
        "novelty": n_novel / max(n_unique, 1),
        "mean_qed": float(np.mean(qeds)) if qeds else 0.0,
        "mean_mw": float(np.mean(mws)) if mws else 0.0,
    }

def parse_args():
    parser = argparse.ArgumentParser(description="Pre-train SMILESPrior GRU on ZINC250k.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit dataset size (useful for CPU smoke test)")
    parser.add_argument("--eval-samples", type=int, default=500, help="Number of molecules sampled per epoch for metrics")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/prior.pt")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SMILESPrior on device: {device}")

    smiles_list = load_zinc_smiles(max_samples=args.max_samples, seed=args.seed)

    tokenizer = SMILESTokenizer().fit(smiles_list)
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    val_size = max(1, int(0.05 * len(smiles_list)))
    val_smiles = smiles_list[:val_size]
    train_smiles = smiles_list[val_size:]

    train_canon_set = set()
    for smi in train_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            train_canon_set.add(Chem.MolToSmiles(mol, canonical=True))

    train_ds = SMILESDataset(train_smiles, tokenizer)
    val_ds = SMILESDataset(val_smiles, tokenizer)
    collate_fn = make_collate_fn(tokenizer.pad_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    model = SMILESPrior(
        vocab_size=tokenizer.vocab_size,
        pad_idx=tokenizer.pad_idx,
        emb_dim=128,
        hidden_dim=512,
        num_layers=3,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    best_val_loss = float("inf")
    history = []

    print(
        f"\n{'Epoch':5s} | {'Train NLL':9s} | {'Val NLL':7s} | "
        f"{'Valid%':6s} | {'Uniq%':6s} | {'Nov%':6s} | {'QED':5s} | {'Time':6s}"
    )
    print("-" * 74)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = model.nll_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        train_loss = running_loss / max(len(train_loader), 1)
        val_loss = evaluate_validation_loss(model, val_loader, device)
        gen_metrics = evaluate_generation(
            model,
            tokenizer,
            train_canon_set,
            n_samples=args.eval_samples,
            device=device,
        )
        elapsed = time.time() - t0
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **gen_metrics,
        }
        history.append(epoch_record)

        print(
            f"{epoch:5d} | {train_loss:9.4f} | {val_loss:7.4f} | "
            f"{gen_metrics['validity']*100:5.1f}% | "
            f"{gen_metrics['uniqueness']*100:5.1f}% | "
            f"{gen_metrics['novelty']*100:5.1f}% | "
            f"{gen_metrics['mean_qed']:5.3f} | {elapsed:5.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.get_config(),
                    "tokenizer": tokenizer.to_dict(),
                    "best_val_loss": best_val_loss,
                    "best_gen_metrics": gen_metrics,
                    "history": history,
                },
                args.checkpoint,
            )

    print(f"\nBest Val NLL: {best_val_loss:.4f} | Saved Prior checkpoint to {args.checkpoint}")

if __name__ == "__main__":
    main()