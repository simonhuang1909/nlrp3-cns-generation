import argparse
import copy
import os
import random
import time
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

from prior_model import SMILESPrior, SMILESTokenizer
from scoring import MultiObjectiveScorer

RDLogger.DisableLog("rdApp.*")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_prior(checkpoint_path: str, device: torch.device) -> tuple[SMILESPrior, SMILESTokenizer]:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Prior checkpoint not found at '{checkpoint_path}'. "
            "Place your trained prior.pt into checkpoints/prior.pt first."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    tokenizer = SMILESTokenizer.from_dict(ckpt["tokenizer"])
    model = SMILESPrior(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, tokenizer

class ExperienceReplay:
    """Stores top-scoring unique valid molecules to stabilize RL on sparse targets."""

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.memory: dict[str, tuple[str, float]] = {}

    def add(self, smiles_list: list[str], scores: np.ndarray, valid_mask: np.ndarray):
        for smi, sc, is_valid in zip(smiles_list, scores, valid_mask):
            if not is_valid or sc <= 0.0:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            canon = Chem.MolToSmiles(mol, canonical=True)
            prev = self.memory.get(canon)
            if prev is None or sc > prev[1]:
                self.memory[canon] = (smi, float(sc))

        if len(self.memory) > self.max_size:
            top_items = sorted(
                self.memory.items(), key=lambda kv: kv[1][1], reverse=True
            )[: self.max_size]
            self.memory = dict(top_items)

    def sample(self, k: int) -> tuple[list[str], np.ndarray]:
        if not self.memory or k <= 0:
            return [], np.array([], dtype=np.float32)
        items = list(self.memory.values())
        k = min(k, len(items))
        chosen = random.sample(items, k)
        smis = [c[0] for c in chosen]
        scores = np.array([c[1] for c in chosen], dtype=np.float32)
        return smis, scores

def parse_args():
    parser = argparse.ArgumentParser(description="REINVENT RL fine-tuning for NLRP3 CNS design.")
    parser.add_argument("--mode", type=str, default="constrained", choices=["naive", "constrained"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=60.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--replay-size", type=int, default=100)
    parser.add_argument("--replay-batch", type=int, default=16)
    parser.add_argument("--bucket-size", type=int, default=25)
    parser.add_argument("--prior-path", type=str, default="checkpoints/prior.pt")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running REINVENT RL (mode={args.mode}) on device: {device}")

    prior, tokenizer = load_prior(args.prior_path, device)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad = False

    agent = copy.deepcopy(prior).to(device)
    for p in agent.parameters():
        p.requires_grad = True
    agent.train()

    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)

    scorer = MultiObjectiveScorer(
        mode = args.mode,
        device=str(device),
        bucket_size=args.bucket_size,
    )
    replay = ExperienceReplay(max_size=args.replay_size)

    history = []
    t_start = time.time()

    print(
        f"\n{'Step':5s} | {'Loss':8s} | {'Valid%':6s} | {'Uniq%':6s} | "
        f"{'Total':5s} | {'NLRP3':5s} | {'BBB':5s} | {'MPO':5s} | {'SA':5s} | {'QED':5s}"
    )
    print("-" * 86)

    for step in range(1, args.steps + 1):
        #Sample a batch of SMILES from the current Agent
        seqs, smiles_list = agent.sample(
            tokenizer, batch_size=args.batch_size, max_len=120, device=device
        )

        score_dict = scorer.score(smiles_list, apply_diversity=True)
        rewards_np = score_dict["total"]
        valid_mask = score_dict["valid"]

        rewards = torch.tensor(rewards_np, dtype=torch.float32, device=device)

        #Compute REINVENT augmented likelihood loss on sampled batch
        with torch.no_grad():
            prior_logp = prior.log_prob(seqs)
        agent_logp = agent.log_prob(seqs)
        aug_logp = prior_logp + args.sigma * rewards
        sq_errors = (aug_logp - agent_logp) ** 2

        #Combine with Experience Replay batch if available
        if args.replay_batch > 0 and len(replay.memory) > 0:
            rep_smis, rep_scores_np = replay.sample(args.replay_batch)
            rep_seqs = tokenizer.encode_batch(rep_smis).to(device)
            rep_rewards = torch.tensor(rep_scores_np, dtype=torch.float32, device=device)

            with torch.no_grad():
                rep_prior_logp = prior.log_prob(rep_seqs)
            rep_agent_logp = agent.log_prob(rep_seqs)
            rep_aug_logp = rep_prior_logp + args.sigma * rep_rewards
            rep_sq_errors = (rep_aug_logp - rep_agent_logp) ** 2
            sq_errors = torch.cat([sq_errors, rep_sq_errors], dim=0)

        loss = sq_errors.mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=1.0)
        optimizer.step()

        #Update replay buffer after gradient step
        if args.replay_size > 0:
            replay.add(smiles_list, rewards_np, valid_mask)

        #Compute step diagnostics
        valid_smis = [s for s, v in zip(smiles_list, valid_mask) if v]
        n_valid = len(valid_smis)
        validity = n_valid / len(smiles_list)
        uniqueness = len(set(valid_smis)) / max(n_valid, 1)

        if n_valid > 0:
            mean_total = float(rewards_np[valid_mask].mean())
            mean_nlrp3 = float(score_dict["nlrp3"][valid_mask].mean())
            mean_bbb = float(score_dict["bbb"][valid_mask].mean())
            mean_mpo = float(score_dict["cns_mpo"][valid_mask].mean())
            mean_sa = float(score_dict["sa"][valid_mask].mean())
            mean_qed = float(score_dict["qed"][valid_mask].mean())
        else:
            mean_total = mean_nlrp3 = mean_bbb = mean_mpo = mean_sa = mean_qed = 0.0

        n_scaffolds = (
            len(scorer.diversity_filter.counts)
            if scorer.diversity_filter is not None
            else 0
        )

        history.append(
            {
                "step": step,
                "loss": float(loss.item()),
                "validity": validity,
                "uniqueness": uniqueness,
                "total": mean_total,
                "nlrp3": mean_nlrp3,
                "bbb": mean_bbb,
                "cns_mpo": mean_mpo,
                "sa": mean_sa,
                "qed": mean_qed,
                "unique_scaffolds_seen": n_scaffolds,
            }
        )

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"{step:5d} | {loss.item():8.2f} | {validity*100:5.1f}% | "
                f"{uniqueness*100:5.1f}% | {mean_total:5.3f} | {mean_nlrp3:5.3f} | "
                f"{mean_bbb:5.3f} | {mean_mpo:5.3f} | {mean_sa:5.3f} | {mean_qed:5.3f}"
            )

    elapsed = time.time() - t_start

    # Save trained Agent checkpoint and training history
    agent_ckpt_path = f"checkpoints/agent_{args.mode}.pt"
    history_csv_path = f"data/rl_history_{args.mode}.csv"
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "model_config": agent.get_config(),
            "tokenizer": tokenizer.to_dict(),
            "mode": args.mode,
            "rl_args": vars(args),
        },
        agent_ckpt_path,
    )
    pd.DataFrame(history).to_csv(history_csv_path, index=False)

    print(f"\nFinished {args.steps} steps in {elapsed:.1f}s.")
    print(f"Saved Agent checkpoint : {agent_ckpt_path}")
    print(f"Saved RL history CSV   : {history_csv_path}")

if __name__ == "__main__":
    main()