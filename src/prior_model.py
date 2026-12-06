import re
import torch
import torch.nn as nn
import torch.nn.functional as F

SMILES_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|"
    r"\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

class SMILESTokenizer:
    def __init__(self, vocab: list[str] | None = None):
        if vocab is None:
            self.vocab = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]
        else:
            self.vocab = list(vocab)
        self._rebuild_maps()

    def _rebuild_maps(self):
        self.token_to_idx = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.idx_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}
        self.pad_idx = self.token_to_idx[PAD_TOKEN]
        self.bos_idx = self.token_to_idx[BOS_TOKEN]
        self.eos_idx = self.token_to_idx[EOS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def tokenize(self, smiles: str) -> list[str]:
        return SMILES_REGEX.findall(smiles)

    def fit(self, smiles_list: list[str]) -> "SMILESTokenizer":
        unique_tokens = set()
        for smi in smiles_list:
            unique_tokens.update(self.tokenize(smi))
        self.vocab = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN] + sorted(unique_tokens)
        self._rebuild_maps()
        return self

    def encode(self, smiles: str) -> list[int]:
        tokens = self.tokenize(smiles)
        return (
            [self.bos_idx]
            + [self.token_to_idx[t] for t in tokens]
            + [self.eos_idx]
        )

    def decode(self, token_ids: list[int]) -> str:
        tokens = []
        for idx in token_ids:
            if idx == self.eos_idx:
                break
            if idx in (self.bos_idx, self.pad_idx):
                continue
            tokens.append(self.idx_to_token[int(idx)])
        return "".join(tokens)

    def encode_batch(self, smiles_list: list[str]) -> torch.Tensor:
        encoded = [self.encode(smi) for smi in smiles_list]
        max_len = max(len(seq) for seq in encoded)
        batch = torch.full((len(encoded), max_len), self.pad_idx, dtype=torch.long)
        for i, seq in enumerate(encoded):
            batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return batch

    def to_dict(self) -> dict:
        return {"vocab": self.vocab}

    @classmethod
    def from_dict(cls, data: dict) -> "SMILESTokenizer":
        return cls(vocab=data["vocab"])

class SMILESPrior(nn.Module):
    """3-layer GRU autoregressive SMILES generator (REINVENT architecture)."""

    def __init__(
        self,
        vocab_size: int,
        pad_idx: int = 0,
        emb_dim: int = 128,
        hidden_dim: int = 512,
        num_layers: int = 3,
        dropout: float = 0.1, 
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers>1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embedding(x)
        out, hidden = self.gru(emb, hidden)
        logits = self.head(out)
        return logits, hidden

    def nll_loss(self, seqs: torch.Tensor) -> torch.Tensor:
        """Token-averaged negative log-likelihood for Prior pre-training."""
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        logits, _ = self.forward(x)
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            y.reshape(-1),
            ignore_index=self.pad_idx,
        )

    def log_prob(self, seqs: torch.Tensor) -> torch.Tensor:
        """Sequence-level log-likelihood log P(x) per molecule."""
        x = seqs[:, :-1]
        y = seqs[:, 1:]
        logits, _ = self.forward(x)
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(2, y.unsqueeze(-1)).squeeze(-1)
        mask = (y != self.pad_idx).float()
        return (token_log_probs * mask).sum(dim=1)

    @torch.no_grad()
    def sample(
        self,
        tokenizer: SMILESTokenizer,
        batch_size: int = 64,
        max_len: int = 120,
        temperature: float = 1.0,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, list[str]]:
        """Autoregressively sample SMILES sequences starting from <BOS>."""
        if device is None:
            device = next(self.parameters()).device

        was_training = self.training
        self.eval()

        x = torch.full((batch_size, 1), tokenizer.bos_idx, dtype=torch.long, device=device)
        seqs = [x]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        hidden = None

        for _ in range(max_len):
            logits, hidden = self.forward(x, hidden)
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

            next_tok = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_tok, tokenizer.pad_idx),
                next_tok,
            )
            seqs.append(next_tok)
            finished = finished | (next_tok.squeeze(1) == tokenizer.eos_idx)
            x = next_tok

            if finished.all():
                break

        if was_training:
            self.train()

        seq_tensor = torch.cat(seqs, dim=1)
        smiles_list = [tokenizer.decode(row.tolist()) for row in seq_tensor.cpu()]
        return seq_tensor, smiles_list

    def get_config(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "pad_idx": self.pad_idx,
            "emb_dim": self.emb_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }

if __name__ == "__main__":
    # Local CPU sanity check
    test_smiles = [
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                             # Caffeine
        "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",                    # Diazepam
        "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2",          # Donepezil
        "CC(C)c1cc(C(C)C)c(NC(=O)NS(=O)(=O)c2ccc3c(c2)CCC3)cc1",  # MCC950-like
    ]

    tokenizer = SMILESTokenizer().fit(test_smiles)
    print(f"Vocab size ({tokenizer.vocab_size}): {tokenizer.vocab}")

    for smi in test_smiles:
        reconstructed = tokenizer.decode(tokenizer.encode(smi))
        assert reconstructed == smi, f"Mismatch: {smi} != {reconstructed}"
    print("Round-trip tokenization check: PASSED")

    model = SMILESPrior(vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_idx)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SMILESPrior parameters: {n_params:,}")

    batch = tokenizer.encode_batch(test_smiles)
    loss = model.nll_loss(batch)
    log_p = model.log_prob(batch)
    loss.backward()
    print(f"Initial NLL loss: {loss.item():.4f}")
    print(f"Sequence log_probs shape: {tuple(log_p.shape)} | values: {log_p.detach().numpy().round(2)}")

    sampled_seqs, sampled_smiles = model.sample(tokenizer, batch_size=4, max_len=25)
    print(f"Sampled tensor shape: {tuple(sampled_seqs.shape)}")
    print("Untrained samples (expected gibberish):", sampled_smiles)