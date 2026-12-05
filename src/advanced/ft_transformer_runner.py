#!/usr/bin/env python
"""
ft_transformer_runner.py
------------------------
FT-Transformer (Gorishniy et al., NeurIPS 2021) for the divorce task,
implemented directly in PyTorch.

Runs in its own process (never imports xgboost / lightgbm / catboost) because
of the torch + xgboost libomp SIGSEGV documented in src/tabnet_runner.py.

Protocol mirrors TabNet: a stratified 15% internal validation split of the
development set is used for early stopping and to select one of three
candidate configurations; the selected model is evaluated once on the test
set.

Run:  python -m src.advanced.ft_transformer_runner
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "6")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from torch import nn  # noqa: E402

from .. import data_preprocessing as dp  # noqa: E402
from ..utils import RANDOM_SEED, compute_full_metrics  # noqa: E402
from .common import ADV_MODELS, ADV_PRED, ADV_TABLES, load_split, logger, save  # noqa: E402

torch.set_num_threads(6)

CONFIGS = [
    dict(d_token=64, n_layers=2, n_heads=8, attn_dropout=0.1, ffn_dropout=0.1, lr=3e-4, weight_decay=1e-5, batch_size=512),
    dict(d_token=96, n_layers=3, n_heads=8, attn_dropout=0.15, ffn_dropout=0.15, lr=1e-4, weight_decay=1e-5, batch_size=256),
    dict(d_token=32, n_layers=2, n_heads=4, attn_dropout=0.05, ffn_dropout=0.05, lr=1e-3, weight_decay=1e-4, batch_size=512),
]
MAX_EPOCHS, PATIENCE = 100, 12


class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_cards, d_token, n_layers, n_heads, attn_dropout, ffn_dropout):
        super().__init__()
        self.num_w = nn.Parameter(torch.empty(n_num, d_token))
        self.num_b = nn.Parameter(torch.empty(n_num, d_token))
        nn.init.kaiming_uniform_(self.num_w, a=5 ** 0.5)
        nn.init.kaiming_uniform_(self.num_b, a=5 ** 0.5)
        self.register_buffer("cat_offsets", torch.tensor(np.r_[0, np.cumsum(cat_cards)[:-1]], dtype=torch.long))
        self.cat_emb = nn.Embedding(int(sum(cat_cards)), d_token)
        self.cat_b = nn.Parameter(torch.zeros(len(cat_cards), d_token))
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        layer = nn.TransformerEncoderLayer(d_token, n_heads, dim_feedforward=int(d_token * 4 / 3), dropout=ffn_dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        layer.self_attn.dropout = attn_dropout
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x_num, x_cat):
        t_num = x_num.unsqueeze(-1) * self.num_w + self.num_b
        t_cat = self.cat_emb(x_cat + self.cat_offsets) + self.cat_b
        tok = torch.cat([self.cls.expand(x_num.shape[0], -1, -1), t_num, t_cat], dim=1)
        return self.head(self.encoder(tok)[:, 0]).squeeze(-1)


def _encode(X_fit, *others):
    num, cat = dp.NUMERIC_FEATURES, dp.CATEGORICAL_FEATURES
    mu, sd = X_fit[num].mean(), X_fit[num].std().replace(0, 1)
    cats = {c: {v: i for i, v in enumerate(sorted(X_fit[c].astype(str).unique()))} for c in cat}
    out = []
    for X in (X_fit, *others):
        xn = torch.tensor(((X[num] - mu) / sd).to_numpy(dtype=np.float32))
        xc = torch.tensor(np.stack([X[c].astype(str).map(cats[c]).fillna(0).astype(int).to_numpy() for c in cat], 1), dtype=torch.long)
        out.append((xn, xc))
    return out, [len(cats[c]) for c in cat]


@torch.no_grad()
def _predict(model, xn, xc, bs=4096):
    model.eval()
    return torch.cat([torch.sigmoid(model(xn[i:i + bs], xc[i:i + bs])) for i in range(0, len(xn), bs)]).numpy()


def _train(cfg, tr, va, ytr, yva, cards, seed):
    torch.manual_seed(seed)
    model = FTTransformer(tr[0].shape[1], cards, cfg["d_token"], cfg["n_layers"], cfg["n_heads"], cfg["attn_dropout"], cfg["ffn_dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    lossf = nn.BCEWithLogitsLoss()
    y_t = torch.tensor(ytr, dtype=torch.float32)
    best, best_state, wait, hist = -1, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(y_t), generator=g)
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss = lossf(model(tr[0][b], tr[1][b]), y_t[b])
            loss.backward()
            opt.step()
        auc = roc_auc_score(yva, _predict(model, *va))
        hist.append(auc)
        if auc > best + 1e-5:
            best, wait = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, len(hist)


def main():
    t_all = time.time()
    logger.info("[FT-Transformer] started (isolated torch process)")
    _, X_train, X_test, y_train, y_test = load_split()
    X_tr, X_va, y_tr, y_va = train_test_split(X_train, y_train, test_size=0.15, random_state=RANDOM_SEED, stratify=y_train)
    (tr, va, te), cards = _encode(X_tr, X_va, X_test)
    rows, best = [], None
    for k, cfg in enumerate(CONFIGS):
        t0 = time.time()
        model, val_auc, epochs = _train(cfg, tr, va, y_tr.to_numpy(), y_va.to_numpy(), cards, RANDOM_SEED)
        rows.append({"Config": k + 1, **cfg, "Epochs run": epochs, "Validation ROC-AUC": val_auc, "Seconds": round(time.time() - t0)})
        logger.info(f"   config {k + 1}: val AUC {val_auc:.4f} after {epochs} epochs ({time.time() - t0:.0f}s)")
        if best is None or val_auc > best[1]:
            best = (k, val_auc, model)
    save(pd.DataFrame(rows), "F5_ft_transformer_search")
    k, val_auc, model = best
    p = _predict(model, *te)
    met = compute_full_metrics(y_test.to_numpy(), (p >= 0.5).astype(int), p)
    torch.save(model.state_dict(), ADV_MODELS / "ft_transformer_best.pt")
    pd.DataFrame({"y_true": y_test.to_numpy(), "y_pred": (p >= 0.5).astype(int), "y_proba_divorced": p}, index=X_test.index).to_csv(
        ADV_PRED / "FT_Transformer_test_predictions.csv")
    status = {"best_config": CONFIGS[k], "val_auc": val_auc, "test_metrics": {a: float(b) for a, b in met.items()},
              "seconds": round(time.time() - t_all)}
    (ADV_TABLES / "F5_ft_transformer_status.json").write_text(json.dumps(status, indent=2))
    logger.info(f"[FT-Transformer] test ROC-AUC {met['roc_auc']:.4f} | accuracy {met['accuracy']:.4f}")


if __name__ == "__main__":
    main()
