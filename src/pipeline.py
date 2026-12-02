"""
Glasser LOSO brain-age training.

Inputs:
  outputs/new_release_glasser_manifest.csv
  outputs/new_release_glasser_matrices.npz

Locked:
  - 5 LOSO folds, 10 percent val split by person (not by row), seed 13
  - Optuna 30 trials, TPESampler seed 13, one tuning seed
  - remaining searches also save every trial's HPs and train/val/test predictions
  - final seeds [13, 29, 47, 61, 83]
  - train on train only (no train+val refit)
  - age z-scored on train; MAE, R2, Pearson r in years
  - raw Pearson r, no Fisher z
  - global mean pool
  - sparse keep-rate 10/30/50 percent is an Optuna hyperparameter
  - fMRI-only hidden sizes 64 and 128 (no 256)
  - GAT fMRI abs and GAT fMRI signed are separate configs
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
    from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
    _HAS_PYG = True
except ImportError as _e:
    Data = PyGDataLoader = GCNConv = GATConv = global_mean_pool = None
    _HAS_PYG = False
    _PYG_IMPORT_ERROR = _e

import joblib
import optuna
from optuna.samplers import TPESampler

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR, LinearSVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SEED_SEARCH = 13
SEEDS_FINAL = [13, 29, 47, 61, 83]
OPTUNA_TRIALS = 30
MAX_EPOCHS = 200
PATIENCE = 20
N_PARCELS = 356
VAL_FRACTION = 0.10
SMRI_PER_PARCEL = 8
N_FMRI_FEATURES = N_PARCELS * (N_PARCELS - 1) // 2
SMRI_NONFEATURE = {"smri_source", "smri_match_level"}
# parcel-major order in the Glasser builder
_EXPECTED_SMRI_METRICS = [
    "surfarea", "grayvol", "thickavg", "thickstd",
    "meancurv", "gauscurv", "foldind", "curvind",
]
SPARSE_PCTS = (0.10, 0.30, 0.50)
HP_SKIP = {"top_pct", "gat_edge_value"}

SMOKE_OPTUNA_TRIALS = 2
SMOKE_SEEDS = [13]
SMOKE_FOLDS = [0]
SMOKE_MAX_EPOCHS = 3
SMOKE_PATIENCE = 3
SMOKE_SINGLE_CONFIG = "GAT-smri_nodes-smri_cosine_adj-full"

BATCH_MLP = 256
# A100 40GB: identity-node GAT with 356 parcels OOMs at 64.
BATCH_GRAPH_FULL = 8
BATCH_GRAPH_SPARSE = 8
BATCH_OVERRIDES = {}
# fMRI identity graphs already drop hidden 256; keep this empty unless a config OOMs
HIDDEN_OVERRIDES = {}

PERM_N = 1000


@dataclass
class Context:
    age: np.ndarray
    flat_signed: np.ndarray
    smri_features: np.ndarray
    A_signed: np.ndarray
    A_abs: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    study_arr: np.ndarray
    folds: dict
    studies: list
    device: torch.device
    optuna_trials: int
    seeds: list
    fold_keys: list
    max_epochs: int
    patience: int
    smoke: bool
    results_dir: Path
    n_parcels: int = N_PARCELS


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _select_device(device: Optional[str]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _match_sparse_pct(value) -> float:
    v = float(value)
    return min(SPARSE_PCTS, key=lambda x: abs(x - v))


def make_person_keys(study_arr, subjects):
    return np.array([f"{st}|{su}" for st, su in zip(study_arr, subjects)], dtype=object)


def make_loso_folds(study_arr, subjects, random_state=SEED_SEARCH, val_fraction=VAL_FRACTION):
    """Leave one study out. Val is 10 percent of people in the other studies."""
    studies = sorted(np.unique(study_arr).tolist())
    all_idx = np.arange(len(study_arr))
    person_keys = make_person_keys(study_arr, subjects)
    folds = {}
    for k, held_out in enumerate(studies):
        test_idx = all_idx[study_arr == held_out]
        pool_idx = all_idx[study_arr != held_out]
        pool_people = person_keys[pool_idx]
        pool_study = study_arr[pool_idx]
        unique_people, first = np.unique(pool_people, return_index=True)
        person_study = pool_study[first]
        try:
            tr_people, va_people = train_test_split(
                unique_people,
                test_size=val_fraction,
                stratify=person_study,
                random_state=random_state,
            )
        except ValueError:
            tr_people, va_people = train_test_split(
                unique_people,
                test_size=val_fraction,
                random_state=random_state,
            )
        tr_set = set(tr_people.tolist())
        va_set = set(va_people.tolist())
        train_idx = pool_idx[np.array([p in tr_set for p in pool_people])]
        val_idx = pool_idx[np.array([p in va_set for p in pool_people])]
        if set(train_idx).intersection(val_idx) or set(train_idx).intersection(test_idx) or set(val_idx).intersection(test_idx):
            raise RuntimeError("fold indices overlap")
        if len(train_idx) + len(val_idx) + len(test_idx) != len(all_idx):
            raise RuntimeError("fold indices do not cover all rows")
        folds[k] = {
            "test_study": held_out,
            "train_idx": np.asarray(train_idx, dtype=int),
            "val_idx": np.asarray(val_idx, dtype=int),
            "test_idx": np.asarray(test_idx, dtype=int),
        }
    return studies, folds


def _rows_for_idx(ctx, idx):
    return [
        {
            "study": str(ctx.study_arr[i]),
            "subject": str(ctx.subjects[i]),
            "session": str(ctx.sessions[i]),
        }
        for i in idx
    ]


def write_splits(ctx: Context) -> Path:
    payload = {"val_fraction": VAL_FRACTION, "random_state": SEED_SEARCH, "folds": []}
    for k in sorted(ctx.folds.keys()):
        f = ctx.folds[k]
        payload["folds"].append({
            "fold": int(k),
            "test_study": str(f["test_study"]),
            "n_train": int(len(f["train_idx"])),
            "n_val": int(len(f["val_idx"])),
            "n_test": int(len(f["test_idx"])),
            "train": _rows_for_idx(ctx, f["train_idx"]),
            "val": _rows_for_idx(ctx, f["val_idx"]),
            "test": _rows_for_idx(ctx, f["test_idx"]),
        })
    path = ctx.results_dir / "splits.json"
    if path.exists():
        return path
    _atomic_write_json(payload, path)
    return path


def load_context(project_root, *, smoke: bool = False, device: Optional[str] = None,
                 results_dir: Optional[Path] = None) -> Context:
    project_root = Path(project_root)
    out_dir = project_root / "outputs"
    if not (out_dir / "new_release_glasser_manifest.csv").exists():
        raise FileNotFoundError(
            f"missing {out_dir / 'new_release_glasser_manifest.csv'}"
        )

    manifest_path = out_dir / "new_release_glasser_manifest.csv"
    matrices_path = out_dir / "new_release_glasser_matrices.npz"
    manifest = pd.read_csv(manifest_path, low_memory=False, dtype={"subject": str, "session": str})

    data = np.load(matrices_path, allow_pickle=True)
    A_signed_raw = data["A_signed"] if "A_signed" in data.files else data["A_pearson"]
    A_abs_raw = data["A_abs"] if "A_abs" in data.files else np.abs(A_signed_raw)
    subject_index_raw = data["subject_index"]

    manifest_keys = (
        manifest["study"].astype(str) + "|"
        + manifest["subject"].astype(str) + "|"
        + manifest["session"].astype(str)
    ).to_numpy()
    npz_keys = np.asarray([str(s) for s in subject_index_raw])
    if len(manifest_keys) != len(npz_keys):
        raise RuntimeError(
            f"length mismatch: manifest={len(manifest_keys)} npz={len(npz_keys)}"
        )
    if len(set(manifest_keys)) != len(manifest_keys):
        raise RuntimeError("duplicate study|subject|session in the manifest")
    if len(set(npz_keys)) != len(npz_keys):
        raise RuntimeError("duplicate keys in the npz subject_index")

    if not np.array_equal(manifest_keys, npz_keys):
        lookup = {k: i for i, k in enumerate(npz_keys)}
        missing = [k for k in manifest_keys if k not in lookup]
        if missing:
            raise RuntimeError(f"manifest keys missing from npz, e.g. {missing[:3]}")
        order = np.array([lookup[k] for k in manifest_keys], dtype=int)
        A_signed = A_signed_raw[order].astype(np.float32)
        A_abs = A_abs_raw[order].astype(np.float32)
        X_smri = data["X_smri"][order].astype(np.float32) if "X_smri" in data.files else None
    else:
        A_signed = A_signed_raw.astype(np.float32)
        A_abs = A_abs_raw.astype(np.float32)
        X_smri = data["X_smri"].astype(np.float32) if "X_smri" in data.files else None

    if A_signed.shape[1:] != (N_PARCELS, N_PARCELS):
        raise RuntimeError(f"expected {(N_PARCELS, N_PARCELS)} got {A_signed.shape}")
    if not np.allclose(A_signed, A_signed.transpose(0, 2, 1), atol=1e-5):
        raise RuntimeError("A_signed is not symmetric")
    diag = np.arange(N_PARCELS)
    A_signed[:, diag, diag] = 1.0
    A_abs[:, diag, diag] = 1.0
    if not np.allclose(A_abs, np.abs(A_signed), atol=1e-5):
        raise RuntimeError("A_abs must equal abs(A_signed)")

    smri_cols = [
        c for c in manifest.columns
        if c.startswith("smri_") and c not in SMRI_NONFEATURE
    ]
    if X_smri is not None:
        if X_smri.shape[1:] != (N_PARCELS, SMRI_PER_PARCEL):
            raise RuntimeError(f"X_smri shape {X_smri.shape}")
        smri_features = X_smri.reshape(len(manifest), -1)
    else:
        if len(smri_cols) != N_PARCELS * SMRI_PER_PARCEL:
            raise RuntimeError(
                f"expected {N_PARCELS * SMRI_PER_PARCEL} sMRI cols, got {len(smri_cols)}"
            )
        first8 = [c.rsplit("_", 1)[1] for c in smri_cols[:8]]
        if first8 != _EXPECTED_SMRI_METRICS:
            raise RuntimeError(f"sMRI columns not parcel-major; first 8 {first8}")
        smri_features = manifest[smri_cols].to_numpy(dtype=np.float32)

    iu = np.triu_indices(N_PARCELS, k=1)
    flat_signed = A_signed[:, iu[0], iu[1]].astype(np.float32)
    age = manifest["meta_age"].to_numpy(dtype=float)
    subjects = manifest["subject"].astype(str).to_numpy()
    sessions = manifest["session"].astype(str).to_numpy()
    study_arr = manifest["study"].astype(str).to_numpy()

    if not np.isfinite(age).all():
        raise RuntimeError("non-finite age")
    if not np.isfinite(flat_signed).all():
        raise RuntimeError("non-finite fMRI values")
    if not np.isfinite(smri_features).all():
        raise RuntimeError("non-finite sMRI values")

    studies, folds = make_loso_folds(study_arr, subjects)

    dev = _select_device(device)
    if results_dir is None:
        results_dir = out_dir / ("results_smoke" if smoke else "results")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    ctx = Context(
        age=age, flat_signed=flat_signed, smri_features=smri_features,
        A_signed=A_signed, A_abs=A_abs, subjects=subjects, sessions=sessions,
        study_arr=study_arr, folds=folds, studies=studies, device=dev,
        optuna_trials=SMOKE_OPTUNA_TRIALS if smoke else OPTUNA_TRIALS,
        seeds=SMOKE_SEEDS if smoke else SEEDS_FINAL,
        fold_keys=SMOKE_FOLDS if smoke else list(folds.keys()),
        max_epochs=SMOKE_MAX_EPOCHS if smoke else MAX_EPOCHS,
        patience=SMOKE_PATIENCE if smoke else PATIENCE,
        smoke=smoke, results_dir=results_dir,
    )
    write_splits(ctx)
    return ctx


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_\-]", "_", s)


def seed_everything(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def fit_age_scaler(ctx, train_idx):
    a = ctx.age[train_idx]
    std = float(a.std() if a.std() > 0 else 1.0)
    return float(a.mean()), std


def z_age(a, mean, std):
    return (a - mean) / std


def inv_age(z, mean, std):
    return z * std + mean


def regression_metrics(y_true_years, y_pred_years):
    y_true = np.asarray(y_true_years, dtype=float)
    y_pred = np.asarray(y_pred_years, dtype=float)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    try:
        r2 = float(r2_score(y_true, y_pred))
    except Exception:
        r2 = float("nan")
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = float("nan")
    return mae, r2, r


def topk_columns(X_train, top_pct):
    """Train-fold columns with the largest mean |value|. Used for tabular sparse fMRI."""
    mean_abs = np.mean(np.abs(X_train), axis=0)
    n_keep = max(1, int(math.ceil(float(top_pct) * X_train.shape[1])))
    n_keep = min(n_keep, X_train.shape[1])
    return np.argpartition(-mean_abs, n_keep - 1)[:n_keep]


def per_subject_topk_edge_mask(A, top_pct, n_parcels=N_PARCELS):
    iu = np.triu_indices(n_parcels, k=1)
    vals = np.abs(A[iu[0], iu[1]])
    k = max(1, int(math.ceil(float(top_pct) * len(vals))))
    if k >= len(vals):
        top_idx = np.arange(len(vals))
    else:
        top_idx = np.argpartition(-vals, k - 1)[:k]
    M = np.zeros((n_parcels, n_parcels), dtype=bool)
    M[iu[0][top_idx], iu[1][top_idx]] = True
    M[iu[1][top_idx], iu[0][top_idx]] = True
    np.fill_diagonal(M, True)
    return M


def _edge_index_from_mask(mask):
    rr, cc = np.nonzero(mask)
    return np.stack([rr, cc], axis=0).astype(np.int64)


def within_subject_cosine_adj(smri_vec, n_parcels=N_PARCELS):
    """Cosine similarity of the 8 sMRI metrics across 356 parcels, one person."""
    R = np.asarray(smri_vec, dtype=np.float64).reshape(n_parcels, SMRI_PER_PARCEL)
    mu = R.mean(axis=0, keepdims=True)
    sd = R.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Rs = (R - mu) / sd
    norm = np.linalg.norm(Rs, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    U = Rs / norm
    C = U @ U.T
    np.fill_diagonal(C, 1.0)
    return C.astype(np.float32)


def build_tabular(ctx, idx, modality, top_cols=None):
    fmri = ctx.flat_signed[idx]
    smri = ctx.smri_features[idx]
    if modality == "fmri-full":
        return fmri
    if modality == "fmri-top10":
        if top_cols is None:
            raise ValueError("top_cols required for fmri-top10")
        out = np.zeros_like(fmri)
        out[:, top_cols] = fmri[:, top_cols]
        return out
    if modality == "smri":
        return smri
    if modality == "multimodal-full":
        return np.concatenate([fmri, smri], axis=1)
    if modality == "multimodal-top10":
        if top_cols is None:
            raise ValueError("top_cols required for multimodal-top10")
        out = np.zeros_like(fmri)
        out[:, top_cols] = fmri[:, top_cols]
        return np.concatenate([out, smri], axis=1)
    raise ValueError(f"unknown modality: {modality}")


def build_graph_dataset(ctx, idx, node_kind, adj_kind, top_pct, model_type,
                        age_mean, age_std, *, node_scaler=None,
                        gat_edge_value="abs"):
    """Build PyG graphs on CPU. The training loop moves one batch to the GPU."""
    if not _HAS_PYG:
        raise ImportError(
            "torch_geometric is required for GNN configs "
            f"(original error: {_PYG_IMPORT_ERROR})"
        )
    n = ctx.n_parcels
    data_list = []
    use_full = float(top_pct) >= 1.0 - 1e-12

    for i in idx:
        if node_kind == "identity_nodes":
            x = np.eye(n, dtype=np.float32)
        elif node_kind == "smri_nodes":
            v = ctx.smri_features[i:i + 1]
            if node_scaler is not None:
                v = node_scaler.transform(v)
            x = v.reshape(n, SMRI_PER_PARCEL).astype(np.float32)
        else:
            raise ValueError(node_kind)

        edge_weight = None
        edge_attr = None

        if adj_kind == "fmri_adj":
            if model_type == "GCN":
                A_w = ctx.A_abs[i].astype(np.float32)
                mask = (
                    np.ones((n, n), dtype=bool) if use_full
                    else per_subject_topk_edge_mask(A_w, top_pct, n)
                )
                edge_index = _edge_index_from_mask(mask)
                edge_weight = A_w[edge_index[0], edge_index[1]].astype(np.float32)
            elif model_type == "GAT":
                A_signed_i = ctx.A_signed[i].astype(np.float32)
                mask = (
                    np.ones((n, n), dtype=bool) if use_full
                    else per_subject_topk_edge_mask(A_signed_i, top_pct, n)
                )
                edge_index = _edge_index_from_mask(mask)
                A_val = ctx.A_abs[i].astype(np.float32) if gat_edge_value == "abs" else A_signed_i
                edge_attr = A_val[edge_index[0], edge_index[1]].reshape(-1, 1).astype(np.float32)
            else:
                raise ValueError(model_type)

        elif adj_kind == "smri_cosine_adj":
            C = within_subject_cosine_adj(ctx.smri_features[i], n)
            C_abs = np.abs(C).astype(np.float32)
            mask = (
                np.ones((n, n), dtype=bool) if use_full
                else per_subject_topk_edge_mask(C, top_pct, n)
            )
            edge_index = _edge_index_from_mask(mask)
            val = C_abs[edge_index[0], edge_index[1]].astype(np.float32)
            if model_type == "GCN":
                edge_weight = val
            elif model_type == "GAT":
                edge_attr = val.reshape(-1, 1)
            else:
                raise ValueError(model_type)
        else:
            raise ValueError(adj_kind)

        d = Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index),
            y=torch.tensor([z_age(ctx.age[i], age_mean, age_std)], dtype=torch.float32),
        )
        if edge_weight is not None:
            d.edge_weight = torch.from_numpy(edge_weight)
        if edge_attr is not None:
            d.edge_attr = torch.from_numpy(edge_attr)
        data_list.append(d)

    return data_list


class MLPRegressor(nn.Module):
    def __init__(self, in_dim, hidden, n_layers, dropout):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GCNRegressor(nn.Module):
    def __init__(self, in_dim, hidden, n_layers, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers)])
        self.dropout = dropout
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, edge_index, batch, edge_weight=None):
        h = self.proj(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_weight=edge_weight)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        g = global_mean_pool(h, batch)
        return self.head(g).squeeze(-1)


class GATRegressor(nn.Module):
    def __init__(self, in_dim, hidden, n_layers, heads, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([
            GATConv(hidden, hidden, heads=heads, concat=False, dropout=dropout,
                    edge_dim=1, add_self_loops=False)
            for _ in range(n_layers)
        ])
        self.dropout = dropout
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, edge_index, batch, edge_attr):
        h = self.proj(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr=edge_attr)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        g = global_mean_pool(h, batch)
        return self.head(g).squeeze(-1)


def _mlp_pass(model, X, y, age_mean, age_std, batch_size, device,
              training=False, optimizer=None, scaler=None):
    losses, preds_z, truths_z = [], [], []
    n = X.shape[0]
    order = np.arange(n)
    if training:
        np.random.shuffle(order)
    for start in range(0, n, batch_size):
        sl = order[start:start + batch_size]
        xb = torch.from_numpy(X[sl]).to(device, non_blocking=True)
        yb = torch.from_numpy(y[sl]).to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        else:
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    pred = model(xb)
                    loss = F.mse_loss(pred, yb)
        losses.append(float(loss.detach().cpu()))
        preds_z.append(pred.detach().float().cpu().numpy())
        truths_z.append(yb.detach().float().cpu().numpy())
    preds_z = np.concatenate(preds_z)
    truths_z = np.concatenate(truths_z)
    mae, _, _ = regression_metrics(inv_age(truths_z, age_mean, age_std),
                                   inv_age(preds_z, age_mean, age_std))
    return float(np.mean(losses)), mae, preds_z


def _graph_pass(model, loader, age_mean, age_std, device,
                training=False, optimizer=None, scaler=None, model_type="GCN"):
    losses, preds_z, truths_z = [], [], []
    use_amp = (device.type == "cuda") and (model_type != "GAT")
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if model_type == "GCN":
                    pred = model(batch.x, batch.edge_index, batch.batch,
                                 edge_weight=getattr(batch, "edge_weight", None))
                else:
                    pred = model(batch.x, batch.edge_index, batch.batch,
                                 edge_attr=batch.edge_attr)
                loss = F.mse_loss(pred, batch.y)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        else:
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    if model_type == "GCN":
                        pred = model(batch.x, batch.edge_index, batch.batch,
                                     edge_weight=getattr(batch, "edge_weight", None))
                    else:
                        pred = model(batch.x, batch.edge_index, batch.batch,
                                     edge_attr=batch.edge_attr)
                    loss = F.mse_loss(pred, batch.y)
        losses.append(float(loss.detach().cpu()))
        preds_z.append(pred.detach().float().cpu().numpy())
        truths_z.append(batch.y.detach().float().cpu().numpy())
    preds_z = np.concatenate(preds_z)
    truths_z = np.concatenate(truths_z)
    mae, _, _ = regression_metrics(inv_age(truths_z, age_mean, age_std),
                                   inv_age(preds_z, age_mean, age_std))
    return float(np.mean(losses)), mae, preds_z


def train_neural(ctx, model, train_iter, val_iter, age_mean, age_std,
                 lr, weight_decay, model_type="MLP"):
    device = ctx.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda" and model_type != "GAT"))
    best_val_mae, best_state, best_epoch, bad = float("inf"), None, -1, 0
    history = []
    for epoch in range(1, ctx.max_epochs + 1):
        model.train()
        if model_type == "MLP":
            X_tr, y_tr, bs = train_iter
            tr_loss, tr_mae, _ = _mlp_pass(model, X_tr, y_tr, age_mean, age_std, bs,
                                           device, training=True,
                                           optimizer=optimizer, scaler=scaler)
        else:
            tr_loss, tr_mae, _ = _graph_pass(model, train_iter, age_mean, age_std, device,
                                             training=True, optimizer=optimizer,
                                             scaler=scaler, model_type=model_type)
        model.eval()
        if model_type == "MLP":
            X_val, y_val, bs = val_iter
            va_loss, va_mae, _ = _mlp_pass(model, X_val, y_val, age_mean, age_std, bs,
                                           device, training=False)
        else:
            va_loss, va_mae, _ = _graph_pass(model, val_iter, age_mean, age_std, device,
                                             training=False, model_type=model_type)
        history.append({"epoch": epoch, "train_loss_z": tr_loss, "val_loss_z": va_loss,
                        "train_mae_years": tr_mae, "val_mae_years": va_mae})
        if va_mae < best_val_mae:
            best_val_mae = va_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= ctx.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_mae, best_epoch, history


def _predict_mlp(ctx, model, X, batch_size):
    model.eval()
    out = []
    for start in range(0, X.shape[0], batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(ctx.device, non_blocking=True)
        with torch.no_grad():
            with torch.amp.autocast(device_type=ctx.device.type, enabled=(ctx.device.type == "cuda")):
                out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def _predict_graph(ctx, model, loader, model_type):
    model.eval()
    out = []
    for batch in loader:
        batch = batch.to(ctx.device, non_blocking=True)
        with torch.no_grad():
            with torch.amp.autocast(device_type=ctx.device.type,
                                    enabled=(ctx.device.type == "cuda" and model_type != "GAT")):
                if model_type == "GCN":
                    pred = model(batch.x, batch.edge_index, batch.batch,
                                 edge_weight=getattr(batch, "edge_weight", None))
                else:
                    pred = model(batch.x, batch.edge_index, batch.batch,
                                 edge_attr=batch.edge_attr)
        out.append(pred.float().cpu().numpy())
    return np.concatenate(out)


def _stem(config, fold, seed):
    return f"{safe_name(config)}__fold{fold}__seed{seed}"


def paths_for(ctx, config, fold, seed, neural=True):
    base = ctx.results_dir
    stem = _stem(config, fold, seed)
    return {
        "curves": base / f"{stem}__curves.csv",
        "metrics": base / f"{stem}__metrics.csv",
        "preds": base / f"{stem}__preds.csv",
        "model": base / (f"{stem}__model.pt" if neural else f"{stem}__model.joblib"),
        "scaler": base / f"{stem}__scaler.joblib",
        "age_scaler": base / f"{stem}__age_scaler.json",
    }


def params_path(ctx, config, fold):
    return ctx.results_dir / f"{safe_name(config)}__fold{fold}__params.json"


def optuna_history_path(ctx, config, fold):
    return ctx.results_dir / f"{safe_name(config)}__fold{fold}__optuna_trials.csv"


def optuna_preds_path(ctx, config, fold):
    return ctx.results_dir / f"{safe_name(config)}__fold{fold}__optuna_preds.csv"


def _make_optuna_recorder(ctx, config, fold, test_study):
    """Write every Optuna trial: chosen HPs, val MAE, and train/val/test ages.

    Optuna still picks the winner from val MAE only. Test preds are stored for
    later HP plots; they are not used to choose hyperparameters.
    """
    trial_rows = []
    pred_frames = []

    def record(trial, val_mae, pred_by_split, extra=None):
        rec = {
            "config": config,
            "fold": int(fold),
            "test_study": test_study,
            "trial": int(trial.number),
            "val_mae": float(val_mae),
            "params_json": json.dumps(_jsonable(dict(trial.params))),
        }
        for key, val in trial.params.items():
            rec[f"hp_{key}"] = val
        if extra:
            for key, val in extra.items():
                rec[key] = val.item() if hasattr(val, "item") else val
        trial_rows.append(rec)
        for split_name, idx, pred_years in pred_by_split:
            idx = np.asarray(idx, dtype=int)
            pred_frames.append(pd.DataFrame({
                "config": config,
                "fold": int(fold),
                "test_study": test_study,
                "trial": int(trial.number),
                "split": split_name,
                "study": ctx.study_arr[idx],
                "subject": ctx.subjects[idx],
                "session": ctx.sessions[idx],
                "true_age": ctx.age[idx].astype(float),
                "pred_age": np.asarray(pred_years, dtype=float),
            }))
        _atomic_write_csv(pd.DataFrame(trial_rows), optuna_history_path(ctx, config, fold))
        if pred_frames:
            _atomic_write_csv(
                pd.concat(pred_frames, ignore_index=True),
                optuna_preds_path(ctx, config, fold),
            )

    return record


def seed_done(ctx, config, fold, seed, neural):
    p = paths_for(ctx, config, fold, seed, neural=neural)
    needed = ["metrics", "preds", "model", "age_scaler"]
    if neural:
        needed.append("curves")
    if not all(p[k].exists() for k in needed):
        return False
    if not ctx.smoke:
        cached = load_params(ctx, config, fold)
        if cached is None:
            return False
    return True


def _atomic_replace(tmp, path):
    """Rename tmp into place. Unique tmp names so parallel workers cannot clash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(tmp, path)
    except FileNotFoundError:
        if path.exists():
            if os.path.exists(tmp):
                os.remove(tmp)
            return
        raise


def _atomic_write_csv(df, path):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    _atomic_replace(tmp, path)


def _atomic_write_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f)
    _atomic_replace(tmp, path)


def save_params(ctx, config, fold, best_params, best_value):
    _atomic_write_json(
        {
            "config": config,
            "fold": int(fold),
            "best_params": _jsonable(best_params),
            "best_value": float(best_value),
            "smoke": bool(ctx.smoke),
            "optuna_trials": int(ctx.optuna_trials),
            "max_epochs": int(ctx.max_epochs),
        },
        params_path(ctx, config, fold),
    )


def load_params(ctx, config, fold):
    p = params_path(ctx, config, fold)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            cached = json.load(f)
    except Exception:
        return None
    if cached.get("smoke") and not ctx.smoke:
        return None
    if not ctx.smoke:
        if int(cached.get("optuna_trials", -1)) != OPTUNA_TRIALS:
            return None
        if int(cached.get("max_epochs", -1)) != MAX_EPOCHS:
            return None
    return cached


def save_seed_outputs(ctx, *, config, family, model, modality, modality_class,
                      fold, test_study, seed, best_params, best_epoch,
                      train_metrics, val_metrics, test_metrics,
                      n_train, n_val, n_test, elapsed_s,
                      pred_by_split, model_obj=None, feature_scaler=None,
                      age_mean=None, age_std=None, curves=None, neural=True):
    p = paths_for(ctx, config, fold, seed, neural=neural)

    if model_obj is not None:
        if hasattr(model_obj, "state_dict"):
            torch.save(model_obj.state_dict(), p["model"])
        else:
            joblib.dump(model_obj, p["model"])
    if feature_scaler is not None:
        joblib.dump(feature_scaler, p["scaler"])
    _atomic_write_json({"age_mean": float(age_mean), "age_std": float(age_std)}, p["age_scaler"])

    if curves:
        rows = [{"config": config, "fold": fold, "seed": seed, **h} for h in curves]
        _atomic_write_csv(pd.DataFrame(rows), p["curves"])

    pred_rows = []
    for split_name, idx, pred_years in pred_by_split:
        idx = np.asarray(idx, dtype=int)
        pred_rows.append(pd.DataFrame({
            "config": config, "fold": fold, "test_study": test_study, "seed": seed,
            "split": split_name,
            "study": ctx.study_arr[idx],
            "subject": ctx.subjects[idx],
            "session": ctx.sessions[idx],
            "true_age": ctx.age[idx].astype(float),
            "pred_age": np.asarray(pred_years, dtype=float),
        }))
    _atomic_write_csv(pd.concat(pred_rows, ignore_index=True), p["preds"])

    tr_mae, tr_r2, tr_r = train_metrics
    va_mae, va_r2, va_r = val_metrics
    te_mae, te_r2, te_r = test_metrics
    metrics_row = {
        "config": config, "family": family, "model": model, "modality": modality,
        "modality_class": modality_class, "fold": fold, "test_study": test_study, "seed": seed,
        "best_epoch": best_epoch if best_epoch is not None else "",
        "best_params_json": json.dumps(_jsonable(best_params)),
        "train_mae": tr_mae, "val_mae": va_mae, "test_mae": te_mae,
        "train_r2": tr_r2, "val_r2": va_r2, "test_r2": te_r2,
        "train_r": tr_r, "val_r": va_r, "test_r": te_r,
        "n_train": int(n_train), "n_val": int(n_val), "n_test": int(n_test),
        "elapsed_s": float(elapsed_s),
    }
    _atomic_write_csv(pd.DataFrame([metrics_row]), p["metrics"])


TAB_MODALITIES = ["fmri-full", "fmri-top10", "smri", "multimodal-full", "multimodal-top10"]

GRAPH_CONFIGS = [
    ("identity_nodes", "fmri_adj", "full"),
    ("identity_nodes", "fmri_adj", "sparse"),
    ("smri_nodes", "fmri_adj", "full"),
    ("smri_nodes", "fmri_adj", "sparse"),
    ("smri_nodes", "smri_cosine_adj", "full"),
    ("smri_nodes", "smri_cosine_adj", "sparse"),
]


def modality_class_of(node_kind, adj_kind):
    if adj_kind == "smri_cosine_adj":
        return "smri"
    if node_kind == "smri_nodes" and adj_kind == "fmri_adj":
        return "multimodal"
    if node_kind == "identity_nodes" and adj_kind == "fmri_adj":
        return "fmri"
    return "fmri"


def _modality_class_tab(modality):
    if "multimodal" in modality:
        return "multimodal"
    if modality == "smri":
        return "smri"
    return "fmri"


def neural_configs():
    out = []
    for modality in TAB_MODALITIES:
        out.append({"name": f"MLP-{modality}", "model": "MLP", "family": "gpu",
                    "kind": "tab", "modality": modality,
                    "modality_class": _modality_class_tab(modality)})
    for model in ["GCN", "GAT"]:
        for nk, ak, dens in GRAPH_CONFIGS:
            if model == "GAT" and ak == "fmri_adj":
                name = f"GAT-{nk}-{ak}-{dens}-abs"
                gev = "abs"
            elif model == "GAT":
                name = f"GAT-{nk}-{ak}-{dens}"
                gev = "abs"
            else:
                name = f"GCN-{nk}-{ak}-{dens}"
                gev = "abs"
            out.append({"name": name, "model": model, "family": "gpu", "kind": "graph",
                        "node_kind": nk, "adj_kind": ak, "density": dens,
                        "gat_edge_value": gev,
                        "modality_class": modality_class_of(nk, ak)})
    for nk, dens in [("identity_nodes", "full"), ("identity_nodes", "sparse"),
                     ("smri_nodes", "full"), ("smri_nodes", "sparse")]:
        name = f"GAT-{nk}-fmri_adj-{dens}-signed"
        out.append({"name": name, "model": "GAT", "family": "gpu", "kind": "graph",
                    "node_kind": nk, "adj_kind": "fmri_adj", "density": dens,
                    "gat_edge_value": "signed",
                    "modality_class": modality_class_of(nk, "fmri_adj")})
    return out


def cpu_configs():
    out = []
    for model in ["HGB", "RF", "SVR"]:
        for modality in TAB_MODALITIES:
            out.append({"name": f"{model}-{modality}", "model": model, "family": "cpu",
                        "kind": "tab", "modality": modality,
                        "modality_class": _modality_class_tab(modality)})
    return out


def all_configs():
    return cpu_configs() + neural_configs()


def hidden_choices_for(node_kind):
    if node_kind == "identity_nodes":
        return [64, 128]
    return [16, 32]


def mlp_hidden_choices(modality):
    if modality in ("fmri-full", "fmri-top10"):
        return [64, 128]
    return [64, 128, 256]


def graph_batch_for(density):
    return BATCH_GRAPH_FULL if density == "full" else BATCH_GRAPH_SPARSE


def _free_cuda(ctx):
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()


def _tune_or_load(ctx, config, fold, build_study_objective, test_study):
    cached = load_params(ctx, config, fold)
    if cached is not None:
        return cached["best_params"]
    record = _make_optuna_recorder(ctx, config, fold, test_study)
    objective = build_study_objective(record)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=SEED_SEARCH))
    study.optimize(
        objective,
        n_trials=ctx.optuna_trials,
        show_progress_bar=False,
        catch=(RuntimeError,),
    )
    try:
        best_params = _jsonable(study.best_params)
        best_value = float(study.best_value)
    except ValueError as exc:
        raise RuntimeError(f"Optuna produced no usable trial for {config} fold {fold}") from exc
    save_params(ctx, config, fold, best_params, best_value)
    return best_params


def _needs_top_pct(modality):
    return modality.endswith("top10")


def run_tabular(ctx, cfg):
    model = cfg["model"]
    modality = cfg["modality"]
    config = cfg["name"]
    family = "cpu"
    mclass = cfg["modality_class"]
    is_svr = (model == "SVR")
    is_full = modality.endswith("full")

    for k in ctx.fold_keys:
        f = ctx.folds[k]
        tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
        test_study = f["test_study"]
        if all(seed_done(ctx, config, k, s, neural=False) for s in ctx.seeds):
            continue

        am, asd = fit_age_scaler(ctx, tr)
        y_tr_z = z_age(ctx.age[tr], am, asd)
        y_va_years = ctx.age[va]
        y_te_years = ctx.age[te]
        y_tr_years = ctx.age[tr]

        def make_objective(record):
            def objective(trial):
                top_pct = None
                top_cols = None
                if _needs_top_pct(modality):
                    top_pct = trial.suggest_categorical("top_pct", list(SPARSE_PCTS))
                    top_cols = topk_columns(ctx.flat_signed[tr], top_pct)
                X_tr = build_tabular(ctx, tr, modality, top_cols)
                X_va = build_tabular(ctx, va, modality, top_cols)
                X_te = build_tabular(ctx, te, modality, top_cols)
                if is_svr:
                    sc = StandardScaler().fit(X_tr)
                    X_tr_s, X_va_s, X_te_s = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)
                else:
                    X_tr_s, X_va_s, X_te_s = X_tr, X_va, X_te
                if model == "HGB":
                    mdl = HistGradientBoostingRegressor(
                        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                        max_iter=trial.suggest_int("max_iter", 100, 500),
                        max_depth=trial.suggest_int("max_depth", 3, 12),
                        l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 1.0, log=True),
                        min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 50),
                        random_state=SEED_SEARCH)
                elif model == "RF":
                    mdl = RandomForestRegressor(
                        n_estimators=trial.suggest_int("n_estimators", 200, 800),
                        max_depth=trial.suggest_int("max_depth", 4, 30),
                        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
                        max_features=trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
                        n_jobs=-1, random_state=SEED_SEARCH)
                else:
                    if is_full:
                        mdl = LinearSVR(
                            C=trial.suggest_float("C", 0.01, 100.0, log=True),
                            epsilon=trial.suggest_float("epsilon", 0.001, 1.0, log=True),
                            dual="auto", max_iter=5000, random_state=SEED_SEARCH)
                    else:
                        mdl = SVR(
                            C=trial.suggest_float("C", 0.1, 100.0, log=True),
                            epsilon=trial.suggest_float("epsilon", 0.001, 1.0, log=True),
                            kernel="rbf",
                            gamma=trial.suggest_categorical("gamma", ["scale", "auto"]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mdl.fit(X_tr_s, y_tr_z)
                    pred_tr = inv_age(mdl.predict(X_tr_s), am, asd)
                    pred_va = inv_age(mdl.predict(X_va_s), am, asd)
                    pred_te = inv_age(mdl.predict(X_te_s), am, asd)
                val_mae = regression_metrics(y_va_years, pred_va)[0]
                record(
                    trial, val_mae,
                    [("train", tr, pred_tr), ("val", va, pred_va), ("test", te, pred_te)],
                    extra={
                        "train_mae": regression_metrics(y_tr_years, pred_tr)[0],
                        "test_mae": regression_metrics(y_te_years, pred_te)[0],
                    },
                )
                return val_mae
            return objective

        best = _tune_or_load(ctx, config, k, make_objective, test_study)
        hp = {key: val for key, val in best.items() if key not in HP_SKIP}
        top_cols = None
        if _needs_top_pct(modality):
            top_cols = topk_columns(ctx.flat_signed[tr], _match_sparse_pct(best["top_pct"]))
        X_tr = build_tabular(ctx, tr, modality, top_cols)
        X_va = build_tabular(ctx, va, modality, top_cols)
        X_te = build_tabular(ctx, te, modality, top_cols)
        feature_scaler = None
        if is_svr:
            feature_scaler = StandardScaler().fit(X_tr)
            X_tr_s = feature_scaler.transform(X_tr)
            X_va_s = feature_scaler.transform(X_va)
            X_te_s = feature_scaler.transform(X_te)
        else:
            X_tr_s, X_va_s, X_te_s = X_tr, X_va, X_te

        def build_model(seed):
            if model == "HGB":
                return HistGradientBoostingRegressor(**hp, random_state=seed)
            if model == "RF":
                return RandomForestRegressor(**hp, n_jobs=-1, random_state=seed)
            if is_full:
                return LinearSVR(C=hp["C"], epsilon=hp["epsilon"],
                                 dual="auto", max_iter=5000, random_state=seed)
            return SVR(C=hp["C"], epsilon=hp["epsilon"], kernel="rbf", gamma=hp["gamma"])

        cached_fit = None
        for seed in ctx.seeds:
            if seed_done(ctx, config, k, seed, neural=False):
                continue
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if is_svr:
                    if cached_fit is None:
                        mdl = build_model(seed)
                        mdl.fit(X_tr_s, y_tr_z)
                        cached_fit = mdl
                    mdl = cached_fit
                else:
                    mdl = build_model(seed)
                    mdl.fit(X_tr_s, y_tr_z)
                pred_tr = inv_age(mdl.predict(X_tr_s), am, asd)
                pred_va = inv_age(mdl.predict(X_va_s), am, asd)
                pred_te = inv_age(mdl.predict(X_te_s), am, asd)
            save_seed_outputs(
                ctx, config=config, family=family, model=model, modality=modality,
                modality_class=mclass, fold=k, test_study=test_study, seed=seed,
                best_params=best, best_epoch=None,
                train_metrics=regression_metrics(y_tr_years, pred_tr),
                val_metrics=regression_metrics(y_va_years, pred_va),
                test_metrics=regression_metrics(y_te_years, pred_te),
                n_train=len(tr), n_val=len(va), n_test=len(te),
                elapsed_s=time.time() - t0,
                pred_by_split=[
                    ("train", tr, pred_tr),
                    ("val", va, pred_va),
                    ("test", te, pred_te),
                ],
                model_obj=mdl, feature_scaler=feature_scaler,
                age_mean=am, age_std=asd, curves=None, neural=False,
            )


def run_mlp(ctx, cfg):
    modality = cfg["modality"]
    config = cfg["name"]
    mclass = cfg["modality_class"]
    hid_choices = mlp_hidden_choices(modality)
    for k in ctx.fold_keys:
        f = ctx.folds[k]
        tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
        test_study = f["test_study"]
        if all(seed_done(ctx, config, k, s, neural=True) for s in ctx.seeds):
            continue

        am, asd = fit_age_scaler(ctx, tr)
        y_tr_years, y_va_years, y_te_years = ctx.age[tr], ctx.age[va], ctx.age[te]
        bs = BATCH_MLP

        def make_objective(record):
            def objective(trial):
                seed_everything(SEED_SEARCH)
                top_cols = None
                if _needs_top_pct(modality):
                    top_pct = trial.suggest_categorical("top_pct", list(SPARSE_PCTS))
                    top_cols = topk_columns(ctx.flat_signed[tr], top_pct)
                X_tr = build_tabular(ctx, tr, modality, top_cols)
                X_va = build_tabular(ctx, va, modality, top_cols)
                X_te = build_tabular(ctx, te, modality, top_cols)
                sc = StandardScaler().fit(X_tr)
                X_tr_s = sc.transform(X_tr).astype(np.float32)
                X_va_s = sc.transform(X_va).astype(np.float32)
                X_te_s = sc.transform(X_te).astype(np.float32)
                y_tr_z = z_age(ctx.age[tr], am, asd).astype(np.float32)
                y_va_z = z_age(ctx.age[va], am, asd).astype(np.float32)
                hidden = trial.suggest_categorical("hidden", hid_choices)
                n_layers = trial.suggest_int("n_layers", 2, 4)
                dropout = trial.suggest_float("dropout", 0.05, 0.5, log=True)
                lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
                wd = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
                mdl = MLPRegressor(X_tr_s.shape[1], hidden, n_layers, dropout).to(ctx.device)
                mdl, best_val_mae, best_epoch, _ = train_neural(
                    ctx, mdl, (X_tr_s, y_tr_z, bs), (X_va_s, y_va_z, bs), am, asd,
                    lr=lr, weight_decay=wd, model_type="MLP")
                pred_tr = inv_age(_predict_mlp(ctx, mdl, X_tr_s, bs), am, asd)
                pred_va = inv_age(_predict_mlp(ctx, mdl, X_va_s, bs), am, asd)
                pred_te = inv_age(_predict_mlp(ctx, mdl, X_te_s, bs), am, asd)
                record(
                    trial, best_val_mae,
                    [("train", tr, pred_tr), ("val", va, pred_va), ("test", te, pred_te)],
                    extra={
                        "best_epoch": best_epoch,
                        "train_mae": regression_metrics(y_tr_years, pred_tr)[0],
                        "test_mae": regression_metrics(y_te_years, pred_te)[0],
                    },
                )
                del mdl
                _free_cuda(ctx)
                return best_val_mae
            return objective

        best = _tune_or_load(ctx, config, k, make_objective, test_study)
        top_cols = None
        if _needs_top_pct(modality):
            top_cols = topk_columns(ctx.flat_signed[tr], _match_sparse_pct(best["top_pct"]))
        X_tr = build_tabular(ctx, tr, modality, top_cols)
        X_va = build_tabular(ctx, va, modality, top_cols)
        X_te = build_tabular(ctx, te, modality, top_cols)
        sc = StandardScaler().fit(X_tr)
        X_tr = sc.transform(X_tr).astype(np.float32)
        X_va = sc.transform(X_va).astype(np.float32)
        X_te = sc.transform(X_te).astype(np.float32)
        y_tr_z = z_age(ctx.age[tr], am, asd).astype(np.float32)
        y_va_z = z_age(ctx.age[va], am, asd).astype(np.float32)
        in_dim = X_tr.shape[1]

        for seed in ctx.seeds:
            if seed_done(ctx, config, k, seed, neural=True):
                continue
            t0 = time.time()
            seed_everything(seed)
            mdl = MLPRegressor(in_dim, best["hidden"], best["n_layers"], best["dropout"]).to(ctx.device)
            mdl, _, best_epoch, history = train_neural(
                ctx, mdl, (X_tr, y_tr_z, bs), (X_va, y_va_z, bs), am, asd,
                lr=best["lr"], weight_decay=best["weight_decay"], model_type="MLP")
            pred_tr = inv_age(_predict_mlp(ctx, mdl, X_tr, bs), am, asd)
            pred_va = inv_age(_predict_mlp(ctx, mdl, X_va, bs), am, asd)
            pred_te = inv_age(_predict_mlp(ctx, mdl, X_te, bs), am, asd)
            save_seed_outputs(
                ctx, config=config, family="gpu", model="MLP", modality=modality,
                modality_class=mclass, fold=k, test_study=test_study, seed=seed,
                best_params=best, best_epoch=best_epoch,
                train_metrics=regression_metrics(y_tr_years, pred_tr),
                val_metrics=regression_metrics(y_va_years, pred_va),
                test_metrics=regression_metrics(y_te_years, pred_te),
                n_train=len(tr), n_val=len(va), n_test=len(te),
                elapsed_s=time.time() - t0,
                pred_by_split=[
                    ("train", tr, pred_tr),
                    ("val", va, pred_va),
                    ("test", te, pred_te),
                ],
                model_obj=mdl, feature_scaler=sc,
                age_mean=am, age_std=asd, curves=history, neural=True,
            )
            del mdl
            _free_cuda(ctx)


def _graph_cache(ctx, tr, va, te, node_kind, adj_kind, density, model_type,
                 am, asd, node_scaler, gat_edge_value):
    pcts = list(SPARSE_PCTS) if density == "sparse" else [1.0]
    cache = {}
    for tp in pcts:
        cache[tp] = {
            "train": build_graph_dataset(
                ctx, tr, node_kind, adj_kind, tp, model_type, am, asd,
                node_scaler=node_scaler, gat_edge_value=gat_edge_value),
            "val": build_graph_dataset(
                ctx, va, node_kind, adj_kind, tp, model_type, am, asd,
                node_scaler=node_scaler, gat_edge_value=gat_edge_value),
            "test": build_graph_dataset(
                ctx, te, node_kind, adj_kind, tp, model_type, am, asd,
                node_scaler=node_scaler, gat_edge_value=gat_edge_value),
        }
    return cache


def run_graph(ctx, cfg):
    model_type = cfg["model"]
    node_kind = cfg["node_kind"]
    adj_kind = cfg["adj_kind"]
    density = cfg["density"]
    gat_edge_value = cfg.get("gat_edge_value", "abs")
    config = cfg["name"]
    mclass = cfg["modality_class"]
    in_dim = N_PARCELS if node_kind == "identity_nodes" else SMRI_PER_PARCEL
    batch = BATCH_OVERRIDES.get(config, graph_batch_for(density))
    hid_choices = HIDDEN_OVERRIDES.get(config, hidden_choices_for(node_kind))

    for k in ctx.fold_keys:
        f = ctx.folds[k]
        tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
        test_study = f["test_study"]
        if all(seed_done(ctx, config, k, s, neural=True) for s in ctx.seeds):
            continue

        am, asd = fit_age_scaler(ctx, tr)
        y_tr_years, y_va_years, y_te_years = ctx.age[tr], ctx.age[va], ctx.age[te]
        node_scaler = None
        if node_kind == "smri_nodes":
            node_scaler = StandardScaler().fit(ctx.smri_features[tr])

        cache = _graph_cache(
            ctx, tr, va, te, node_kind, adj_kind, density, model_type,
            am, asd, node_scaler, gat_edge_value,
        )

        def make_loaders(top_pct):
            key = 1.0 if density == "full" else _match_sparse_pct(top_pct)
            ds = cache[key]
            return (
                PyGDataLoader(ds["train"], batch_size=batch, shuffle=True),
                PyGDataLoader(ds["val"], batch_size=batch, shuffle=False),
                PyGDataLoader(ds["test"], batch_size=batch, shuffle=False),
                ds,
            )

        def make_objective(record):
            def objective(trial):
                seed_everything(SEED_SEARCH)
                hidden = trial.suggest_categorical("hidden", hid_choices)
                dropout = trial.suggest_float("dropout", 0.05, 0.5, log=True)
                lr = trial.suggest_float("lr", 1e-5, 2e-3, log=True)
                wd = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
                top_pct = 1.0
                if density == "sparse":
                    top_pct = trial.suggest_categorical("top_pct", list(SPARSE_PCTS))
                if model_type == "GCN":
                    n_layers = trial.suggest_int("n_layers", 2, 4)
                    mdl = GCNRegressor(in_dim, hidden, n_layers, dropout).to(ctx.device)
                else:
                    n_layers = trial.suggest_int("n_layers", 2, 3)
                    heads = trial.suggest_categorical("heads", [4, 8])
                    mdl = GATRegressor(in_dim, hidden, n_layers, heads, dropout).to(ctx.device)
                tr_loader, va_loader, te_loader, ds = make_loaders(top_pct)
                mdl, best_val_mae, best_epoch, _ = train_neural(
                    ctx, mdl, tr_loader, va_loader, am, asd,
                    lr=lr, weight_decay=wd, model_type=model_type)
                tr_eval_loader = PyGDataLoader(ds["train"], batch_size=batch, shuffle=False)
                pred_tr = inv_age(_predict_graph(ctx, mdl, tr_eval_loader, model_type), am, asd)
                pred_va = inv_age(_predict_graph(ctx, mdl, va_loader, model_type), am, asd)
                pred_te = inv_age(_predict_graph(ctx, mdl, te_loader, model_type), am, asd)
                record(
                    trial, best_val_mae,
                    [("train", tr, pred_tr), ("val", va, pred_va), ("test", te, pred_te)],
                    extra={
                        "best_epoch": best_epoch,
                        "train_mae": regression_metrics(y_tr_years, pred_tr)[0],
                        "test_mae": regression_metrics(y_te_years, pred_te)[0],
                    },
                )
                del mdl, tr_loader, va_loader, te_loader, tr_eval_loader
                _free_cuda(ctx)
                return best_val_mae
            return objective

        best = _tune_or_load(ctx, config, k, make_objective, test_study)
        chosen_pct = 1.0 if density == "full" else _match_sparse_pct(best["top_pct"])
        params_out = {**best, "top_pct": chosen_pct, "gat_edge_value": gat_edge_value}

        for seed in ctx.seeds:
            if seed_done(ctx, config, k, seed, neural=True):
                continue
            t0 = time.time()
            seed_everything(seed)
            tr_loader, va_loader, te_loader, ds = make_loaders(chosen_pct)
            if model_type == "GCN":
                mdl = GCNRegressor(in_dim, best["hidden"], best["n_layers"], best["dropout"]).to(ctx.device)
            else:
                mdl = GATRegressor(in_dim, best["hidden"], best["n_layers"],
                                   best["heads"], best["dropout"]).to(ctx.device)
            mdl, _, best_epoch, history = train_neural(
                ctx, mdl, tr_loader, va_loader, am, asd,
                lr=best["lr"], weight_decay=best["weight_decay"], model_type=model_type)
            tr_eval_loader = PyGDataLoader(ds["train"], batch_size=batch, shuffle=False)
            pred_tr = inv_age(_predict_graph(ctx, mdl, tr_eval_loader, model_type), am, asd)
            pred_va = inv_age(_predict_graph(ctx, mdl, va_loader, model_type), am, asd)
            pred_te = inv_age(_predict_graph(ctx, mdl, te_loader, model_type), am, asd)
            save_seed_outputs(
                ctx, config=config, family="gpu", model=model_type,
                modality=f"{node_kind}-{adj_kind}-{density}",
                modality_class=mclass, fold=k, test_study=test_study, seed=seed,
                best_params=params_out, best_epoch=best_epoch,
                train_metrics=regression_metrics(y_tr_years, pred_tr),
                val_metrics=regression_metrics(y_va_years, pred_va),
                test_metrics=regression_metrics(y_te_years, pred_te),
                n_train=len(tr), n_val=len(va), n_test=len(te),
                elapsed_s=time.time() - t0,
                pred_by_split=[
                    ("train", tr, pred_tr),
                    ("val", va, pred_va),
                    ("test", te, pred_te),
                ],
                model_obj=mdl, feature_scaler=node_scaler,
                age_mean=am, age_std=asd, curves=history, neural=True,
            )
            del mdl, tr_loader, va_loader, te_loader, tr_eval_loader
            _free_cuda(ctx)

        del cache
        _free_cuda(ctx)


def run_config(ctx, cfg):
    if cfg["kind"] == "tab" and cfg["model"] in ("HGB", "RF", "SVR"):
        run_tabular(ctx, cfg)
    elif cfg["model"] == "MLP":
        run_mlp(ctx, cfg)
    elif cfg["kind"] == "graph":
        run_graph(ctx, cfg)
    else:
        raise ValueError(f"cannot dispatch config: {cfg}")


def permutation_from_preds(true_age, pred_age, n_perm=PERM_N, seed=SEED_SEARCH):
    """Shuffle test true ages, keep predictions. Cheap chance test. No retraining."""
    true_age = np.asarray(true_age, dtype=float)
    pred_age = np.asarray(pred_age, dtype=float)
    real_mae, real_r2, real_r = regression_metrics(true_age, pred_age)
    rng = np.random.default_rng(seed)
    null_mae = np.empty(n_perm, dtype=float)
    null_r = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        shuffled = rng.permutation(true_age)
        mae, _, r = regression_metrics(shuffled, pred_age)
        null_mae[i] = mae
        null_r[i] = r
    p_mae = (float(np.sum(null_mae <= real_mae)) + 1.0) / (n_perm + 1.0)
    finite_r = np.isfinite(null_r)
    if np.isfinite(real_r) and finite_r.any():
        p_r = (float(np.sum(null_r[finite_r] >= real_r)) + 1.0) / (finite_r.sum() + 1.0)
    else:
        p_r = float("nan")
    return {
        "n_perm": int(n_perm),
        "real_mae": real_mae,
        "real_r2": real_r2,
        "real_r": real_r,
        "null_mae_mean": float(np.mean(null_mae)),
        "null_mae_p05": float(np.percentile(null_mae, 5)),
        "null_mae_p95": float(np.percentile(null_mae, 95)),
        "p_mae": p_mae,
        "null_r_mean": float(np.nanmean(null_r)),
        "p_r": p_r,
        "null_mae": null_mae.tolist(),
        "null_r": [None if not np.isfinite(x) else float(x) for x in null_r],
    }
