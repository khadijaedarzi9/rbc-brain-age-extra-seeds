"""Sparse (10 percent edges) GCN / GAT runner: pipeline_lowbudget generalised to every GNN config.

Does not modify any existing file. It imports ../frozen_pipeline.py (graph building, GCN model,
metrics, file naming, seed output saving) and ../pipeline_lowbudget.py (small helpers) unchanged,
and adds what they lack: the GAT model (copied verbatim from ../../src/pipeline.py), GAT-aware
training/evaluation, a resumable Optuna study, and a per-config results folder.

Settings (Tiago, 14 Oct 2026), same as retune_30trials for the GCN:
  - 10 percent of edges kept per person, fixed (not tuned)
  - 30 Optuna trials per fold, TPE seed 13, 10 startup trials
  - lr 1e-5..1e-3 (log), weight_decay 1e-6..1e-3 (log), dropout 0.05..0.5 (log), n_layers {2, 3}
  - GAT also tunes heads {4, 8}; hidden {64, 128} (identity nodes) or {16, 32} (sMRI nodes)
  - final seeds [13, 29, 47, 61, 83], up to 200 epochs, patience 20, batch 32 unless
    batch_overrides.json says otherwise (decided by time_configs.py from measured GPU memory)

Everything the GCN run saved is saved here too (best-epoch model, weights of every epoch, scalers,
splits, predictions, per-epoch curves, every Optuna trial with its curve and predictions,
params.json, run_config.json), plus a code snapshot, the Optuna study database and a checksum
manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = PARENT.parent
sys.path.insert(0, str(PARENT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from optuna.samplers import TPESampler
from optuna.trial import TrialState
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GATConv, global_mean_pool

import frozen_pipeline as P
import pipeline_lowbudget as LB      # helpers only (weights_path, _save_weights, seed_done, ...)

N_TRIALS = 30
SPARSE_PCT = 0.10
LR_RANGE = (1e-5, 1e-3)
WD_RANGE = (1e-6, 1e-3)
DROPOUT_RANGE = (0.05, 0.5)
LAYER_RANGE = (2, 3)
HEAD_CHOICES = [4, 8]
DEFAULT_BATCH = 32
N_STARTUP_TRIALS = 10
EVAL_TRAIN_EACH_EPOCH = True

# priority order agreed with the user; the signed-edge variants are optional (INCLUDE_SIGNED=1)
CONFIG_ORDER = [
    "GAT-identity_nodes-fmri_adj-sparse-abs",
    "GCN-identity_nodes-fmri_adj-sparse",
    "GAT-smri_nodes-fmri_adj-sparse-abs",
    "GCN-smri_nodes-smri_cosine_adj-sparse",
    "GAT-smri_nodes-smri_cosine_adj-sparse",
]
OPTIONAL_CONFIGS = [
    "GAT-identity_nodes-fmri_adj-sparse-signed",
    "GAT-smri_nodes-fmri_adj-sparse-signed",
]
CODE_FILES = [HERE / "gnn_lb.py", HERE / "run_gnn_config.py", PARENT / "frozen_pipeline.py",
              PARENT / "pipeline_lowbudget.py"]


def get_config(name):
    return next(c for c in P.neural_configs() if c["name"] == name)


def batch_for(name):
    p = HERE / "batch_overrides.json"
    if p.exists():
        return int(json.load(open(p)).get(name, DEFAULT_BATCH))
    return DEFAULT_BATCH


def trials_for(ctx):
    return ctx.optuna_trials if ctx.smoke else N_TRIALS


def _log(msg):
    print(time.strftime("%H:%M:%S") + "  " + msg, flush=True)


# ----------------------------------------------------------------------------- models

class GATRegressor(nn.Module):
    """Verbatim copy of src/pipeline.py GATRegressor (frozen_pipeline.py only has the GCN)."""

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


def in_dim_for(cfg):
    return P.N_PARCELS if cfg["node_kind"] == "identity_nodes" else P.SMRI_PER_PARCEL


def build_model(cfg, hp, device):
    d = in_dim_for(cfg)
    if cfg["model"] == "GCN":
        m = P.GCNRegressor(d, hp["hidden"], hp["n_layers"], hp["dropout"])
    else:
        m = GATRegressor(d, hp["hidden"], hp["n_layers"], hp["heads"], hp["dropout"])
    return m.to(device)


def suggest_params(trial, cfg):
    """Same order of suggest calls as the GCN re-tune (hidden, dropout, lr, wd, n_layers); GAT adds heads."""
    hp = {
        "hidden": trial.suggest_categorical("hidden", P.hidden_choices_for(cfg["node_kind"])),
        "dropout": trial.suggest_float("dropout", *DROPOUT_RANGE, log=True),
        "lr": trial.suggest_float("lr", *LR_RANGE, log=True),
        "weight_decay": trial.suggest_float("weight_decay", *WD_RANGE, log=True),
        "n_layers": trial.suggest_int("n_layers", *LAYER_RANGE),
    }
    if cfg["model"] == "GAT":
        hp["heads"] = trial.suggest_categorical("heads", HEAD_CHOICES)
    return hp


# ----------------------------------------------------------------------------- data

def build_splits(ctx, fold, cfg):
    """Train/val/test graph lists at the fixed 10 percent sparsity for one fold."""
    f = ctx.folds[fold]
    tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
    am, asd = P.fit_age_scaler(ctx, tr)
    node_scaler = None
    if cfg["node_kind"] == "smri_nodes":
        node_scaler = StandardScaler().fit(ctx.smri_features[tr])
    gev = cfg.get("gat_edge_value", "abs")
    ds = {
        name: P.build_graph_dataset(
            ctx, idx, cfg["node_kind"], cfg["adj_kind"], SPARSE_PCT, cfg["model"],
            am, asd, node_scaler=node_scaler, gat_edge_value=gev,
        )
        for name, idx in (("train", tr), ("val", va), ("test", te))
    }
    return ds, am, asd, node_scaler


def make_loaders(ds, batch):
    return {
        "train": PyGDataLoader(ds["train"], batch_size=batch, shuffle=True),
        "train_eval": PyGDataLoader(ds["train"], batch_size=batch, shuffle=False),
        "val": PyGDataLoader(ds["val"], batch_size=batch, shuffle=False),
        "test": PyGDataLoader(ds["test"], batch_size=batch, shuffle=False),
    }


# ----------------------------------------------------------------------------- training loop

def _amp(ctx, mt):
    return ctx.device.type == "cuda" and mt != "GAT"      # same rule as frozen_pipeline._graph_pass


def _forward(model, batch, mt):
    if mt == "GCN":
        return model(batch.x, batch.edge_index, batch.batch,
                     edge_weight=getattr(batch, "edge_weight", None))
    return model(batch.x, batch.edge_index, batch.batch, edge_attr=batch.edge_attr)


def train_epoch(ctx, model, loader, opt, scaler, am, asd, mt):
    """One training epoch (same maths as pipeline_lowbudget._train_epoch for the GCN) plus mean grad norm."""
    model.train()
    losses, preds_z, truths_z, gnorms = [], [], [], []
    amp = _amp(ctx, mt)
    for batch in loader:
        batch = batch.to(ctx.device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=ctx.device.type, enabled=amp):
            pred = _forward(model, batch, mt)
            loss = F.mse_loss(pred, batch.y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        gnorms.append(float(gn))
        preds_z.append(pred.detach().float().cpu().numpy())
        truths_z.append(batch.y.detach().float().cpu().numpy())
    pz, tz = np.concatenate(preds_z), np.concatenate(truths_z)
    mae, _, r = P.regression_metrics(P.inv_age(tz, am, asd), P.inv_age(pz, am, asd))
    finite = [g for g in gnorms if np.isfinite(g)]
    return float(np.mean(losses)), mae, r, (float(np.mean(finite)) if finite else float("nan"))


def eval_pass(ctx, model, loader, idx, am, asd, mt):
    model.eval()
    loss, mae, pz = P._graph_pass(model, loader, am, asd, ctx.device, training=False, model_type=mt)
    _, r2, r = P.regression_metrics(ctx.age[idx], P.inv_age(pz, am, asd))
    return loss, mae, r2, r


def fit(ctx, model, loaders, idx, am, asd, lr, wd, mt, *, full_logging):
    """Train with early stopping on val MAE (years); restore the best-epoch weights.

    full_logging=True (final seeds): also log test and eval-mode train curves and keep the weights of
    every epoch. Test is only logged, never used to pick the epoch.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler(enabled=_amp(ctx, mt))
    best_val, best_state, best_epoch, bad = float("inf"), None, -1, 0
    history, weights = [], []
    for epoch in range(1, ctx.max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_mae, tr_r, gnorm = train_epoch(ctx, model, loaders["train"], opt, scaler, am, asd, mt)
        va_loss, va_mae, va_r2, va_r = eval_pass(ctx, model, loaders["val"], idx["val"], am, asd, mt)
        w = LB._flat_weights(model)
        rec = {
            "epoch": epoch,
            "train_loss_z": tr_loss, "val_loss_z": va_loss,
            "train_mae_years": tr_mae, "val_mae_years": va_mae,   # train value is in train mode (dropout on)
            "train_r": tr_r, "val_r": va_r,
            "grad_norm": gnorm, "weight_norm": float(np.linalg.norm(w)), "lr": lr,
        }
        if full_logging:
            te_loss, te_mae, te_r2, te_r = eval_pass(ctx, model, loaders["test"], idx["test"], am, asd, mt)
            rec.update({"test_loss_z": te_loss, "test_mae_years": te_mae, "test_r": te_r})
            if EVAL_TRAIN_EACH_EPOCH:
                tl, tm, _, trr = eval_pass(ctx, model, loaders["train_eval"], idx["train"], am, asd, mt)
                rec.update({"train_eval_loss_z": tl, "train_eval_mae_years": tm, "train_eval_r": trr})
            weights.append(w)
        rec["epoch_s"] = time.time() - t0
        history.append(rec)
        if va_mae < best_val:
            best_val, best_epoch, bad = va_mae, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= ctx.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    for rec in history:
        rec["is_best_epoch"] = bool(rec["epoch"] == best_epoch)
    return {"best_val_mae": best_val, "best_epoch": best_epoch, "history": history,
            "weights": np.stack(weights) if weights else None}


def predict_all(ctx, model, loaders, am, asd, mt):
    return {
        "train": P.inv_age(P._predict_graph(ctx, model, loaders["train_eval"], mt), am, asd),
        "val": P.inv_age(P._predict_graph(ctx, model, loaders["val"], mt), am, asd),
        "test": P.inv_age(P._predict_graph(ctx, model, loaders["test"], mt), am, asd),
    }


# ----------------------------------------------------------------------------- bookkeeping

def settings_dict(ctx, cfg, batch):
    return {
        "config": cfg["name"], "model": cfg["model"], "node_kind": cfg["node_kind"],
        "adj_kind": cfg["adj_kind"], "gat_edge_value": cfg.get("gat_edge_value", "abs"),
        "sparse_pct": SPARSE_PCT, "optuna_trials": trials_for(ctx),
        "lr_range": list(LR_RANGE), "weight_decay_range": list(WD_RANGE),
        "dropout_range": list(DROPOUT_RANGE), "layer_range": list(LAYER_RANGE),
        "head_choices": HEAD_CHOICES if cfg["model"] == "GAT" else None,
        "hidden_choices": P.hidden_choices_for(cfg["node_kind"]), "batch": batch,
        "max_epochs": ctx.max_epochs, "patience": ctx.patience, "seeds": list(ctx.seeds),
        "tuning_seed": P.SEED_SEARCH, "n_startup_trials": N_STARTUP_TRIALS,
        "val_fraction": P.VAL_FRACTION, "eval_train_each_epoch": EVAL_TRAIN_EACH_EPOCH,
        "smoke": bool(ctx.smoke),
    }


def write_run_config(ctx, cfg, batch):
    """Write run_config.json once and snapshot the code. Refuse to resume with other settings."""
    import torch_geometric
    path = ctx.results_dir / "run_config.json"
    new = P._jsonable(settings_dict(ctx, cfg, batch))
    snap = ctx.results_dir / "code_snapshot"
    snap.mkdir(exist_ok=True)
    for f in CODE_FILES:
        if not (snap / f.name).exists():
            shutil.copy2(f, snap / f.name)
    if path.exists():
        old = json.load(open(path)).get("settings", {})
        diff = {k: (old.get(k), v) for k, v in new.items() if old.get(k) != v}
        if diff:
            raise RuntimeError(f"results folder was made with different settings: {diff}")
        return path
    env = {
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__, "optuna": optuna.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    P._atomic_write_json({"settings": new, "environment": env}, path)
    return path


_PARAM_KEYS = ("optuna_trials", "sparse_pct", "batch", "max_epochs", "patience", "smoke", "lr_range")


def load_params(ctx, cfg, fold, batch):
    p = P.params_path(ctx, cfg["name"], fold)
    if not p.exists():
        return None
    try:
        cached = json.load(open(p))
    except Exception:
        return None
    want = settings_dict(ctx, cfg, batch)
    if any(cached.get(k) != want[k] for k in _PARAM_KEYS):
        return None
    return cached


def save_params(ctx, cfg, fold, batch, best_params, best_value, tuning_seconds, note):
    s = settings_dict(ctx, cfg, batch)
    P._atomic_write_json({
        "config": cfg["name"], "fold": int(fold), "best_params": P._jsonable(best_params),
        "best_value": float(best_value), "tuning_seconds": float(tuning_seconds), "note": note,
        **{k: s[k] for k in _PARAM_KEYS},
    }, P.params_path(ctx, cfg["name"], fold))


def study_db_path(ctx, config, fold):
    """Live Optuna database, on the WSL filesystem (SQLite locking is unreliable on /mnt/c)."""
    sub = "smoke" if ctx.smoke else "full"
    return Path.home() / "rbc_optuna_db" / "gnn_sparse_configs" / sub / P.safe_name(config) / f"fold{fold}.db"


def _preload(path, drop_trials):
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"subject": str, "session": str}, low_memory=False)
    return df[~df["trial"].isin(drop_trials)] if drop_trials else df


def make_recorder(ctx, config, fold, test_study, drop_trials):
    """Like P._make_optuna_recorder, but keeps rows of trials finished before a restart."""
    th, ph = P.optuna_history_path(ctx, config, fold), P.optuna_preds_path(ctx, config, fold)
    old_t, old_p = _preload(th, drop_trials), _preload(ph, drop_trials)
    trial_rows = old_t.to_dict("records") if old_t is not None else []
    pred_frames = [old_p] if old_p is not None else []

    def record(trial, val_mae, pred_by_split, extra=None):
        rec = {"config": config, "fold": int(fold), "test_study": test_study,
               "trial": int(trial.number), "val_mae": float(val_mae),
               "params_json": json.dumps(P._jsonable(dict(trial.params)))}
        for k, v in trial.params.items():
            rec[f"hp_{k}"] = v
        for k, v in (extra or {}).items():
            rec[k] = v.item() if hasattr(v, "item") else v
        trial_rows.append(rec)
        for split_name, idx, pred_years in pred_by_split:
            idx = np.asarray(idx, dtype=int)
            pred_frames.append(pd.DataFrame({
                "config": config, "fold": int(fold), "test_study": test_study,
                "trial": int(trial.number), "split": split_name,
                "study": ctx.study_arr[idx], "subject": ctx.subjects[idx], "session": ctx.sessions[idx],
                "true_age": ctx.age[idx].astype(float), "pred_age": np.asarray(pred_years, dtype=float),
            }))
        P._atomic_write_csv(pd.DataFrame(trial_rows), th)
        P._atomic_write_csv(pd.concat(pred_frames, ignore_index=True), ph)

    return record


# ----------------------------------------------------------------------------- tuning + final seeds

def tune_fold(ctx, cfg, fold, ds, am, asd, batch):
    config, mt = cfg["name"], cfg["model"]
    cached = load_params(ctx, cfg, fold, batch)
    if cached is not None:
        _log(f"fold {fold}: tuning already done, best val MAE {cached['best_value']:.3f}")
        return cached["best_params"]

    f = ctx.folds[fold]
    idx = {"train": f["train_idx"], "val": f["val_idx"], "test": f["test_idx"]}
    db = study_db_path(ctx, config, fold)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists() and not P.optuna_history_path(ctx, config, fold).exists():
        # a database from an earlier run of a different (now deleted) results folder: never reuse it
        _log(f"fold {fold}: removing stale Optuna database {db} (no trial history in this results folder)")
        db.unlink()
    study = optuna.create_study(
        study_name=f"{config}__fold{fold}", storage=f"sqlite:///{db}", load_if_exists=True,
        direction="minimize", sampler=TPESampler(seed=P.SEED_SEARCH, n_startup_trials=N_STARTUP_TRIALS))

    # trials left RUNNING by a crash never finished: mark them failed and do not count them
    stale = [t.number for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))]
    for n in stale:
        study._storage.set_trial_user_attr(study._storage.get_trial_id_from_study_id_trial_number(
            study._study_id, n), "stale", True)
        study.tell(n, state=TrialState.FAIL)
    # resume: offset the TPE seed by the number of trials already in the study (finished or failed), so a restart
    # continues the proposal sequence instead of replaying it; a fresh study has no trials, so the seed is unchanged
    study.sampler = TPESampler(seed=P.SEED_SEARCH + len(study.trials), n_startup_trials=N_STARTUP_TRIALS)
    counted = [t for t in study.trials if not t.user_attrs.get("stale")]
    n_done = len(counted)
    target = trials_for(ctx)
    note = ""
    if n_done:
        note = (f"resumed after restart with {n_done} finished trials; stale trials dropped: {stale}. "
                "The sampler seed is offset by the number of trials already in the study on resume, so the trial "
                "sequence after the restart differs from an uninterrupted run (search space and settings are identical).")
        _log(f"fold {fold}: resuming Optuna study with {n_done}/{target} trials done {note}")

    record = make_recorder(ctx, config, fold, f["test_study"], set(stale))
    cpath = LB.optuna_curves_path(ctx, config, fold)
    old_c = _preload(cpath, set(stale))
    curve_rows = old_c.to_dict("records") if old_c is not None else []
    t_start = time.time()

    def objective(trial):
        P.seed_everything(P.SEED_SEARCH)
        hp = suggest_params(trial, cfg)
        if ctx.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        mdl = loaders = None
        try:
            mdl = build_model(cfg, hp, ctx.device)
            loaders = make_loaders(ds, batch)
            res = fit(ctx, mdl, loaders, idx, am, asd, hp["lr"], hp["weight_decay"], mt, full_logging=False)
            pred = predict_all(ctx, mdl, loaders, am, asd, mt)
            peak = torch.cuda.max_memory_allocated() / 2**20 if ctx.device.type == "cuda" else 0.0
            record(
                trial, res["best_val_mae"],
                [("train", idx["train"], pred["train"]), ("val", idx["val"], pred["val"]),
                 ("test", idx["test"], pred["test"])],
                extra={"best_epoch": res["best_epoch"], "n_epochs_run": len(res["history"]),
                       "train_mae": P.regression_metrics(ctx.age[idx["train"]], pred["train"])[0],
                       "test_mae": P.regression_metrics(ctx.age[idx["test"]], pred["test"])[0],
                       "peak_gpu_mb": peak, "trial_seconds": time.time() - t0},
            )
            for h in res["history"]:
                curve_rows.append({"config": config, "fold": int(fold), "trial": int(trial.number),
                                   "best_epoch": res["best_epoch"], **h})
            P._atomic_write_csv(pd.DataFrame(curve_rows), cpath)
            return res["best_val_mae"]
        finally:
            del mdl, loaders
            P._free_cuda(ctx)

    def progress(study_, trial):
        if trial.value is not None:
            n_fin = sum(1 for t in study_.trials
                        if t.state in (TrialState.COMPLETE, TrialState.FAIL) and not t.user_attrs.get("stale"))
            _log(f"fold {fold} trial {n_fin}/{target}: val MAE {trial.value:.3f} "
                 f"(best so far {study_.best_value:.3f})  [{(time.time() - t_start) / 60:.1f} min elapsed]")

    remaining = target - n_done
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, show_progress_bar=False,
                       catch=(RuntimeError,), callbacks=[progress])
    try:
        best, best_value = P._jsonable(study.best_params), float(study.best_value)
    except ValueError as exc:
        raise RuntimeError(f"Optuna produced no usable trial for {config} fold {fold}") from exc
    shutil.copy2(db, ctx.results_dir / f"{P.safe_name(config)}__fold{fold}__optuna_study.db")
    save_params(ctx, cfg, fold, batch, best, best_value, time.time() - t_start, note)
    return best


def train_one_seed(ctx, cfg, fold, seed, hp, ds, am, asd, node_scaler, batch):
    """Train one final seed and save everything. Returns the result dict plus test MAE."""
    config, mt = cfg["name"], cfg["model"]
    f = ctx.folds[fold]
    tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
    idx = {"train": tr, "val": va, "test": te}
    params_out = {**hp, "top_pct": SPARSE_PCT, "gat_edge_value": cfg.get("gat_edge_value", "abs"),
                  "batch": batch}
    t0 = time.time()
    P.seed_everything(seed)
    mdl = build_model(cfg, hp, ctx.device)
    loaders = make_loaders(ds, batch)
    res = fit(ctx, mdl, loaders, idx, am, asd, hp["lr"], hp["weight_decay"], mt, full_logging=True)
    pred = predict_all(ctx, mdl, loaders, am, asd, mt)
    LB._save_weights(LB.weights_path(ctx, config, fold, seed), res["weights"], res["best_epoch"], mdl)
    P.save_seed_outputs(
        ctx, config=config, family="gpu", model=cfg["model"],
        modality=f"{cfg['node_kind']}-{cfg['adj_kind']}-{cfg['density']}",
        modality_class=cfg["modality_class"], fold=fold, test_study=f["test_study"], seed=seed,
        best_params=params_out, best_epoch=res["best_epoch"],
        train_metrics=P.regression_metrics(ctx.age[tr], pred["train"]),
        val_metrics=P.regression_metrics(ctx.age[va], pred["val"]),
        test_metrics=P.regression_metrics(ctx.age[te], pred["test"]),
        n_train=len(tr), n_val=len(va), n_test=len(te), elapsed_s=time.time() - t0,
        pred_by_split=[("train", tr, pred["train"]), ("val", va, pred["val"]), ("test", te, pred["test"])],
        model_obj=mdl, feature_scaler=node_scaler, age_mean=am, age_std=asd,
        curves=res["history"], neural=True,
    )
    te_mae = P.regression_metrics(ctx.age[te], pred["test"])[0]
    _log(f"fold {fold} seed {seed}: best epoch {res['best_epoch']} val MAE {res['best_val_mae']:.3f} "
         f"test MAE {te_mae:.3f} [{(time.time() - t0) / 60:.1f} min]")
    del mdl, loaders
    P._free_cuda(ctx)
    return res, te_mae


def train_seeds(ctx, cfg, fold, best, ds, am, asd, node_scaler, batch):
    for seed in ctx.seeds:
        if LB.seed_done(ctx, cfg["name"], fold, seed):
            _log(f"fold {fold} seed {seed}: already done")
            continue
        train_one_seed(ctx, cfg, fold, seed, best, ds, am, asd, node_scaler, batch)


def run_fold(ctx, cfg, fold, batch):
    config = cfg["name"]
    if load_params(ctx, cfg, fold, batch) is not None and all(
            LB.seed_done(ctx, config, fold, s) for s in ctx.seeds):
        _log(f"fold {fold}: complete, skipping")
        return
    t0 = time.time()
    ds, am, asd, node_scaler = build_splits(ctx, fold, cfg)
    _log(f"fold {fold} (test={ctx.folds[fold]['test_study']}): graphs built "
         f"train={len(ds['train'])} val={len(ds['val'])} test={len(ds['test'])}")
    best = tune_fold(ctx, cfg, fold, ds, am, asd, batch)
    _log(f"fold {fold}: best hyperparameters {best}")
    train_seeds(ctx, cfg, fold, best, ds, am, asd, node_scaler, batch)
    del ds
    P._free_cuda(ctx)
    _log(f"fold {fold}: finished in {(time.time() - t0) / 60:.1f} min")


def run_config(ctx, cfg, batch):
    for fold in ctx.fold_keys:
        run_fold(ctx, cfg, fold, batch)


# ----------------------------------------------------------------------------- completion

def _sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_manifest(ctx, cfg, complete_run):
    """List every file with size and sha256; mark COMPLETE only if every expected file exists."""
    config = cfg["name"]
    missing = []
    for fold in ctx.fold_keys:
        if load_params(ctx, cfg, fold, batch_for(config)) is None:
            missing.append(f"params fold{fold}")
        for seed in ctx.seeds:
            if not LB.seed_done(ctx, config, fold, seed):
                missing.append(f"fold{fold} seed{seed}")
        for p in (P.optuna_history_path(ctx, config, fold), P.optuna_preds_path(ctx, config, fold),
                  LB.optuna_curves_path(ctx, config, fold)):
            if not p.exists():
                missing.append(p.name)
    files = sorted(p for p in ctx.results_dir.rglob("*")
                   if p.is_file() and p.name not in ("manifest.json", "COMPLETE") and ".tmp" not in p.name)
    entries = [{"file": str(p.relative_to(ctx.results_dir)), "bytes": p.stat().st_size, "sha256": _sha256(p)}
               for p in files]
    P._atomic_write_json({"config": config, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "n_files": len(entries), "total_bytes": sum(e["bytes"] for e in entries),
                          "missing": missing, "files": entries}, ctx.results_dir / "manifest.json")
    if missing:
        _log(f"manifest written, INCOMPLETE: {missing[:6]}")
        return False
    if complete_run:
        (ctx.results_dir / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        _log(f"manifest written ({len(entries)} files), config COMPLETE")
    return True
