"""Low-budget sparse GCN: search space, logged training loop and fold runner.

Uses frozen_pipeline.py, a verbatim copy of the needed parts of src/pipeline.py, so later edits
to src/pipeline.py cannot change these runs. Differences from the original GNN search:
  - sparsity fixed at 10 percent (top_pct is not tuned)
  - 20 Optuna trials per fold (TPE seed 13, one tuning seed), GCN n_layers in {2, 3}
  - batch size 32
  - extra logging: per-epoch train/val/test loss, MAE and Pearson r, gradient norm,
    weight norm, and the weights at every epoch (final seeds only);
    every tuning trial's best epoch and learning curve.

Everything is written under sparsegcnlocally/results (or results_smoke), never under outputs/.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import optuna
from optuna.samplers import TPESampler
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader as PyGDataLoader

import frozen_pipeline as P

GNN_TRIALS = 20
GNN_SPARSE_PCT = 0.10
GCN_LAYER_RANGE = (2, 3)
GNN_BATCH = 32
N_STARTUP_TRIALS = 10          # Optuna default: random trials before TPE starts guiding
EVAL_TRAIN_EACH_EPOCH = True   # extra eval-mode pass over train for a fair train/val/test curve (final seeds only)

CONFIG_NAME = os.environ.get("LB_CONFIG", "GCN-smri_nodes-fmri_adj-sparse")
GCN_CONFIG = next(c for c in P.neural_configs() if c["name"] == CONFIG_NAME)


# ----------------------------------------------------------------------------- search space

def suggest_gcn_params(trial, node_kind):
    """Same ranges as pipeline.run_graph, minus top_pct, with n_layers in {2, 3}."""
    return {
        "hidden": trial.suggest_categorical("hidden", P.hidden_choices_for(node_kind)),
        "dropout": trial.suggest_float("dropout", 0.05, 0.5, log=True),
        "lr": trial.suggest_float("lr", 1e-5, 2e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "n_layers": trial.suggest_int("n_layers", *GCN_LAYER_RANGE),
    }


def trials_for(ctx):
    return ctx.optuna_trials if ctx.smoke else GNN_TRIALS


def build_splits(ctx, fold, cfg=GCN_CONFIG):
    """Train/val/test graph lists at the fixed 10 percent sparsity for one fold."""
    f = ctx.folds[fold]
    tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
    am, asd = P.fit_age_scaler(ctx, tr)
    node_scaler = None
    if cfg["node_kind"] == "smri_nodes":
        node_scaler = StandardScaler().fit(ctx.smri_features[tr])
    ds = {
        name: P.build_graph_dataset(
            ctx, idx, cfg["node_kind"], cfg["adj_kind"], GNN_SPARSE_PCT, cfg["model"],
            am, asd, node_scaler=node_scaler, gat_edge_value="abs",
        )
        for name, idx in (("train", tr), ("val", va), ("test", te))
    }
    return ds, am, asd, node_scaler


def make_loaders(ds):
    bs = GNN_BATCH
    return {
        "train": PyGDataLoader(ds["train"], batch_size=bs, shuffle=True),
        "train_eval": PyGDataLoader(ds["train"], batch_size=bs, shuffle=False),
        "val": PyGDataLoader(ds["val"], batch_size=bs, shuffle=False),
        "test": PyGDataLoader(ds["test"], batch_size=bs, shuffle=False),
    }


# ----------------------------------------------------------------------------- training loop

def _flat_weights(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().float().cpu().numpy()


def _train_epoch(ctx, model, loader, opt, scaler, am, asd):
    """One training epoch (same maths as pipeline._graph_pass for GCN) plus mean grad norm."""
    model.train()
    losses, preds_z, truths_z, gnorms = [], [], [], []
    for batch in loader:
        batch = batch.to(ctx.device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=ctx.device.type, enabled=(ctx.device.type == "cuda")):
            pred = model(batch.x, batch.edge_index, batch.batch,
                         edge_weight=getattr(batch, "edge_weight", None))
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


def _eval(ctx, model, loader, idx, am, asd):
    """Eval-mode pass. Loaders used here are unshuffled, so predictions line up with idx."""
    model.eval()
    loss, mae, pz = P._graph_pass(model, loader, am, asd, ctx.device,
                                  training=False, model_type="GCN")
    _, r2, r = P.regression_metrics(ctx.age[idx], P.inv_age(pz, am, asd))
    return loss, mae, r2, r


def fit(ctx, model, loaders, idx, am, asd, lr, wd, *, full_logging):
    """Train with early stopping on val MAE (years). Restores the best-epoch weights.

    full_logging=True (final seeds): also log test and eval-mode train curves and keep the
    weights of every epoch. Test is only logged, never used to pick the epoch.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler(enabled=(ctx.device.type == "cuda"))
    best_val, best_state, best_epoch, bad = float("inf"), None, -1, 0
    history, weights = [], []
    for epoch in range(1, ctx.max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_mae, tr_r, gnorm = _train_epoch(ctx, model, loaders["train"], opt, scaler, am, asd)
        va_loss, va_mae, va_r2, va_r = _eval(ctx, model, loaders["val"], idx["val"], am, asd)
        w = _flat_weights(model)
        rec = {
            "epoch": epoch,
            "train_loss_z": tr_loss, "val_loss_z": va_loss,
            "train_mae_years": tr_mae, "val_mae_years": va_mae,   # train value is in train mode (dropout on)
            "train_r": tr_r, "val_r": va_r,
            "grad_norm": gnorm, "weight_norm": float(np.linalg.norm(w)), "lr": lr,
        }
        if full_logging:
            te_loss, te_mae, te_r2, te_r = _eval(ctx, model, loaders["test"], idx["test"], am, asd)
            rec.update({"test_loss_z": te_loss, "test_mae_years": te_mae, "test_r": te_r})
            if EVAL_TRAIN_EACH_EPOCH:
                tl, tm, _, trr = _eval(ctx, model, loaders["train_eval"], idx["train"], am, asd)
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
    return {
        "best_val_mae": best_val, "best_epoch": best_epoch, "history": history,
        "weights": np.stack(weights) if weights else None,
    }


# ----------------------------------------------------------------------------- bookkeeping

def settings_dict(ctx):
    return {
        "config": CONFIG_NAME, "sparse_pct": GNN_SPARSE_PCT, "optuna_trials": trials_for(ctx),
        "layer_range": list(GCN_LAYER_RANGE), "batch": GNN_BATCH,
        "max_epochs": ctx.max_epochs, "patience": ctx.patience, "seeds": list(ctx.seeds),
        "tuning_seed": P.SEED_SEARCH, "n_startup_trials": N_STARTUP_TRIALS,
        "val_fraction": P.VAL_FRACTION, "eval_train_each_epoch": EVAL_TRAIN_EACH_EPOCH,
        "smoke": bool(ctx.smoke),
    }


def write_run_config(ctx):
    """Write run_config.json once. Refuse to resume into a folder made with other settings."""
    import torch_geometric
    path = ctx.results_dir / "run_config.json"
    new = P._jsonable(settings_dict(ctx))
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


def load_params(ctx, config, fold):
    p = P.params_path(ctx, config, fold)
    if not p.exists():
        return None
    try:
        with open(p) as fh:
            cached = json.load(fh)
    except Exception:
        return None
    want = settings_dict(ctx)
    for key in ("optuna_trials", "sparse_pct", "batch", "max_epochs", "patience", "smoke"):
        if cached.get(key) != want[key]:
            return None
    return cached


def save_params(ctx, config, fold, best_params, best_value, tuning_seconds):
    s = settings_dict(ctx)
    P._atomic_write_json({
        "config": config, "fold": int(fold), "best_params": P._jsonable(best_params),
        "best_value": float(best_value), "tuning_seconds": float(tuning_seconds),
        **{k: s[k] for k in ("optuna_trials", "sparse_pct", "batch", "max_epochs", "patience", "smoke")},
    }, P.params_path(ctx, config, fold))


def weights_path(ctx, config, fold, seed):
    return ctx.results_dir / f"{P._stem(config, fold, seed)}__weights_by_epoch.npz"


def optuna_curves_path(ctx, config, fold):
    return ctx.results_dir / f"{P.safe_name(config)}__fold{fold}__optuna_curves.csv"


def seed_done(ctx, config, fold, seed):
    p = P.paths_for(ctx, config, fold, seed, neural=True)
    need = [p["metrics"], p["preds"], p["model"], p["age_scaler"], p["curves"],
            weights_path(ctx, config, fold, seed)]
    return all(x.exists() for x in need)


def _save_weights(path, W, best_epoch, model):
    tmp = path.with_suffix(f".tmp{os.getpid()}.npz")
    shapes = json.dumps([[n, list(p.shape)] for n, p in model.named_parameters()])
    np.savez_compressed(tmp, weights=W, epochs=np.arange(1, len(W) + 1),
                        best_epoch=best_epoch, param_shapes=shapes)
    P._atomic_replace(tmp, path)


def _log(msg):
    print(time.strftime("%H:%M:%S") + "  " + msg, flush=True)


# ----------------------------------------------------------------------------- tuning + final seeds

def _build_model(cfg, hp, in_dim, device):
    return P.GCNRegressor(in_dim, hp["hidden"], hp["n_layers"], hp["dropout"]).to(device)


def tune_fold(ctx, cfg, fold, ds, am, asd):
    config = cfg["name"]
    cached = load_params(ctx, config, fold)
    if cached is not None:
        _log(f"fold {fold}: tuning already done, best val MAE {cached['best_value']:.3f}")
        return cached["best_params"]

    f = ctx.folds[fold]
    idx = {"train": f["train_idx"], "val": f["val_idx"], "test": f["test_idx"]}
    in_dim = P.N_PARCELS if cfg["node_kind"] == "identity_nodes" else P.SMRI_PER_PARCEL
    record = P._make_optuna_recorder(ctx, config, fold, f["test_study"])
    curve_rows = []
    t_start = time.time()

    def objective(trial):
        P.seed_everything(P.SEED_SEARCH)
        hp = suggest_gcn_params(trial, cfg["node_kind"])
        mdl = _build_model(cfg, hp, in_dim, ctx.device)
        loaders = make_loaders(ds)
        res = fit(ctx, mdl, loaders, idx, am, asd, hp["lr"], hp["weight_decay"], full_logging=False)
        pred = {
            "train": P.inv_age(P._predict_graph(ctx, mdl, loaders["train_eval"], "GCN"), am, asd),
            "val": P.inv_age(P._predict_graph(ctx, mdl, loaders["val"], "GCN"), am, asd),
            "test": P.inv_age(P._predict_graph(ctx, mdl, loaders["test"], "GCN"), am, asd),
        }
        record(
            trial, res["best_val_mae"],
            [("train", idx["train"], pred["train"]), ("val", idx["val"], pred["val"]),
             ("test", idx["test"], pred["test"])],
            extra={
                "best_epoch": res["best_epoch"],
                "n_epochs_run": len(res["history"]),
                "train_mae": P.regression_metrics(ctx.age[idx["train"]], pred["train"])[0],
                "test_mae": P.regression_metrics(ctx.age[idx["test"]], pred["test"])[0],
            },
        )
        for h in res["history"]:
            curve_rows.append({"config": config, "fold": int(fold), "trial": int(trial.number),
                               "best_epoch": res["best_epoch"], **h})
        P._atomic_write_csv(pd.DataFrame(curve_rows), optuna_curves_path(ctx, config, fold))
        del mdl, loaders
        P._free_cuda(ctx)
        return res["best_val_mae"]

    def progress(study, trial):
        _log(f"fold {fold} trial {trial.number + 1}/{trials_for(ctx)}: val MAE {trial.value:.3f} "
             f"(best so far {study.best_value:.3f})  "
             f"[{(time.time() - t_start) / 60:.1f} min elapsed]")

    study = optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=P.SEED_SEARCH, n_startup_trials=N_STARTUP_TRIALS),
    )
    study.optimize(objective, n_trials=trials_for(ctx), show_progress_bar=False,
                   catch=(RuntimeError,), callbacks=[progress])
    try:
        best, best_value = P._jsonable(study.best_params), float(study.best_value)
    except ValueError as exc:
        raise RuntimeError(f"Optuna produced no usable trial for {config} fold {fold}") from exc
    save_params(ctx, config, fold, best, best_value, time.time() - t_start)
    return best


def train_seeds(ctx, cfg, fold, best, ds, am, asd, node_scaler):
    config = cfg["name"]
    f = ctx.folds[fold]
    tr, va, te = f["train_idx"], f["val_idx"], f["test_idx"]
    idx = {"train": tr, "val": va, "test": te}
    in_dim = P.N_PARCELS if cfg["node_kind"] == "identity_nodes" else P.SMRI_PER_PARCEL
    params_out = {**best, "top_pct": GNN_SPARSE_PCT, "gat_edge_value": "abs", "batch": GNN_BATCH}

    for seed in ctx.seeds:
        if seed_done(ctx, config, fold, seed):
            _log(f"fold {fold} seed {seed}: already done")
            continue
        t0 = time.time()
        P.seed_everything(seed)
        mdl = _build_model(cfg, best, in_dim, ctx.device)
        loaders = make_loaders(ds)
        res = fit(ctx, mdl, loaders, idx, am, asd, best["lr"], best["weight_decay"], full_logging=True)
        pred = {
            "train": P.inv_age(P._predict_graph(ctx, mdl, loaders["train_eval"], "GCN"), am, asd),
            "val": P.inv_age(P._predict_graph(ctx, mdl, loaders["val"], "GCN"), am, asd),
            "test": P.inv_age(P._predict_graph(ctx, mdl, loaders["test"], "GCN"), am, asd),
        }
        _save_weights(weights_path(ctx, config, fold, seed), res["weights"], res["best_epoch"], mdl)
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
        _log(f"fold {fold} seed {seed}: best epoch {res['best_epoch']} "
             f"val MAE {res['best_val_mae']:.3f} test MAE {te_mae:.3f} "
             f"[{(time.time() - t0) / 60:.1f} min]")
        del mdl, loaders
        P._free_cuda(ctx)


def run_fold(ctx, cfg, fold):
    config = cfg["name"]
    if load_params(ctx, config, fold) is not None and all(
        seed_done(ctx, config, fold, s) for s in ctx.seeds
    ):
        _log(f"fold {fold}: complete, skipping")
        return
    t0 = time.time()
    ds, am, asd, node_scaler = build_splits(ctx, fold, cfg)
    _log(f"fold {fold} (test={ctx.folds[fold]['test_study']}): graphs built "
         f"train={len(ds['train'])} val={len(ds['val'])} test={len(ds['test'])}")
    best = tune_fold(ctx, cfg, fold, ds, am, asd)
    _log(f"fold {fold}: best hyperparameters {best}")
    train_seeds(ctx, cfg, fold, best, ds, am, asd, node_scaler)
    del ds
    P._free_cuda(ctx)
    _log(f"fold {fold}: finished in {(time.time() - t0) / 60:.1f} min")


def run_config(ctx, cfg=GCN_CONFIG):
    for fold in ctx.fold_keys:
        run_fold(ctx, cfg, fold)
