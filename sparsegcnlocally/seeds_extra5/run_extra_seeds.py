#!/usr/bin/env python
"""Train extra final seeds (7, 19, 31, 71, 97) for one finished sparse GCN config. No tuning.

Reads the saved best hyperparameters of the finished run (read-only), rebuilds the identical
fold split and graphs, and calls the existing seed-training code. Writes only under
seeds_extra5/results/<config> (results_smoke for SMOKE_TEST=1). Nothing outside this folder is
written. Resumable: finished seeds are skipped.

  python seeds_extra5/run_extra_seeds.py <config name>
  FOLD_INDEX=0 ...    one fold only
  SMOKE_TEST=1 ...    fold 0 (unless FOLD_INDEX), seed 7 only, full epochs, writes results_smoke
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
GNN_DIR = PARENT / "gnn_sparse_configs"
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(GNN_DIR))

import frozen_pipeline as P
import pipeline_lowbudget as LB      # smri_nodes-fmri_adj GCN (retune run) code path
import gnn_lb as G                   # other sparse GNN configs code path

EXTRA_SEEDS = [7, 19, 31, 71, 97]
OLD_SEEDS = [13, 29, 47, 61, 83]
assert not set(EXTRA_SEEDS) & set(OLD_SEEDS)

# config -> (folder with the finished run, which code path trained it)
SOURCES = {
    "GCN-smri_nodes-fmri_adj-sparse": (PARENT / "retune_30trials" / "results", "LB"),
    "GCN-identity_nodes-fmri_adj-sparse": (GNN_DIR / "results" / "GCN-identity_nodes-fmri_adj-sparse", "G"),
    "GCN-smri_nodes-smri_cosine_adj-sparse": (GNN_DIR / "results" / "GCN-smri_nodes-smri_cosine_adj-sparse", "G"),
}


def log(msg):
    print(time.strftime("%H:%M:%S") + "  " + msg, flush=True)


def flag(name):
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes")


def load_best(src_dir, config, fold, ctx):
    """Saved best hyperparameters of the finished run, refusing anything that differs from it."""
    p = src_dir / f"{P.safe_name(config)}__fold{fold}__params.json"
    if not p.exists():
        raise FileNotFoundError(f"missing saved params: {p}")
    d = json.load(open(p))
    want = {"optuna_trials": 30, "sparse_pct": 0.1, "batch": 32,
            "max_epochs": P.MAX_EPOCHS, "patience": P.PATIENCE, "smoke": 0}
    bad = {k: (d.get(k), v) for k, v in want.items() if d.get(k) != v}
    if "lr_range" in d and list(d["lr_range"]) != [1e-5, 1e-3]:
        bad["lr_range"] = (d["lr_range"], [1e-5, 1e-3])
    if bad:
        raise RuntimeError(f"{p.name}: settings differ from the locked design: {bad}")
    if config.endswith("fmri_adj-sparse") and "smri_nodes" in config:
        sp = src_dir / "search_space.json"
        ss = json.load(open(sp))
        assert ss["lr"]["high"] == 1e-3 and ss["optuna_trials"] == 30, ss
    return d["best_params"]


def check_same_splits(ctx, src_dir):
    """The rebuilt folds must be identical to the folds of the finished run."""
    new = json.load(open(P.write_splits(ctx)))["folds"]
    old = json.load(open(src_dir / "splits.json"))["folds"]
    old = {f["fold"]: f for f in old}
    for f in new:
        o = old[f["fold"]]
        for k in ("test_study", "train", "val", "test"):
            if f[k] != o[k]:
                raise RuntimeError(f"fold {f['fold']}: {k} differs from the finished run's splits.json")
    log("splits identical to the finished run")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in SOURCES:
        sys.exit(f"usage: run_extra_seeds.py <config>, one of {list(SOURCES)}")
    config = sys.argv[1]
    src_dir, path = SOURCES[config]
    smoke = flag("SMOKE_TEST")
    results_dir = HERE / ("results_smoke" if smoke else "results") / config
    assert HERE in results_dir.parents
    results_dir.mkdir(parents=True, exist_ok=True)

    ctx = P.load_context(PARENT.parent, smoke=False, results_dir=results_dir)
    ctx.seeds = EXTRA_SEEDS[:1] if smoke else list(EXTRA_SEEDS)
    fold_env = os.environ.get("FOLD_INDEX")
    ctx.fold_keys = [int(fold_env)] if fold_env not in (None, "") else ([0] if smoke else list(ctx.folds.keys()))
    log(f"config={config} code_path={path} device={ctx.device} results_dir={results_dir}")
    log(f"seeds={ctx.seeds} folds={ctx.fold_keys} max_epochs={ctx.max_epochs} patience={ctx.patience} no tuning")
    check_same_splits(ctx, src_dir)

    meta = {"config": config, "extra_seeds": ctx.seeds, "old_seeds": OLD_SEEDS,
            "hyperparameters_from": str(src_dir), "note": "final training only, no Optuna"}
    mp = results_dir / "extra_seeds_run.json"
    if not mp.exists():
        mp.write_text(json.dumps(meta, indent=2))

    for fold in ctx.fold_keys:
        best = load_best(src_dir, config, fold, ctx)
        t0 = time.time()
        if path == "LB":
            cfg = LB.GCN_CONFIG
            assert cfg["name"] == config, (cfg["name"], config)
            if all(LB.seed_done(ctx, config, fold, s) for s in ctx.seeds):
                log(f"fold {fold}: complete, skipping"); continue
            ds, am, asd, ns = LB.build_splits(ctx, fold, cfg)
            log(f"fold {fold} (test={ctx.folds[fold]['test_study']}): best params {best}")
            LB.train_seeds(ctx, cfg, fold, best, ds, am, asd, ns)
        else:
            cfg = G.get_config(config)
            batch = G.batch_for(config)
            assert batch == 32, batch
            if all(LB.seed_done(ctx, config, fold, s) for s in ctx.seeds):
                log(f"fold {fold}: complete, skipping"); continue
            ds, am, asd, ns = G.build_splits(ctx, fold, cfg)
            log(f"fold {fold} (test={ctx.folds[fold]['test_study']}): best params {best}")
            G.train_seeds(ctx, cfg, fold, best, ds, am, asd, ns, batch)
        del ds
        P._free_cuda(ctx)
        log(f"fold {fold}: finished in {(time.time() - t0) / 60:.1f} min")
    if not smoke and all(LB.seed_done(ctx, config, f, s) for f in ctx.folds for s in ctx.seeds):
        (results_dir / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        log("COMPLETE")
    print("done", flush=True)


if __name__ == "__main__":
    main()
