#!/usr/bin/env python
"""Extra final seeds (7, 19, 31, 71, 97) for the MLP and RF baselines. No tuning.

HGB and SVR are deterministic (no seed effect), so they are not rerun.
Hyperparameters come from the saved params files (copied from D:\\Baselines-params into
params_src/, read-only). They are copied into the results dir because the pipeline looks for
<config>__fold{k}__params.json next to the outputs; with a params file present it skips Optuna.
Writes only under baselines_extra5/results (results_smoke for SMOKE_TEST=1).

  python baselines_extra5/run_extra_seeds_baselines.py MLP      # all 5 MLP configs
  python baselines_extra5/run_extra_seeds_baselines.py RF       # all 5 RF configs
  CONFIG=MLP-smri ... FOLD_INDEX=0 ...   one config / one fold
  SMOKE_TEST=1 ...   seed 7 only, fold 0 (unless FOLD_INDEX), writes results_smoke
"""
import json, os, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P

EXTRA_SEEDS = [7, 19, 31, 71, 97]
assert not set(EXTRA_SEEDS) & set(P.SEEDS_FINAL)
ORIG_SPLITS = [ROOT / "outputs/from_cpu_hm/splits.json", ROOT / "outputs/from_gpu16/splits.json"]


def log(m):
    print(time.strftime("%H:%M:%S") + "  " + m, flush=True)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("MLP", "RF"):
        sys.exit("usage: run_extra_seeds_baselines.py MLP|RF")
    model = sys.argv[1]
    smoke = os.environ.get("SMOKE_TEST", "0").lower() in ("1", "true", "yes")
    results_dir = HERE / ("results_smoke" if smoke else "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    for p in (HERE / "params_src").glob("*__params.json"):
        d = results_dir / p.name
        if not d.exists():
            shutil.copy2(p, d)

    ctx = P.load_context(ROOT, smoke=False, results_dir=results_dir)
    ctx.seeds = EXTRA_SEEDS[:1] if smoke else list(EXTRA_SEEDS)
    fe = os.environ.get("FOLD_INDEX")
    ctx.fold_keys = [int(fe)] if fe else ([0] if smoke else list(ctx.folds.keys()))

    # folds must be identical to the original runs
    new = {f["fold"]: f for f in json.load(open(P.write_splits(ctx)))["folds"]}
    for sp in ORIG_SPLITS:
        for f in json.load(open(sp))["folds"]:
            for k in ("test_study", "train", "val", "test"):
                assert f[k] == new[f["fold"]][k], (sp.name, f["fold"], k)
    log("splits identical to the original runs")

    only = os.environ.get("CONFIG")
    cfgs = [c for c in P.all_configs() if c["model"] == model and (not only or c["name"] == only)]
    assert cfgs, (model, only)
    meta = {"model": model, "extra_seeds": ctx.seeds, "old_seeds": P.SEEDS_FINAL,
            "params_from": "D:\\Baselines-params", "note": "final training only, no Optuna"}
    (results_dir / f"extra_seeds_run_{model}.json").write_text(json.dumps(meta, indent=2))
    log(f"model={model} configs={[c['name'] for c in cfgs]} seeds={ctx.seeds} folds={ctx.fold_keys} device={ctx.device}")

    for cfg in cfgs:
        for k in ctx.fold_keys:  # params must exist for every fold: never tune here
            assert P.load_params(ctx, cfg["name"], k) is not None, f"missing/incompatible params {cfg['name']} fold {k}"
        t0 = time.time()
        log(f"[run] {cfg['name']}")
        P.run_config(ctx, cfg)
        log(f"[done] {cfg['name']} in {(time.time() - t0) / 60:.1f} min")
        if not smoke and all(P.seed_done(ctx, cfg["name"], f, s, neural=(model == "MLP"))
                             for f in ctx.folds for s in ctx.seeds):
            (results_dir / f"{cfg['name']}.COMPLETE").write_text(time.strftime("%F %T") + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
