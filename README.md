# RBC cross-study brain-age: extra-seed runs

Code for the extra final-training seeds (7, 19, 31, 71, 97) added to the leave-one-study-out
brain-age benchmark (BHRC, CCNP, HBN, NKI, PNC; Glasser atlas, 356 parcels).

- `src/` - data build and shared pipeline (`pipeline.py`).
- `baselines_extra5/` - MLP (GPU) and RF (CPU) baselines with the extra seeds. Hyperparameters are
  read from `params_src/` (saved best params per config and fold); no tuning is done.
  HGB and SVR are deterministic, so they are not rerun.
- `sparsegcnlocally/seeds_extra5/` - the same for the three sparse GCN configs.

The imaging data and results are not included. Old seeds: 13, 29, 47, 61, 83.
