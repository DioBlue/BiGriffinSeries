# Fixed Development Split Manifests

This directory stores the deterministic, sentence-grouped development split manifests used in the leakage-free evaluation protocol described in Section IV-J of the manuscript:

- `restaurant_dev0p1_splitseed2026_grouped.json` — SemEval-2014 Restaurant (`val_ratio=0.10`, `split_seed=2026`, grouped by sentence, near-stratified across sentiment classes)
- `laptop_dev0p1_splitseed2026_grouped.json` — SemEval-2014 Laptop (`val_ratio=0.10`, `split_seed=2026`, grouped by sentence, near-stratified across sentiment classes)
- `twitter_dev0p1_splitseed2026_grouped.json` — ACL-14 Twitter (`val_ratio=0.10`, `split_seed=2026`, grouped by sentence, near-stratified across sentiment classes)
- **MAMS** — uses the official `train.json` / `val.json` / `test.json` partition directly (no synthetic holdout split required).

Each JSON manifest stores only integer example indices (`train_indices`, `dev_indices`) and summary metadata (no raw benchmark text is redistributed). All aspects originating from the same sentence are kept in the same partition to prevent sentence-level train/dev leakage.
