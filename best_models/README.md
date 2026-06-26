# Best models

Curated checkpoints that represent meaningful steps of the punch-RL project. Each
new entry should have a JSON sidecar next to its `.zip` (written automatically by
`train_punch_rl.py`) with the exact training args, git commit, and final eval
metrics. Add new entries with `python scripts/promote_model.py`.

The table is ordered oldest → newest. Entries with `[meta]` next to the name have
a structured sidecar; older entries (backfilled from git history) only have a
description.

<!-- BEGIN MODEL TABLE -->
| Model | Date | Steps | Mean reward | Description |
|---|---|---|---|---|
| [best_punch](best_punch.zip) | 2026-04-29 | ? | ? | First decent punch policy after adding wheels. Static random targets, single-zone training. (Backfilled from commit `6628abc`.) |
| [different_targets](different_targets.zip) | 2026-04-29 | ? | ? | First version that splits training across per-area target categories instead of one random zone. (Backfilled from commit `5f8c018`.) |
| [different_targets_2](different_targets_2.zip) | 2026-04-30 | ? | ? | Per-area training restricted to a subset of zones — an experiment in focused-zone curricula. (Backfilled from commit `f505704`.) |
| [different_targets_backslap](different_targets_backslap.zip) | 2026-04-30 | ? | ? | Backslap variant: same per-area setup but the policy learned a backhand strike. Kept as a stylistic comparison. (Backfilled from commit `2ac734f`.) |
| [different_targets_3](different_targets_3.zip) | 2026-05-06 | ~200k tries | ? | First model trained with the simplified post-restructure script. 200,000 tries, all categories, no smoothness penalties. (Backfilled from commit `8991cd9`.) |
| [different_targets_4](different_targets_4.zip) | 2026-05-07 | ~50k tries | ? | First model with the real-robot safety / smoothness terms (action-rate, joint-velocity deadband, torque deadband). 50,000 tries. (Backfilled from commit `6adc593`.) |
| [df3](df3.zip) · [meta](df3.json) | 2026-05-26 | 725k | 158.80 ± 80.54 | 16envs 27000tries on moving 1.1x targets |
| [antistretch8](antistretch8.zip) · [meta](antistretch8.json) | 2026-05-27 | 9.72M | 200.67 ± 54.41 | antistretch8 16envs 81000tries on 120 episode steps |
| [antistretch9](antistretch9.zip) · [meta](antistretch9.json) | 2026-05-28 | 19.76M | 204.72 ± 57.91 | antistretch9 16envs 405000tries on 120 episode steps |
| [antistretch13](antistretch13.zip) · [meta](antistretch13.json) | 2026-05-30 | 22.74M | 173.45 ± 26.24 | antistretch13 16envs 243000tries on 150 episode steps |
| [antistretch14](antistretch14.zip) · [meta](antistretch14.json) | 2026-05-31 | 28.88M | 186.03 ± 18.91 | antistretch14 16envs 243000tries on 150 episode steps (+reward range_progress) |
| [continuous1](continuous1.zip) · [meta](continuous1.json) | 2026-06-25 | 10.63M | 18802.57 ± 1022.57 | continuous punching first version (new reward and training logic) |
| [continuous2](continuous2.zip) · [meta](continuous2.json) | 2026-06-26 | 26.86M | 7335.63 ± 622.16 | continuous2 robot repositions better |
<!-- END MODEL TABLE -->

## How to add a new entry

1. Train with `python train_punch_rl.py …`. The final model and its
   `models/<name>.json` sidecar are written automatically.
2. Promote it:

   ```bash
   python scripts/promote_model.py models/<name>.zip \
       --name <stable_name_for_best_models> \
       --description "One line: what this model represents in the project."
   ```

   The script copies the `.zip` and `.json` into `best_models/` and appends a row
   to the table above. Re-running with the same `--name` (and `--force`) updates
   the existing row in place.

## Notes on backfilled entries

The first six rows above were promoted before `train_punch_rl.py` wrote
sidecars, so they have no `.json` next to them and the Steps / Mean reward
columns are unknown. If you re-evaluate any of them with
`test_punch_policy.py`, feel free to edit the row with the measured numbers.
