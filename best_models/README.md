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
| [stage2_a_initial](stage2_a_initial.zip) · [meta](stage2_a_initial.json) | 2026-05-26 | 725k | 158.80 ± 80.54 | Stage 2: first checkpoint trained with the target-speed factor (moving targets), 16envs, ep=35. |
| [stage2_b_scaled](stage2_b_scaled.zip) · [meta](stage2_b_scaled.json) | 2026-05-27 | 9.72M | 200.67 ± 54.41 | Stage 2: scaled up from stage2_a_initial, ep=120, antistretch (joint-extension) penalty added. |
| [stage2_c_scaled_more](stage2_c_scaled_more.zip) · [meta](stage2_c_scaled_more.json) | 2026-05-28 | 19.76M | 204.72 ± 57.91 | Stage 2: further scaled training on the same ep=120 moving-target setup. |
| [stage2_d_longer_episodes](stage2_d_longer_episodes.zip) · [meta](stage2_d_longer_episodes.json) | 2026-05-30 | 22.74M | 173.45 ± 26.24 | Stage 2: episode length extended to 150 steps to give more room to track a relocating target. |
| [stage2_e_longer_episodes_scaled](stage2_e_longer_episodes_scaled.zip) · [meta](stage2_e_longer_episodes_scaled.json) | 2026-05-31 | 28.88M | 186.03 ± 18.91 | Stage 2: largest moving-target run, ep=150, range-progress reward term added. |
| [stage3_a_long_episodes](stage3_a_long_episodes.zip) · [meta](stage3_a_long_episodes.json) | 2026-06-25 | 10.63M | 18802.57 ± 1022.57 | Stage 3: first continuous-sparring checkpoint (hit relocates target instead of ending episode), ep=1500. |
| [stage3_b_arena_sampling](stage3_b_arena_sampling.zip) · [meta](stage3_b_arena_sampling.json) | 2026-06-26 | 23.88M | 4782.93 ± 1428.15 | Stage 3: shorter episodes (ep=600) with arena-style rejection-sampled target placement, resumed from stages A/B. |
| [stage4_a_recovery_static](stage4_a_recovery_static.zip) · [meta](stage4_a_recovery_static.json) | 2026-06-27 | 6.83M | 2258.23 ± 249.76 | Stage 4: first checkpoint with the post-hit guard-recovery phase, static targets only, to isolate the guard-return behavior. |
| [stage4_b_recovery_resumed_moving](stage4_b_recovery_resumed_moving.zip) · [meta](stage4_b_recovery_resumed_moving.json) | 2026-06-27 | 60.45M | 2527.61 ± 368.66 | Stage 4: resumed from stage4_a_recovery_static with moving targets restored, trained at much larger scale. |
| [stage4_c_recovery_fresh_lowent](stage4_c_recovery_fresh_lowent.zip) · [meta](stage4_c_recovery_fresh_lowent.json) | 2026-06-27 | 60.01M | 1867.58 ± 289.97 | Stage 4: from-scratch restart under the same recovery mechanic with a lower entropy coefficient and fewer parallel environments. |
| [continuous_v5_51040000_steps](continuous_v5_51040000_steps.zip) · [meta](continuous_v5_51040000_steps.json) | 2026-06-27 | 51.04M | 1894.23 ± 414.92 | Stage 4: best continuous-sparring policy, used for the report's evaluation (99.3% hit rate over 2,700 attempts). |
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
