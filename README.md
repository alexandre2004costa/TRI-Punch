# MuJoCo Punch RL

This project trains and replays a PPO punching policy for the wheeled humanoid in `humanoid_punch.xml`.

The current training setup is intentionally simple:
- the robot is always the humanoid with the punch arm plus two wheels,
- PPO always controls the arm and wheels,
- the opponent face target is static by default but can move via `--target-speed-factor`,
- the MuJoCo frame skip is fixed in the scripts instead of exposed as a CLI option,
- target placement can still vary through categories, bucket filters, or legacy sampling.

## Files

- `humanoid_punch.xml`: MuJoCo model with the wheeled humanoid, punch arm, wheels, and opponent face target.
- `punch_env.py`: Gymnasium environment, target sampling, observations, reward logic, and contact hit detection.
- `train_punch_rl.py`: simplified PPO training entry point for the static arm+wheels policy.
- `watch_punch_policy.py`: replay a trained policy in the MuJoCo viewer using the same static arm+wheels setup.
- `test_punch_policy.py`: headless evaluation script that runs many episodes per target category and reports aggregate metrics.
- `main.py`: manual inspection mode for the model.
- `models/`: saved PPO policies and checkpoints (gitignored — local training output only).
- `best_models/`: curated checkpoints that represent meaningful project milestones, each with a `.json` sidecar and an indexed row in `best_models/README.md`.
- `scripts/promote_model.py`: copy a checkpoint from `models/` into `best_models/` and add it to the index.

## Setup

Install dependencies with:

```bash
python -m pip install -r requiremets.txt
```

Note: the dependency file is named `requiremets.txt` in this repo.

## Train

Start or resume the default training run:

```bash
python train_punch_rl.py
```

By default, training looks for the latest checkpoint for `models/different_targets`, resumes it if compatible, and otherwise starts a new PPO model. In category mode, if you do not pass `--total-timesteps` or `--total-tries`, the script trains one balanced pass over the selected target categories.

Train for a fixed number of PPO environment steps:

```bash
python train_punch_rl.py --total-timesteps 500000
```

Train for a fixed number of completed tries:

```bash
python train_punch_rl.py --total-tries 10000
```

Start a fresh model:

```bash
python train_punch_rl.py --new-model
```

Resume from a specific checkpoint:

```bash
python train_punch_rl.py --resume-from models/different_targets_240000_steps.zip
```

Save to a different output name:

```bash
python train_punch_rl.py --output models/static_close_middle
```

## Target Selection

Train all target categories with the default `3` tries per category:

```bash
python train_punch_rl.py
```

Train one balanced pass with more tries per category:

```bash
python train_punch_rl.py --tries-per-category 5
```

Train selected categories:

```bash
python train_punch_rl.py --target-categories close_low_right,far_top_left,far_middle_middle --tries-per-category 3
```

Train by target buckets:

```bash
python train_punch_rl.py --target-depths close,far --target-heights middle --target-sides all
```

Use legacy random target sampling instead of category buckets:

```bash
python train_punch_rl.py --target-mode legacy --total-tries 10000
```

## Watch

Replay the default saved policy:

```bash
python watch_punch_policy.py
```

Replay more slowly:

```bash
python watch_punch_policy.py --slowdown 2.0
```

Replay a specific checkpoint:

```bash
python watch_punch_policy.py --policy models/different_targets_240000_steps.zip
```

Replay selected target categories:

```bash
python watch_punch_policy.py --target-categories close_low_right,far_top_left --tries-per-category 2
```

Replay by target buckets:

```bash
python watch_punch_policy.py --target-depths close,far --target-heights middle --target-sides all
```

Replay against one fixed face target:

```bash
python watch_punch_policy.py --target 0.42,0.0,0.18
```

The watch script uses the same important environment choices as training: arm+wheels control, target motion controlled by `--target-speed-factor` (off by default), 35 episode steps by default, and fixed frame skip.

## Test

Evaluate a policy headlessly across all target categories and print aggregate metrics:

```bash
python test_punch_policy.py
```

Run more episodes per category and save full results to JSON:

```bash
python test_punch_policy.py --policy best_models/different_targets_3.zip --episodes-per-category 50 --output reports/eval.json
```

Restrict the test to a subset of buckets or specific categories:

```bash
python test_punch_policy.py --target-depths close,middle --target-heights middle
python test_punch_policy.py --target-categories close_low_right,far_top_left --episodes-per-category 30
```

The script prints a per-category and overall table with: hit rate, mean reward, closest hand-to-face distance, peak wind-up speed, facing alignment, punch-range error, and impact speed/force on successful hits. Use `--stochastic` to sample actions instead of taking the deterministic mean, `--verbose` for one line per episode, and `--dump-episodes` to include every episode record in the JSON output. Pass `--target-speed-factor 1.0` (or higher) to evaluate against moving targets; `0` keeps them static.

## Train Arguments

Use `python train_punch_rl.py --help` for the full CLI.

- `--total-timesteps`: optional PPO environment steps to train for.
- `--episode-steps`: hard maximum episode length. Default: `35`.
- `--target-mode`: `categories` or `legacy`. Default: `categories`.
- `--tries-per-category`: tries per category in category mode. Default: `3`.
- `--target-categories`: comma-separated category names, such as `close_low_right,far_top_left`.
- `--target-depths`: depth buckets: `close`, `middle`, `far`, or `all`.
- `--target-heights`: height buckets: `low`, `middle`, `top`, or `all`.
- `--target-sides`: side buckets: `left`, `middle`, `right`, or `all`.
- `--target-speed-factor`: speed multiplier for moving targets. `0` keeps the target static; `1.0` uses the default speed range; larger values move it faster. Default: `0.0`.
- `--total-tries`: stop after a fixed number of completed episodes.
- `--no-shuffle-target-categories`: keep target category order deterministic.
- `--num-envs`: number of parallel environments. Default: `4`.
- `--hidden-size` and `--num-layers`: policy network width and depth.
- `--learning-rate`, `--n-steps`, `--batch-size`, `--n-epochs`, `--gamma`, `--gae-lambda`, `--clip-range`, `--ent-coef`, `--vf-coef`, `--max-grad-norm`: PPO hyperparameters.
- `--checkpoint-freq`: checkpoint interval. Default: `20000`.
- `--eval-episodes`: final evaluation episodes. Default: `10`.
- `--seed`: random seed. Default: `7`.
- `--output`: saved model base path. Default: `models/different_targets`.
- `--device`: `auto`, `cpu`, or `cuda`. Default: `auto`.
- `--resume-from`: optional compatible PPO model to continue training from.
- `--new-model`: start fresh instead of auto-resuming.
- `--tensorboard-log`: optional TensorBoard log directory.

Removed training options:
- `--control-mode`: training is fixed to arm+wheels.
- `--frame-skip`: fixed internally.
- curriculum and transfer flags: removed to keep the training script easier to follow.

## Watch Arguments

Use `python watch_punch_policy.py --help` for the full CLI.

- `--policy`: PPO model to load. Default: `models/different_targets.zip`.
- `--episode-steps`: hard maximum episode length. Default: `35`.
- `--seed`: replay seed. Default: `11`.
- `--slowdown`: viewer slowdown factor. `2.0` means half speed. Default: `1.0`.
- `--target`: optional fixed opponent face target as `x,y,z`.
- `--target-mode`: `categories` or `legacy`. Default: `categories`.
- `--tries-per-category`: replay episodes per category before cycling. Default: `1`.
- `--target-categories`, `--target-depths`, `--target-heights`, `--target-sides`: choose the same target buckets used for training.
- `--target-speed-factor`: speed multiplier for moving targets during replay. `0` keeps the target static; `1.0` uses the default speed range; larger values move it faster. Default: `0.0`.
- `--no-shuffle-target-categories`: keep replay order deterministic.
- `--multi-agent`, `--defense-mode`, `--kamikaze`, `--opp-policy`: load the two-robot scene and pit `--policy` against a frozen `--opp-policy` checkpoint.
- `--continuous`: keep simulating without resetting on hit or timeout, so both policies keep fighting instead of restarting each episode.

Removed watch options:
- `--control-mode`: replay is fixed to arm+wheels.
- `--frame-skip`: fixed internally to match training.

## Test Arguments

Use `python test_punch_policy.py --help` for the full CLI.

- `--policy`: PPO model to evaluate. Default: `models/different_targets.zip`.
- `--episodes-per-category`: evaluation episodes per target category. Default: `20`.
- `--episode-steps`: hard maximum episode length. Default: `35`.
- `--seed`: evaluation seed. Default: `11`.
- `--stochastic`: sample actions stochastically instead of deterministically.
- `--target-categories`, `--target-depths`, `--target-heights`, `--target-sides`: choose the same target buckets used for training.
- `--target-speed-factor`: speed multiplier for moving targets during evaluation. `0` keeps the target static; `1.0` uses the default speed range; larger values move it faster. Default: `0.0`.
- `--output`: optional path to save aggregated results as JSON.
- `--dump-episodes`: include per-episode records in the JSON output.
- `--verbose`: print one line per episode instead of a periodic progress update.

## Replaying / evaluating a model in its training conditions

Because `train_punch_rl.py` writes a `<output>.json` sidecar next to every saved model with the full training args, both `watch_punch_policy.py` and `test_punch_policy.py` accept `--from-sidecar` to reproduce those env conditions automatically:

```bash
python watch_punch_policy.py --from-sidecar models/different_targets.json
python test_punch_policy.py --from-sidecar models/different_targets.json
```

The flag accepts either the `.json` sidecar or the `.zip` next to it. When set, the script auto-fills env-shaping args (`--episode-steps`, `--target-mode`, `--target-categories`, `--target-depths/-heights/-sides`, `--target-speed-factor`, target-category shuffling) and resolves `--policy` to the model the sidecar describes. Any explicit CLI flag still takes precedence, so you can replay the trained config but, say, with a moving target for stress-testing:

```bash
python watch_punch_policy.py --from-sidecar models/different_targets.json --target-speed-factor 1.0
```

Replay-only knobs (`--slowdown`, `--seed`, `--tries-per-category`, `--episodes-per-category`, `--output`, `--verbose`, `--stochastic`) are never overwritten by the sidecar.

## Promoting a model to `best_models/`

`train_punch_rl.py` writes a `<output>.json` sidecar next to every final saved model, capturing the full CLI args, total trained timesteps, git commit, and final eval metrics. To keep a checkpoint as a project milestone, copy it into `best_models/` with the promotion script:

```bash
python scripts/promote_model.py models/different_targets.zip \
    --name different_targets_5 \
    --description "One line: what this model represents in the project."
```

This copies the `.zip` and `.json` into `best_models/` and appends a row to `best_models/README.md`. See that file for the full model index and the table of existing entries.

## Notes

- The policy action space is 5 values: 3 arm commands and 2 wheel velocity commands.
- Saved checkpoints must match the current action and observation spaces to resume or replay.
- Hits are detected from MuJoCo contact between `punch_hand_geom` and `opponent_head_geom`.
- Replay prints hit impact speed, contact force, punch range, facing alignment, and miss details.
- `punch_range` is the shoulder-to-face distance used for range shaping.
- `facing_alignment` is the horizontal dot product between torso forward direction and target direction.
- Target categories combine distance, height, and side buckets, for example `close_low_right`, `middle_top_left`, and `far_middle_middle`.
- The reward includes three real-robot safety terms: a quadratic action-rate penalty for smoothness, a deadband penalty when arm joint velocity exceeds `ARM_QVEL_SAFETY_LIMIT = [4.0, 7.0, 8.0]` rad/s, and a deadband penalty when actuator torque exceeds 80% of the XML `forcerange`. Peak joint velocity and torque per episode are surfaced in `info` as `max_arm_qvel` / `max_arm_torque` and reported by `test_punch_policy.py` as the `Vmax` / `Tmax` columns. Tune via the `ACTION_RATE_PENALTY_COEF`, `QVEL_SAFETY_PENALTY_COEF`, and `TORQUE_SAFETY_PENALTY_COEF` constants in `punch_env.py`.
- Target categories pick the **starting** position of an episode. When `--target-speed-factor > 0`, the target then drifts and bounces inside the bounding box of all *selected* categories — not just the starting bucket — so motion is meaningful when training on multiple categories. Selecting a single category keeps motion contained to that bucket.
