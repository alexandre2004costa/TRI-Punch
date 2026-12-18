# Usage reference

Every script and flag in the project. For installation and a quick start, see the [README](../README.md).

Run all commands from the repository root. **On macOS, use `mjpython` instead of `python`** for anything
that opens the MuJoCo viewer (`watch_*.py`, `main.py` and `gen_tournament.py --render`). It is installed
together with the `mujoco` package. Headless scripts work with plain `python`.

`models/different_targets.zip` is the default policy of `watch_punch_policy.py` and `test_punch_policy.py`,
but it is local training output and isn't in the repository, so pass `--policy` explicitly.

## Shared flags

Most scripts below accept the same target-selection flags, since both pipelines sample from the same
27 `depth_height_side` category grid (e.g. `close_low_right`, `middle_top_left`, `far_middle_middle`):

| Flag | Default | Used by | Description |
|---|---|---|---|
| `--target-categories CATS` | unset (all categories) | all train/watch/test scripts | Comma-separated explicit categories, e.g. `close_low_right,far_top_left`. |
| `--target-depths {close,middle,far,all}` | unset (all) | all train/watch/test scripts | Comma-separated depth buckets. |
| `--target-heights {low,middle,top,all}` | unset (all) | all train/watch/test scripts | Comma-separated height buckets. |
| `--target-sides {left,middle,right,all}` | unset (all) | all train/watch/test scripts | Comma-separated side buckets. |
| `--target-speed-factor F` | `0.0` | all train/watch/test scripts | Speed multiplier for moving targets; `0` keeps the target static, `1.0` uses the default moving-target speed range. |
| `--no-shuffle-target-categories` | shuffle on | `train_punch_rl.py`, `watch_punch_policy.py`, `train_continuous.py`, `watch_punch_policy_continuous.py` | Keep category order deterministic instead of shuffled (not exposed by the `test_*` scripts, which always sweep every category). |

`--target-mode` and `--tries-per-category` (how often each category repeats before cycling) vary by script instead of sharing one default:

| Script | `--target-mode` choices (default) | `--tries-per-category` default |
|---|---|---|
| `train_punch_rl.py` | `categories` / `legacy` (`categories`) | `3` |
| `watch_punch_policy.py` | `categories` / `legacy` (`categories`) | `1` |
| `train_continuous.py` | `categories` / `legacy` / `random` (`random`) | `3` |
| `watch_punch_policy_continuous.py` | `categories` / `legacy` (`categories`) | `1` |
| `test_punch_policy.py` | n/a — always sweeps every category | n/a (use `--episodes-per-category` instead) |
| `test_continuous_punch_policy.py` | n/a — always sweeps every category | `1` (repeats controlled by `--runs` instead) |

### Train

```bash
# Target practice / duel pipeline
python train_punch_rl.py
python train_punch_rl.py --multi-agent --defense-mode --total-timesteps 2000000 --num-envs 16

# Continuous-sparring pipeline
python train_continuous.py
```

Both training scripts share the same PPO/network/checkpointing flags, only differing in a few defaults:

| Flag | `train_punch_rl.py` default | `train_continuous.py` default | Description |
|---|---|---|---|
| `--total-timesteps N` | unset | unset | Steps to train for; if omitted, category mode does one balanced pass over all targets (legacy mode trains until Space is pressed). |
| `--episode-steps N` | `150` | `600` | Steps per episode before truncation. |
| `--hidden-size N` | `64` | `64` | Policy/value MLP hidden width. |
| `--num-layers N` | `2` | `2` | Policy/value MLP depth. |
| `--learning-rate F` | `3e-4` | `3e-4` | PPO learning rate. |
| `--n-steps N` | `1024` | `2048` | PPO rollout length per environment. |
| `--batch-size N` | `256` | `256` | PPO minibatch size. |
| `--n-epochs N` | `10` | `10` | PPO epochs per update. |
| `--gamma F` | `0.99` | `0.99` | Discount factor. |
| `--gae-lambda F` | `0.95` | `0.95` | GAE lambda. |
| `--clip-range F` | `0.2` | `0.2` | PPO clip range. |
| `--ent-coef F` | `0.0` | `0.003` | Entropy bonus; `train_continuous.py` needs a small nonzero value to keep exploring drive-then-punch behavior instead of collapsing onto a single safe routine early (see the script's `--help` for the full rationale). |
| `--vf-coef F` | `0.5` | `0.5` | Value-loss coefficient. |
| `--max-grad-norm F` | `0.5` | `0.5` | Gradient-clipping norm. |
| `--checkpoint-freq N` | `20000` | `20000` | Environment steps between checkpoint saves. |
| `--eval-episodes N` | `10` | `10` | Episodes used for the final evaluation written to the sidecar. |
| `--seed N` | `7` | `7` | RNG seed. |
| `--output PATH` | `models/different_targets` | `models/continuous` | Output stem; writes `<output>.zip` and `<output>.json`. |
| `--device {auto,cpu,cuda}` | `auto` | `auto` | PyTorch device for PPO. |
| `--resume-from PATH` | unset | unset | Continue training from an existing checkpoint instead of starting fresh. |
| `--new-model` | off | off | Force a new PPO model instead of auto-resuming the latest checkpoint at `--output`. |
| `--tensorboard-log DIR` | unset | unset | Optional TensorBoard log directory. |
| `--num-envs N` | `4` | `4` | Number of parallel environments. |

`train_punch_rl.py` also has three duel-pipeline-only flags:

| Flag | Default | Description |
|---|---|---|
| `--kamikaze` | off | Makes the target actively chase the robot's chest instead of staying put. |
| `--defense-mode` | off | Enables body-damage penalties and blocking rewards. |
| `--multi-agent` | off | Enables the 2-robot self-play mode (see the opponent note below). |

There is no flag for the training opponent: `punch_env.py` always loads `models/different_targets.zip`. Copy
the generation you want to fight to that path first, and pass a different `--output` so training doesn't resume
from or overwrite it. If the file is missing, the opponent has no policy.

`train_continuous.py` also has three staged-pipeline-only flags:

| Flag | Default | Description |
|---|---|---|
| `--total-hits N` | unset | Stop after this many successful hits instead of by step count. |
| `--post-hit-recovery-steps N` | `25` | Steps after a hit during which the new target is hidden from observation and only the guard-return reward is active; `0` disables the recovery phase entirely. |
| `--target-timeout-steps N` | `150` | Live (non-recovery) steps to let a target sit unhit before it gives up and relocates on its own; `0` disables the timeout. |

### Watch (MuJoCo viewer)

```bash
# Solo target practice
python watch_punch_policy.py --policy models/gen_5.zip

# Two policies dueling, with randomized spawn position so repeated matches don't play out identically
python watch_punch_policy.py --multi-agent --defense-mode \
    --policy models/gen_116.zip --opp-policy models/gen_25.zip \
    --position-jitter 0.05 --yaw-jitter-deg 15

# Keep fighting without resetting on hit/timeout, and remove the episode time limit
python watch_punch_policy.py --multi-agent --defense-mode --continuous --no-episode-limit \
    --policy models/gen_116.zip --opp-policy models/gen_25.zip

# Continuous-sparring pipeline
python watch_punch_policy_continuous.py --policy best_models/continuous_v5_51040000_steps.zip \
    --from-sidecar best_models/continuous_v5_51040000_steps.json
```

Close the viewer window to stop. In `gen_tournament.py --render` (below), press **SPACE** to
pause/resume without losing the current frame.

Flags shared by both watch scripts (plus the target-selection flags from the top of this section):

| Flag | `watch_punch_policy.py` default | `watch_punch_policy_continuous.py` default | Description |
|---|---|---|---|
| `--policy PATH` | `models/different_targets.zip` | `best_models/continuous_v5_51040000_steps` | Checkpoint to replay. |
| `--from-sidecar PATH` | unset | unset | Load env-shaping args from a training sidecar (`.json` or the `.zip` next to it) so replay matches training conditions; explicit flags still win. |
| `--episode-steps N` | `35` | `600` | Steps per episode before truncation. |
| `--seed N` | `11` | unset (fresh randomness every run) | RNG seed for target placement. |
| `--slowdown F` | `1.0` | `1.0` | Wall-clock slowdown factor; `2.0` plays at half speed. |
| `--target X,Y,Z` | unset | unset | Optional fixed opponent-face target, e.g. `0.42,0.0,0.18`, overriding `--target-mode` sampling. |

`watch_punch_policy.py` also exposes the duel/self-play controls:

| Flag | Default | Description |
|---|---|---|
| `--kamikaze` | off | Makes the target chase the robot's chest. |
| `--defense-mode` | off | Enables body-damage penalties and blocking rewards. |
| `--multi-agent` | off | Enables 2-robot self-play mode. |
| `--opp-policy PATH` | unset | Opponent checkpoint, e.g. `models/gen_7.zip` (required for `--multi-agent`). |
| `--continuous` | off | Keep simulating without resetting on hit/timeout, so both policies fight continuously. |
| `--position-jitter F` | `0.0` | Max ± meters to randomize each robot's spawn x/y per reset (try `0.05` for duels). |
| `--yaw-jitter-deg F` | `0.0` | Max ± degrees to randomize each robot's spawn yaw per reset (try `15.0` for duels). |
| `--no-episode-limit` | off | Remove the episode step timeout; the episode only ends on a hit (or never, combined with `--continuous`). |

`watch_punch_policy_continuous.py` also exposes the recovery-phase controls:

| Flag | Default | Description |
|---|---|---|
| `--post-hit-recovery-steps N` | `0` (off) | Must match what the policy was trained with (`train_continuous.py` defaults to `25`) or the guard-return behavior won't engage. `--from-sidecar` fills this in automatically for a model's final save. |
| `--target-timeout-steps N` | `150` | Live steps before an unhit target gives up and relocates on its own. |
| `--recovery-pause F` | `0.5` | Seconds after a hit spent on the old target/arm-reset animation before the next target appears; `0` disables the pause. |

### Test (headless evaluation)

```bash
python test_punch_policy.py --policy models/gen_5.zip --episodes-per-category 20
python test_continuous_punch_policy.py --policy best_models/continuous_v5_51040000_steps.zip
```

Both scripts also accept `--from-sidecar <model>.json` to replay/evaluate under the exact conditions a
checkpoint was trained with.

Flags shared by both test scripts (plus the target-selection flags from the top of this section):

| Flag | `test_punch_policy.py` default | `test_continuous_punch_policy.py` default | Description |
|---|---|---|---|
| `--policy PATH` | `models/different_targets.zip` | `best_models/continuous_v5_51040000_steps.zip` | Checkpoint to evaluate. |
| `--from-sidecar PATH` | unset | unset | Load env-shaping args from a training sidecar; explicit flags still win. Target sampling is always the full categorized sweep regardless of the sidecar. |
| `--episode-steps N` | `35` | `600` | Steps per episode before truncation. |
| `--seed N` | `11` | `11` | RNG seed. |
| `--stochastic` | off (deterministic actions) | off (deterministic actions) | Sample actions stochastically instead of taking the deterministic mean. |
| `--output PATH` | unset | unset | Optional path to save full results as JSON. |

`test_punch_policy.py` only:

| Flag | Default | Description |
|---|---|---|
| `--episodes-per-category N` | `20` | Evaluation episodes per target category. |
| `--dump-episodes` | off | Include per-episode records in the JSON output. |
| `--verbose` | off | Print one line per episode instead of periodic progress updates. |

`test_continuous_punch_policy.py` only:

| Flag | Default | Description |
|---|---|---|
| `--runs N` | `20` | Independent passes through all selected categories, averaged for the summary statistics. |
| `--tries-per-category N` | `1` | Times each category appears within a single run's shuffled sequence. |
| `--max-steps-per-target N` | `250` | Steps to spend pursuing one target before giving up (counted as a miss) and forcing the next one. |
| `--post-hit-recovery-steps N` | `0` (off) | Must match the policy's training value or guard-return won't engage; `--from-sidecar` fills this in automatically. |
| `--dump-attempts` | off | Include per-attempt records in the JSON output. |
| `--csv PATH` | unset | Save the per-category summary table (plus an OVERALL row) as CSV. |
| `--attempts-csv PATH` | unset | Save every individual attempt as a CSV row (category, hit, valid punch, impact speed/force, etc.) for histograms/scatter plots. |

### Tournament: rank the self-play generations against each other

```bash
python gen_tournament.py                      # headless round-robin over all models/gen_*.zip
python gen_tournament.py --render --rounds 1   # watch it happen in the viewer instead
```

Each pairing plays several matches with both models taking turns as the actively-judged side, and every
match starts from a slightly randomized spawn so repeated matches don't always play out the same way.
See the script's module docstring for the exact win condition and match structure.

| Flag | Default | Description |
|---|---|---|
| `--models-dir PATH` | `models/` | Directory to scan for checkpoints. |
| `--pattern GLOB` | `gen_*.zip` | Glob pattern selecting which checkpoints enter the tournament. |
| `--rounds N` | `2` | Matches with each model as hero against every other model; total games per pair = `2 x rounds`. |
| `--episode-steps N` | `35` | Steps per match before truncation. |
| `--defense-mode` / `--no-defense-mode` | on | Enable/disable the body-damage loss condition (matches self-play training conditions). |
| `--position-jitter F` | `0.05` | Max ± meters to randomize each robot's spawn x/y per match. |
| `--yaw-jitter-deg F` | `15.0` | Max ± degrees to randomize each robot's spawn yaw per match. |
| `--seed N` | `11` | RNG seed. |
| `--stochastic` | off | Sample actions stochastically instead of taking the deterministic mean. |
| `--verbose` | off | Print one line per match. |
| `--output PATH` | unset | Save full match records and standings as JSON. |
| `--render` | off | Open the MuJoCo viewer and play every match visually instead of headless (closing the window early still reports standings so far). |
| `--slowdown F` | `1.0` | Wall-clock slowdown factor for `--render` playback. |
| `--match-pause F` | `1.0` | Seconds to pause after each match when `--render` is set. |

## Promoting a model to `best_models/`

`train_punch_rl.py` / `train_continuous.py` write a `<output>.json` sidecar next to every final saved
model (CLI args, total trained timesteps, git commit, final eval metrics). To keep a checkpoint as a
project milestone:

```bash
python scripts/promote_model.py models/<name>.zip \
    --name <stable_name_for_best_models> \
    --description "One line: what this model represents in the project."
```

This copies the `.zip` and `.json` into `best_models/` and appends a row to `best_models/README.md`,
which is the authoritative index of curated checkpoints.

| Flag | Default | Description |
|---|---|---|
| `source` (positional) | — | Path to the `.zip` checkpoint to promote, e.g. `models/different_targets.zip`. |
| `--name NAME` | source filename without `.zip` | Target stem inside `best_models/`. |
| `--description TEXT` | — (required) | One-line human description for the index table. |
| `--metadata PATH` | the `.json` next to `source` | Override the metadata sidecar path. |
| `--allow-missing-metadata` | off | Promote even if no JSON sidecar is found (for legacy pre-sidecar models). |
| `--force` | off | Overwrite an existing `best_models/` entry with the same name. |

## Notes

- The policy action space is 5 values: 3 arm commands and 2 wheel velocity commands. Saved checkpoints
  must match the current action/observation spaces to resume or replay.
- Hits are detected from MuJoCo contact between the hand geometry and the target/opponent-head geometry.
- The reward includes real-robot-oriented safety terms (action-rate smoothness, joint-velocity and
  actuator-torque deadband penalties) — see [the report](report.pdf) for the full reward design writeup.
- Target categories combine distance, height, and side buckets, e.g. `close_low_right`,
  `middle_top_left`, `far_middle_middle`.
