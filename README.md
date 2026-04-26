# MuJoCo Punch RL

This project trains a right-arm punching policy in MuJoCo using PPO.

The agent learns to:
- start from a guard pose,
- punch toward an opponent face target,
- adapt to wider side, low, and high target placements,
- land through physical hand/head contact,
- commit to one punch attempt per episode without redirecting,
- and reset if it misses or takes too long.

## Files

- `humanoid_punch.xml`: MuJoCo model with the humanoid, punch arm, and opponent face target.
- `punch_env.py`: Gymnasium environment, contact-force hit detection, and reward logic.
- `train_punch_rl.py`: PPO training entry point.
- `watch_punch_policy.py`: Replay a trained PPO policy in the viewer.
- `main.py`: Manual inspection mode for the arm and model.
- `models/`: Saved PPO checkpoints and final trained policies.

## Setup

Install dependencies with:

```bash
python -m pip install -r requiremets.txt
```

Note:
- The file is named `requiremets.txt` in this repo.
- PPO depends on `torch`, `stable-baselines3`, and `gymnasium`.

## Main Commands

### 1. Inspect the model manually

This opens the MuJoCo viewer without RL control.

```bash
python main.py
```

Inside the viewer:
- use the MuJoCo control panel sliders to move the arm,
- press `R` to reset to guard pose,
- press `Space` to print the current arm pose.

### 2. Train a PPO policy

Default training run:

```bash
python train_punch_rl.py
```

By default this resumes the latest checkpoint in `models/` and keeps training until you press `Space`.
The training target also moves forward and sideways during each episode so the policy learns to hit a dodging head.

This saves:
- the final PPO policy in `models/punch_policy_ppo.zip`
- periodic checkpoints in `models/`

Example with custom training length:

```bash
python train_punch_rl.py --total-timesteps 500000
```

Start a new policy instead of resuming the latest checkpoint:

```bash
python train_punch_rl.py --new-model
```

Example with TensorBoard logs:

```bash
python train_punch_rl.py --tensorboard-log runs/punch
```

Continue training from an existing PPO checkpoint:

```bash
python train_punch_rl.py --resume-from models/punch_policy_ppo --total-timesteps 250000
```

### 3. Watch a trained policy

Replay the default saved PPO model:

```bash
python watch_punch_policy.py
```

Replay more slowly:

```bash
python watch_punch_policy.py --slowdown 2.0
```

Replay against a fixed face target:

```bash
python watch_punch_policy.py --target 0.42,0.0,0.18
```

Replay a specific checkpoint:

```bash
python watch_punch_policy.py --policy models/punch_policy_ppo_240000_steps
```

## Training Arguments

Use `python train_punch_rl.py --help` to see the full CLI.

### Episode and task structure

- `--total-timesteps`: optional total PPO environment steps to train for. Default: train until `Space` is pressed
- `--episode-steps`: hard maximum episode length. Default: `20`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--static-target`: keep the opponent head still instead of moving it during training. Default: off

### Network and PPO hyperparameters

- `--hidden-size`: hidden width for each MLP layer. Default: `64`
- `--learning-rate`: PPO learning rate. Default: `3e-4`
- `--n-steps`: rollout length before PPO updates. Default: `1024`
- `--batch-size`: minibatch size. Default: `256`
- `--n-epochs`: PPO optimization epochs per rollout. Default: `10`
- `--gamma`: reward discount factor. Default: `0.99`
- `--gae-lambda`: GAE lambda. Default: `0.95`
- `--clip-range`: PPO clipping range. Default: `0.2`
- `--ent-coef`: entropy bonus coefficient. Default: `0.0`
- `--vf-coef`: value loss coefficient. Default: `0.5`
- `--max-grad-norm`: gradient clipping norm. Default: `0.5`

### Output and evaluation

- `--checkpoint-freq`: save a checkpoint every N training steps. Default: `20000`
- `--eval-episodes`: number of final evaluation episodes after training. Default: `10`
- `--seed`: random seed. Default: `7`
- `--output`: base path for the saved final model. Default: `models/punch_policy_ppo`
- `--resume-from`: optional existing PPO model path to continue training from. Default: latest checkpoint in `models/`
- `--new-model`: start a fresh PPO model instead of resuming the latest checkpoint. Default: off
- `--tensorboard-log`: optional directory for TensorBoard logs. Default: not set

## Watch Arguments

Use `python watch_punch_policy.py --help` to see the full CLI.

- `--policy`: path to the PPO model to load. Default: `models/punch_policy_ppo`
- `--episode-steps`: hard maximum episode length. Default: `20`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--seed`: reset seed used for replay. Default: `11`
- `--static-target`: keep the opponent head still instead of moving it during replay. Default: off
- `--slowdown`: viewer slowdown factor. `2.0` means half speed. Default: `1.0`
- `--target`: optional fixed opponent face target as `x,y,z`. Default: random target

## Typical Workflow

### Train from scratch

```bash
python train_punch_rl.py
```

### Watch the latest trained model

```bash
python watch_punch_policy.py --slowdown 2.0
```

### Continue training from the latest model

```bash
python train_punch_rl.py --resume-from models/punch_policy_ppo --total-timesteps 250000
```

### Evaluate on one fixed face position

```bash
python watch_punch_policy.py --target 0.42,0.0,0.18 --slowdown 2.0
```

## Notes

- If you change the target geometry, reward logic, or episode structure, retraining is recommended.
- Hits are detected from MuJoCo contact between `punch_hand_geom` and `opponent_head_geom`; replay prints the measured normal contact force.
- Random target placement now mixes standard face positions with harder side, low, and high targets.
- Episodes now end only on a hit or when the episode time limit is reached.
- The replay script expects the model path without the `.zip` suffix when using the defaults or SB3-style save paths.
- Saved artifacts are organized under `models/` to keep the workspace cleaner.
- When using `--resume-from`, PPO continues from the loaded weights instead of starting from scratch.
