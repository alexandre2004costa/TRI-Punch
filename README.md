# MuJoCo Punch RL

This project trains a right-arm punching policy in MuJoCo using PPO.

The agent learns to:
- start from a guard pose,
- punch toward an opponent face target,
- commit to one punch attempt per episode,
- and reset if it misses or takes too long.

## Files

- `humanoid_punch.xml`: MuJoCo model with the humanoid, punch arm, and opponent face target.
- `punch_env.py`: Gymnasium environment and reward logic.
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

This saves:
- the final PPO policy in `models/punch_policy_ppo.zip`
- periodic checkpoints in `models/`

Example with custom training length:

```bash
python train_punch_rl.py --total-timesteps 500000
```

Example with TensorBoard logs:

```bash
python train_punch_rl.py --tensorboard-log runs/punch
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

### 4. Train the duel experiment

This runs the new two-humanoid setup:
- fighter A is PPO-controlled,
- fighter B is a scripted opponent,
- the first fighter to hit the other in the head wins.

```bash
python train_duel_rl.py
```

This saves:
- the final duel policy in `models/duel_policy_ppo.zip`
- periodic duel checkpoints in `models/`

### 5. Watch the duel experiment

```bash
python watch_duel_policy.py
```

Replay more slowly:

```bash
python watch_duel_policy.py --slowdown 2.0
```

## Training Arguments

Use `python train_punch_rl.py --help` to see the full CLI.

### Episode and task structure

- `--total-timesteps`: total PPO environment steps to train for. Default: `250000`
- `--episode-steps`: hard maximum episode length. Default: `180`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--strike-deadline-steps`: setup time allowed before a punch must commit. Default: `70`
- `--strike-window-steps`: number of steps allowed after commitment for the punch to land. Default: `28`
- `--strike-commit-speed`: forward speed threshold that marks the punch as committed. Default: `0.75`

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
- `--tensorboard-log`: optional directory for TensorBoard logs. Default: not set

## Watch Arguments

Use `python watch_punch_policy.py --help` to see the full CLI.

- `--policy`: path to the PPO model to load. Default: `models/punch_policy_ppo`
- `--episode-steps`: hard maximum episode length. Default: `180`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--strike-deadline-steps`: setup time allowed before a punch must commit. Default: `70`
- `--strike-window-steps`: number of steps allowed after commitment for the punch to land. Default: `28`
- `--strike-commit-speed`: forward speed threshold that marks the punch as committed. Default: `0.75`
- `--seed`: reset seed used for replay. Default: `11`
- `--slowdown`: viewer slowdown factor. `2.0` means half speed. Default: `1.0`
- `--target`: optional fixed opponent face target as `x,y,z`. Default: random target

## Duel Training Arguments

Use `python train_duel_rl.py --help` to see the full CLI.

- `--total-timesteps`: total PPO environment steps to train for. Default: `300000`
- `--episode-steps`: hard maximum duel length. Default: `140`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--opponent-delay-min`: minimum steps before the scripted opponent starts its attack. Default: `12`
- `--opponent-delay-max`: maximum steps before the scripted opponent starts its attack. Default: `30`
- `--opponent-windup-steps`: scripted opponent windup duration. Default: `14`
- `--opponent-punch-steps`: scripted opponent punch duration. Default: `18`
- `--opponent-recover-steps`: scripted opponent recovery duration. Default: `12`
- `--hidden-size`: hidden width for each MLP layer. Default: `96`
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
- `--checkpoint-freq`: save a checkpoint every N training steps. Default: `25000`
- `--eval-episodes`: number of final evaluation episodes after training. Default: `12`
- `--seed`: random seed. Default: `7`
- `--output`: base path for the saved final duel model. Default: `models/duel_policy_ppo`
- `--tensorboard-log`: optional directory for TensorBoard logs. Default: not set

## Duel Watch Arguments

Use `python watch_duel_policy.py --help` to see the full CLI.

- `--policy`: path to the duel PPO model to load. Default: `models/duel_policy_ppo`
- `--episode-steps`: hard maximum duel length. Default: `140`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--opponent-delay-min`: minimum steps before the scripted opponent starts its attack. Default: `12`
- `--opponent-delay-max`: maximum steps before the scripted opponent starts its attack. Default: `30`
- `--opponent-windup-steps`: scripted opponent windup duration. Default: `14`
- `--opponent-punch-steps`: scripted opponent punch duration. Default: `18`
- `--opponent-recover-steps`: scripted opponent recovery duration. Default: `12`
- `--seed`: reset seed used for replay. Default: `11`
- `--slowdown`: viewer slowdown factor. `2.0` means half speed. Default: `1.0`

## Typical Workflow

### Train from scratch

```bash
python train_punch_rl.py
```

### Watch the latest trained model

```bash
python watch_punch_policy.py --slowdown 2.0
```

### Train with stricter one-punch timing

```bash
python train_punch_rl.py --strike-deadline-steps 60 --strike-window-steps 20
```

### Evaluate on one fixed face position

```bash
python watch_punch_policy.py --target 0.42,0.0,0.18 --slowdown 2.0
```

## Notes

- If you change the target geometry, reward logic, or episode structure, retraining is recommended.
- The replay script expects the model path without the `.zip` suffix when using the defaults or SB3-style save paths.
- Saved artifacts are organized under `models/` to keep the workspace cleaner.
