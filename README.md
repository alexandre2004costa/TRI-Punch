# MuJoCo Punch RL

This project trains a wheeled humanoid punching policy in MuJoCo using PPO.

The agent learns to:
- start from a guard pose,
- drive with two wheel velocity controls,
- punch toward an opponent face target,
- adapt to wider side, low, and high target placements,
- land through physical hand/head contact,
- commit to one punch attempt per episode without redirecting,
- and reset if it misses or takes too long.

## Files

- `humanoid_punch.xml`: MuJoCo model with the wheeled humanoid, punch arm, and opponent face target.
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
- use the MuJoCo control panel sliders to move the arm and wheels,
- press `R` to reset to guard pose and stop the wheels,
- press `Space` to print the current arm pose and wheel speeds.

### 2. Train a PPO policy

Default training run:

```bash
python train_punch_rl.py
```

By default this resumes the latest checkpoint in `models/` and keeps training until you press `Space`.
The training target also moves forward and sideways during each episode so the policy learns to hit a dodging head.
The policy action has 3 to 6 values depending on `--control-mode`: arm only, arm+torso, arm+wheels, or full arm+torso+wheels.
The observation includes shoulder-to-target range and torso-facing alignment, and the reward includes a punch-range term centered around a shoulder-to-face distance of about 0.52 m, so the wheels are rewarded for moving into range before committing the arm and for backing away when too close.
Older checkpoints with different action or observation spaces are incompatible; the trainer automatically starts a fresh PPO model if the latest checkpoint has the old spaces.

Run a TODO curriculum phase by name:

```bash
python train_punch_rl.py --curriculum-phase arm-static-center
python train_punch_rl.py --curriculum-phase moving-easy --resume-from models/static_all_targets
```

Enable or disable PPO control groups:

```bash
python train_punch_rl.py --control-mode arm --target-motion static --target-depths close,middle --target-heights middle --target-sides middle --output models/arm_static_center
python train_punch_rl.py --control-mode arm-torso --target-motion static --target-sides left,right --init-from-control-policy models/arm_static_varied --output models/arm_torso_static_turning
python train_punch_rl.py --control-mode full --target-motion static --init-from-control-policy models/arm_torso_static_turning --output models/full_static_center
```

This saves:
- the final PPO policy in `models/punch_policy_ppo_new.zip`
- periodic checkpoints in `models/`

Example with custom training length:

```bash
python train_punch_rl.py --total-timesteps 500000
```

Train one balanced pass with 3 tries for every target category:

```bash
python train_punch_rl.py --tries-per-category 3
```

Train only selected categories:

```bash
python train_punch_rl.py --target-categories close_low_right,far_top_left,far_middle_middle --tries-per-category 3
```

Train by target buckets instead of spelling out every category:

```bash
python train_punch_rl.py --target-motion static --target-depths close,far --target-heights middle --target-sides all
```

Start a new policy instead of resuming the latest checkpoint:

```bash
python train_punch_rl.py --new-model
```

Start a wheel policy from an old arm-only checkpoint:

```bash
python train_punch_rl.py --init-from-arm-policy models/punch_policy_ppo --output models/punch_wheel_policy_ppo
```

Start the current range/facing policy from an older 5-action wheel checkpoint:

```bash
python train_punch_rl.py --init-from-wheel-policy best_models/different_targets.zip --total-tries 10000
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

Replay selected target categories:

```bash
python watch_punch_policy.py --target-categories close_low_right,far_top_left --tries-per-category 2
```

Replay a specific checkpoint:

```bash
python watch_punch_policy.py --policy models/punch_policy_ppo_240000_steps
```

## Training Arguments

Use `python train_punch_rl.py --help` to see the full CLI.

### Episode and task structure

- `--total-timesteps`: optional total PPO environment steps to train for. Default: one balanced try pass in category mode, or train until `Space` in legacy mode
- `--curriculum-phase`: apply defaults for one TODO phase, such as `smoke`, `arm-static-center`, `arm-torso-static-turning`, `full-static-center`, `moving-easy`, or `final`
- `--control-mode`: PPO action controls to expose: `arm`, `arm-wheels`, `arm-torso`, or `full`. Changing this changes the action space
- `--episode-steps`: hard maximum episode length. Default: `35`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--target-motion`: `moving` or `static`. Default: `moving`
- `--static-target`: alias for `--target-motion static`
- `--target-mode`: target sampling mode, `categories` or `legacy`. Default: `categories`
- `--tries-per-category`: number of tries per category in category mode. Default: `3`
- `--target-categories`: optional comma-separated subset of categories, such as `close_low_right,far_top_left`
- `--target-depths`: category depth buckets: `close`, `middle`, `far`, or `all`
- `--target-heights`: category height buckets: `low`, `middle`, `top`, or `all`
- `--target-sides`: category side buckets: `left`, `middle`, `right`, or `all`
- `--total-tries`: stop after a fixed number of completed tries/episodes. Default: one balanced category pass in category mode
- `--no-shuffle-target-categories`: keep category tries in deterministic order instead of shuffling each pass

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
- `--output`: base path for the saved final model. Default: `models/different_targets`
- `--device`: PyTorch device for PPO: `auto`, `cpu`, or `cuda`. Default: `auto`
- `--resume-from`: optional existing PPO model path to continue training from. Default: latest checkpoint in `models/`
- `--init-from-arm-policy`: start a fresh policy by copying compatible weights from a 3-action arm-only policy. Default: not set
- `--init-from-wheel-policy`: start a fresh policy by copying compatible weights from a 5-action wheel policy, including when adding torso control. Default: not set
- `--init-from-control-policy`: start a fresh current-observation policy by copying compatible controls by name, such as arm -> arm+torso or arm+torso -> full. Default: not set
- `--new-model`: start a fresh PPO model instead of resuming the latest checkpoint. Default: off
- `--tensorboard-log`: optional directory for TensorBoard logs. Default: not set

### 🆕 Novas Funcionalidades (Atualizado)
*   **Paralelização (Multiprocessing):** O treino agora suporta múltiplos ambientes em simultâneo usando `--num-envs N`. É altamente recomendado usar 24 cores (ex: `--num-envs 24`) com um `--batch-size` maior (ex: `2048`) para treinos ultra-rápidos.
*   **Arquitetura da Rede Neural:** Podem agora controlar a profundidade e largura da rede pelo terminal. Usem `--hidden-size X` (ex: 128) e `--num-layers Y` (ex: 3).
*   **Sensor de Visão Simulado:** O robô deixou de ter acesso às coordenadas perfeitas do simulador. O `punch_env.py` agora lê um sensor `framepos` físico do `humanoid_punch.xml`, simulando uma câmara/LiDAR real montada na cabeça do robô.


## Watch Arguments

Use `python watch_punch_policy.py --help` to see the full CLI.

- `--policy`: path to the PPO model to load. Default: `models/punch_policy_ppo`
- `--episode-steps`: hard maximum episode length. Default: `20`
- `--frame-skip`: MuJoCo steps per control step. Default: `2`
- `--seed`: reset seed used for replay. Default: `11`
- `--static-target`: keep the opponent head still instead of moving it during replay. Default: off
- `--slowdown`: viewer slowdown factor. `2.0` means half speed. Default: `1.0`
- `--target`: optional fixed opponent face target as `x,y,z`. Default: random target
- `--target-mode`: target sampling mode, `categories` or `legacy`. Default: `categories`
- `--tries-per-category`: number of replay episodes per category before cycling. Default: `1`
- `--target-categories`: optional comma-separated subset of categories, such as `close_low_right,far_top_left`
- `--no-shuffle-target-categories`: keep category replay order deterministic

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

- If you change the target geometry, reward logic, action space, or episode structure, retraining is recommended.
- Hits are detected from MuJoCo contact between `punch_hand_geom` and `opponent_head_geom`; replay prints the measured normal contact force.
- `punch_range` is the shoulder-to-face distance used for range shaping; the ideal band is approximately 0.44 m to 0.60 m.
- `facing_alignment` is the horizontal dot product between the torso forward direction and the target direction; `1.0` means directly facing the target.
- Category target placement combines distance, height, and side buckets such as `close_low_right`, `middle_top_left`, and `far_middle_middle`.
- Episodes now end only on a hit or when the episode time limit is reached.
- The replay script expects the model path without the `.zip` suffix when using the defaults or SB3-style save paths.
- Saved artifacts are organized under `models/` to keep the workspace cleaner.
- When using `--resume-from`, PPO continues from the loaded weights instead of starting from scratch, but the checkpoint must match the current action and observation spaces.
- Use `--init-from-arm-policy` to transfer old 3-action arm training into a new 5-action wheel policy; the first three action outputs are copied and the two wheel outputs start fresh.
- Use `--init-from-wheel-policy` to transfer an older 5-action wheel policy into the current range/facing observation space; the new observation inputs start fresh while compatible learned weights are copied.
