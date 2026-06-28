# DeepFight — RL for Autonomous Robotic Striking in a Simulated Combat Environment

A reinforcement-learning project that teaches a wheeled humanoid robot to punch, in
[MuJoCo](https://mujoco.org/), using [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) PPO.
The full written report (system design, staged training progression, reward design, results) is in
[`docs/report.tex`](docs/report.tex).

## Authors

- Alexandre Costa
- Rafael Novais
- Afonso Castro

**Course:** Intelligent Robotics — Master's in Artificial Intelligence
**Faculty of Engineering, University of Porto (FEUP)**

## Repository access

- Git repository: <https://github.com/alexandre2004costa/TRI-Punch>
- This repository is kept **private**. Access for evaluation has been shared with **asousa@fe.up.pt**.
- No external dataset is used or required — all training data is generated on the fly by the MuJoCo
  simulation as the policy interacts with it (standard on-policy RL; nothing needs to be downloaded).

## System requirements

- **OS:** developed and tested on Ubuntu 24.04 LTS (Linux). MuJoCo itself also supports macOS and
  Windows, but the scripts here have not been tested there.
- **Python:** 3.10+ (developed with 3.13).
- **Key packages** (see [`requirements.txt`](requirements.txt)): `mujoco`, `gymnasium`,
  `stable-baselines3`, `torch`, `matplotlib`.

## Installation

```bash
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Directory organization

```
.
├── README.md                        this file
├── requirements.txt                  Python dependencies
├── docs/
│   └── report.tex                    full written report (IEEE format)
│
├── humanoid_punch.xml                 MuJoCo model: single robot + static/moving punch target
├── humanoid_punch_multi.xml           MuJoCo model: two robots (for the duel pipeline)
│
├── punch_env.py                       Gymnasium env: target practice + multi-agent duel (see below)
├── continuous_punch_env.py            Gymnasium env: staged continuous-sparring progression (see docs/report.tex)
├── sidecar.py                         shared helpers for reading/writing training-config sidecars
├── spawn_jitter.py                    shared helper to randomize robot spawn pose between episodes
│
├── train_punch_rl.py                  train a target-practice / duel policy
├── watch_punch_policy.py              replay a policy in the MuJoCo viewer (solo or duel mode)
├── test_punch_policy.py               headless evaluation across target categories
├── gen_tournament.py                  round-robin tournament between self-play "gen_*.zip" checkpoints
│
├── train_continuous.py                train a continuous-sparring policy (the report's staged pipeline)
├── watch_punch_policy_continuous.py   replay a continuous-sparring policy in the viewer
├── test_continuous_punch_policy.py    headless evaluation for the continuous pipeline
│
├── main.py                            manual/interactive inspection of the MuJoCo model
│
├── models/                            local training output (checkpoints + sidecars; gitignored except
│                                       the self-play "gen_*.zip" lineage, which is committed)
├── best_models/                       curated checkpoints promoted as project milestones, see
│                                       best_models/README.md for the indexed table
├── results/                           exported evaluation tables (CSV)
├── scripts/promote_model.py           copy a checkpoint from models/ into best_models/ + index it
│
└── pettingzoo_punch_env.py,           an early multi-agent experiment (PettingZoo / Ray RLlib) that
    train_multiagent_rllib.py,         was abandoned in favor of the simpler frozen-opponent approach
    watch_multiagent_rllib.py,         in punch_env.py below. Kept for history; not part of the
    punch_env2.py                      active pipeline and not needed to run anything in this README.
```

## Two training pipelines

This project grew two parallel pipelines, sharing the same robot model and PPO setup but built around
different scenarios:

### 1. Target practice & multi-agent duel — `punch_env.py`

The robot punches either a floating target (`humanoid_punch.xml`) or a second, fully-articulated robot
in a duel scene (`humanoid_punch_multi.xml`). The "ghost" opponent in the duel is a frozen,
previously-trained checkpoint, loaded read-only and never updated during training (`--opp-policy`,
or `--opp-model-path` when training).

> **Known limitation:** `train_punch_rl.py` and `test_punch_policy.py` currently import a frozen,
> pre-self-play snapshot of the environment (`punch_env2.py`) in which the opponent's control code is
> disabled, so the existing `models/gen_*.zip` checkpoints were trained against a *static* opponent,
> not a moving one. `watch_punch_policy.py` and `gen_tournament.py` import the maintained `punch_env.py`,
> which does drive the opponent with a real policy — so duels and tournaments you watch/run today are
> against a real, moving adversary, even though training wasn't. Model training for this pipeline is
> currently handled externally by Rafael Novais.

### 2. Continuous sparring (staged progression) — `continuous_punch_env.py`

The full staged progression described in `docs/report.tex`: a single punch on a static target, then a
wheeled base, then a moving target, then continuous multi-punch sparring, then a structured
return-to-guard recovery phase between punches.

## Usage

### Train

```bash
# Target practice / duel pipeline
python train_punch_rl.py
python train_punch_rl.py --multi-agent --defense-mode --total-timesteps 2000000 --num-envs 16

# Continuous-sparring pipeline
python train_continuous.py
```

Run `python train_punch_rl.py --help` or `python train_continuous.py --help` for the full set of
training flags (target categories/buckets, PPO hyperparameters, checkpointing, resuming, etc.).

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
python watch_punch_policy_continuous.py --policy models/continuous_v5.zip --from-sidecar models/continuous_v5.json
```

Close the viewer window to stop. In `gen_tournament.py --render` (below), press **SPACE** to
pause/resume without losing the current frame.

### Test (headless evaluation)

```bash
python test_punch_policy.py --policy models/gen_5.zip --episodes-per-category 20
python test_continuous_punch_policy.py --policy models/continuous_v5.zip
```

Both scripts also accept `--from-sidecar <model>.json` to replay/evaluate under the exact conditions a
checkpoint was trained with.

### Tournament: rank the self-play generations against each other

```bash
python gen_tournament.py                      # headless round-robin over all models/gen_*.zip
python gen_tournament.py --render --rounds 1   # watch it happen in the viewer instead
```

Each pairing plays several matches with both models taking turns as the actively-judged side, and every
match starts from a slightly randomized spawn so repeated matches don't always play out the same way.
See the script's module docstring for the exact win condition and match structure.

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

## Notes

- The policy action space is 5 values: 3 arm commands and 2 wheel velocity commands. Saved checkpoints
  must match the current action/observation spaces to resume or replay.
- Hits are detected from MuJoCo contact between the hand geometry and the target/opponent-head geometry.
- The reward includes real-robot-oriented safety terms (action-rate smoothness, joint-velocity and
  actuator-torque deadband penalties) — see `docs/report.tex` for the full reward design writeup.
- Target categories combine distance, height, and side buckets, e.g. `close_low_right`,
  `middle_top_left`, `far_middle_middle`.

## Acknowledgment

This work was developed as part of the Intelligent Robotics course, Master's in Artificial
Intelligence, Faculty of Engineering, University of Porto (FEUP).
