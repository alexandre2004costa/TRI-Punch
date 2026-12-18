# DeepFight

**A simulated robot that learns to box with reinforcement learning, from its first punch to fighting copies of itself.**

![A wheeled robot punching a moving target, then two robots fighting in a boxing ring](docs/media/hero.gif)

## About

DeepFight teaches a wheeled humanoid robot to punch in the [MuJoCo](https://mujoco.org/) physics simulator.
Nothing about the punch is scripted: a small neural network controls the right arm and the wheels, and
learns by trial and error with PPO.

We trained it in stages, adding one difficulty at a time. The best sparring policy hits **99.3% of targets**
over 2,700 attempts. We then put two robots in the ring, and they found a strategy we didn't plan for
(see [Mutually Assured Destruction](#mutually-assured-destruction)).

- **Context:** Topics in Intelligent Robotics course, Master's in Artificial Intelligence, FEUP (University of Porto), 2026
- **Team:** Alexandre Costa, Rafael Novais and Afonso Castro
- **Full write-up:** [report (PDF)](docs/report.pdf)

## Features

- **Continuous sparring:** the robot drives into range, punches a moving target, returns to guard and goes again.
- **Robot vs. robot duels:** any two trained generations can fight each other.
- **Tournament mode:** a round-robin that ranks the self-play generations.
- **Trained models included:** watch or evaluate them without training anything.

## Gallery

<table>
  <tr>
    <td><img src="docs/media/screenshots/01-stage0-fixed-base.png" width="280" alt="Robot with legs punching a static target"></td>
    <td><img src="docs/media/screenshots/02-stage1-wheels.png" width="280" alt="Wheeled robot reaching a high target"></td>
    <td><img src="docs/media/screenshots/03-stage2-moving-target.png" width="280" alt="Robot winding up for a moving target"></td>
  </tr>
  <tr>
    <td align="center">Stage 0: fixed base</td>
    <td align="center">Stage 1: wheels</td>
    <td align="center">Stage 2: moving target</td>
  </tr>
  <tr>
    <td><img src="docs/media/screenshots/04-sparring.png" width="280" alt="Robot sparring with a target in the ring"></td>
    <td><img src="docs/media/screenshots/05-duel-punch.png" width="280" alt="Orange robot punching the blue robot in the head"></td>
    <td><img src="docs/media/screenshots/06-duel-clinch.png" width="280" alt="Two robots fighting at close range"></td>
  </tr>
  <tr>
    <td align="center">Stages 3–4: sparring</td>
    <td align="center">Stages 5–6: a punch lands</td>
    <td align="center">Stages 5–6: close range</td>
  </tr>
</table>

Clips: [sparring](docs/media/clips/sparring.mp4) ·
[duels in slow motion](docs/media/clips/duel-matches-slowmo.mp4) ·
[non-stop duel](docs/media/clips/duel-continuous.mp4) ·
[early stages](docs/media/clips/early-stages.mp4) ·
[both arms](docs/media/clips/both-arms-duel.mp4) ·
[bloopers](docs/media/clips/bloopers.mp4)

## How it works

![The seven training stages](docs/media/diagrams/training-stages.svg)

The policy reads 26 values (joint angles, wheel speeds, where the target is) and outputs 5 actions: three
arm joints and two wheels. The left arm holds a fixed guard.

### Results

![Clean punch rate in each of the 27 target zones](docs/media/diagrams/clean-punch-rate.svg)

On average, a punch lands at 5.1 m/s, about one second after the target appears. The full table is in
[`results/`](results/continuous_v5_categories.csv).

### Mutually Assured Destruction

![Self-play training loop](docs/media/diagrams/self-play-loop.svg)

In self-play, the robot trains against frozen earlier versions of itself. With a larger network, its reward
first climbed to 273. Then, as its opponents got better, it collapsed to −99.

The robots had no way to block, so defending never paid off. The best remaining option was to charge at full
speed and land a hit before taking one, and most fights ended within a second.

### Last experiment: both arms

<img src="docs/media/screenshots/07-both-arms.png" width="400" alt="Two robots fighting at close range, each using both arms">

To give the robots a way to block, our last training run let the policy control the left arm too, for 8 actions
instead of 5. New behaviors appeared, but so did new ways to exploit the reward. This version is on the
[`Final_final`](https://github.com/alexandre2004costa/TRI-Punch/tree/Final_final) branch
([clip](docs/media/clips/both-arms-duel.mp4)).

### Technical highlights

- **Rewards that resist cheating.** Slow touches are penalized, and punch speed earns more when the robot is
  well positioned. A cooldown after contact stops robots from leaning on each other for points.
- **Realistic movement.** Penalties on jerky commands, joint speed, torque and over-extended arms discourage
  motion that a real robot couldn't do.
- **Simulation safety net.** If a collision makes the physics blow up, the episode ends before bad values
  reach the network.
- **Reproducible runs.** Newer checkpoints have a JSON file with their training settings, git commit and
  evaluation score.

**Tech stack:** Python, MuJoCo, Gymnasium, Stable-Baselines3 (PPO), PyTorch

## Getting started

You need Python 3.10+. The project was developed on Ubuntu 24.04 and also runs on macOS (Apple Silicon).

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Watch it fight.** On macOS, replace `python` with `mjpython` for these two commands:

```bash
# Best sparring policy
python watch_punch_policy_continuous.py \
    --policy best_models/continuous_v5_51040000_steps.zip \
    --from-sidecar best_models/continuous_v5_51040000_steps.json

# Two self-play generations against each other
python watch_punch_policy.py --multi-agent --defense-mode \
    --policy models/gen_116.zip --opp-policy models/gen_25.zip \
    --position-jitter 0.05 --yaw-jitter-deg 15
```

**Evaluate without a window:**

```bash
python test_continuous_punch_policy.py \
    --from-sidecar best_models/continuous_v5_51040000_steps.json --runs 2
python gen_tournament.py
```

**Train or record your own:**

```bash
# Sparring
python train_continuous.py --total-timesteps 2000000

# Self-play: the opponent is always loaded from models/different_targets.zip
cp models/gen_25.zip models/different_targets.zip
python train_punch_rl.py --multi-agent --defense-mode \
    --total-timesteps 2000000 --output models/my_fighter

# Video (needs ffmpeg)
python scripts/render_media.py sparring --output clip.mp4
```

Every flag is documented in [`docs/usage.md`](docs/usage.md).

## Project structure

```
├── continuous_punch_env.py    sparring environment (stages 3–4)
├── punch_env.py               target practice and duel environment
├── humanoid_punch*.xml        MuJoCo scenes: one robot / two robots
├── train_*.py                 training scripts
├── watch_*.py                 replay a policy in the viewer
├── test_*.py                  headless evaluation
├── gen_tournament.py          round-robin between self-play generations
├── best_models/               milestone checkpoints, indexed in its README
├── models/                    self-play generations and local training output
├── results/                   evaluation tables
├── scripts/                   promote a checkpoint, render videos
└── docs/                      report, usage reference, media
```

`pettingzoo_punch_env.py`, `punch_env2.py` and the `*_multiagent_rllib.py` scripts are an abandoned early
experiment, kept for history.

## Team

- **[Alexandre Costa](https://github.com/alexandre2004costa):** initial RL setup, target zones, configuration
  and evaluation tools, the best sparring policy, the boxing ring and the tournament
- **Rafael Novais**
- **Afonso Castro**

Thanks to Professor Maria Lopes for her guidance throughout the course.
