import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from punch_env import PunchArmEnv


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_POLICY = MODELS_DIR / "punch_policy_ppo"


def parse_target(text):
    if text is None:
        return None
    values = [float(part.strip()) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("target must look like: x,y,z")
    return np.array(values, dtype=np.float64)


def run(args):
    model = PPO.load(args.policy)
    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        randomize_target=args.target is None,
        seed=args.seed,
        strike_deadline_steps=args.strike_deadline_steps,
        strike_window_steps=args.strike_window_steps,
        strike_commit_speed=args.strike_commit_speed,
    )
    reset_options = {"target": args.target} if args.target is not None else None
    obs, _ = env.reset(seed=args.seed, options=reset_options)

    print(
        "Watching PPO punch policy\n"
        "  Close the viewer to stop.\n"
        "  A hit prints impact speed and contact force in the terminal.\n"
        f"  Playback slowdown: {args.slowdown:.2f}x.\n"
    )

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            viewer.sync()

            if terminated:
                print(
                    "PUNCH HIT "
                    f"(impact speed {info['impact_speed']:.2f} m/s, "
                    f"impact force {info['impact_force']:.1f} N, "
                    f"wind-up speed {info['max_windup_speed']:.2f} m/s)."
                )
                time.sleep(0.7)
                obs, _ = env.reset(options=reset_options)
            elif truncated:
                if info["missed_deadline"]:
                    reason = "setup time expired before the punch committed"
                elif info["throw_redirected"]:
                    reason = "the committed punch changed direction"
                elif info["strike_window_expired"]:
                    reason = "the one-punch window expired"
                else:
                    reason = "episode time limit reached"
                print(
                    "Episode ended without hit "
                    f"({reason}, best distance {info['best_distance']:.3f} m)."
                )
                obs, _ = env.reset(options=reset_options)

            elapsed = time.time() - step_start
            frame_time = env.action_dt * args.slowdown
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)


def parse_args():
    parser = argparse.ArgumentParser(description="Replay a trained PPO punch policy.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--episode-steps", type=int, default=180)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--strike-deadline-steps", type=int, default=70)
    parser.add_argument("--strike-window-steps", type=int, default=28)
    parser.add_argument("--strike-commit-speed", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--slowdown",
        type=float,
        default=1.0,
        help="Wall-clock slowdown factor for replay. 2.0 plays at half speed.",
    )
    parser.add_argument(
        "--target",
        type=parse_target,
        default=None,
        help="Optional fixed opponent-face target as x,y,z, for example: 0.42,0.0,0.18",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
