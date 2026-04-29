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
DEFAULT_POLICY = MODELS_DIR / "punch_policy_ppo_new_39000870_steps.zip"


def parse_target(text):
    if text is None:
        return None
    values = [float(part.strip()) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("target must look like: x,y,z")
    return np.array(values, dtype=np.float64)


def run(args):
    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        randomize_target=args.target is None,
        moving_target=not args.static_target,
        seed=args.seed,
    )
    try:
        model = PPO.load(args.policy, env=env)
    except ValueError as exc:
        raise SystemExit(
            f"{args.policy} is not compatible with the wheel-enabled 5-action "
            "environment. Train a new policy before replaying."
        ) from exc
    reset_options = {"target": args.target} if args.target is not None else None
    obs, _ = env.reset(seed=args.seed, options=reset_options)

    print(
        "Watching PPO punch policy\n"
        "  Close the viewer to stop.\n"
        "  A hit prints impact speed and contact force in the terminal.\n"
        f"  Target movement: {'off' if args.static_target else 'on'}.\n"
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
                print(
                    "Episode ended without hit "
                    f"(episode time limit reached, best distance {info['best_distance']:.3f} m)."
                )
                obs, _ = env.reset(options=reset_options)

            elapsed = time.time() - step_start
            frame_time = env.action_dt * args.slowdown
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)


def parse_args():
    parser = argparse.ArgumentParser(description="Replay a trained PPO punch policy.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--episode-steps", type=int, default=20)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--static-target",
        action="store_true",
        help="Keep the opponent head still instead of moving it during replay.",
    )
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
