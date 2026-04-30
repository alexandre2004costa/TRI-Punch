import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from punch_env import PunchArmEnv, target_category_names


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_POLICY = MODELS_DIR / "different_targets.zip"


def parse_target(text):
    if text is None:
        return None
    values = [float(part.strip()) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("target must look like: x,y,z")
    return np.array(values, dtype=np.float64)


def parse_category_list(text):
    if text is None:
        return None
    categories = [part.strip() for part in text.split(",") if part.strip()]
    if not categories:
        raise argparse.ArgumentTypeError("Provide at least one target category.")

    valid_categories = set(target_category_names())
    unknown = [category for category in categories if category not in valid_categories]
    if unknown:
        valid = ", ".join(target_category_names())
        raise argparse.ArgumentTypeError(
            f"Unknown target categories: {', '.join(unknown)}. Valid categories: {valid}"
        )
    return categories


def print_episode_start(info):
    target = info["target"]
    print(
        "Target case "
        f"{info.get('target_category', 'unknown')} "
        f"at x={target[0]:.3f}, y={target[1]:.3f}, z={target[2]:.3f}; "
        f"punch range={info['punch_range']:.3f} m; "
        f"facing={info['facing_alignment']:.2f}"
    )


def run(args):
    if args.target is not None and args.target_categories is not None:
        raise SystemExit("--target and --target-categories cannot be used together.")
    if args.target_mode != "categories" and args.target_categories is not None:
        raise SystemExit("--target-categories only works with --target-mode categories.")

    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        randomize_target=args.target is None,
        moving_target=not args.static_target,
        target_mode=args.target_mode,
        tries_per_category=args.tries_per_category,
        shuffle_target_categories=args.shuffle_target_categories,
        target_categories=args.target_categories,
        seed=args.seed,
    )
    try:
        model = PPO.load(args.policy, env=env)
    except ValueError as exc:
        raise SystemExit(
            f"{args.policy} is not compatible with the current action/observation "
            "spaces. Train a new policy before replaying."
        ) from exc
    reset_options = {"target": args.target} if args.target is not None else None
    obs, reset_info = env.reset(seed=args.seed, options=reset_options)

    print(
        "Watching PPO punch policy\n"
        "  Close the viewer to stop.\n"
        "  A hit prints impact speed and contact force in the terminal.\n"
        f"  Target mode: {'manual' if args.target is not None else args.target_mode}.\n"
        f"  Target movement: {'off' if args.static_target else 'on'}.\n"
        f"  Playback slowdown: {args.slowdown:.2f}x.\n"
    )
    print_episode_start(reset_info)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            viewer.sync()

            if terminated:
                print(
                    "PUNCH HIT "
                    f"(category {info.get('target_category', 'unknown')}, "
                    f"impact speed {info['impact_speed']:.2f} m/s, "
                    f"impact force {info['impact_force']:.1f} N, "
                    f"punch range {info['punch_range']:.3f} m, "
                    f"facing {info['facing_alignment']:.2f}, "
                    f"wind-up speed {info['max_windup_speed']:.2f} m/s)."
                )
                time.sleep(0.7)
                obs, reset_info = env.reset(options=reset_options)
                print_episode_start(reset_info)
            elif truncated:
                print(
                    "Episode ended without hit "
                    f"(category {info.get('target_category', 'unknown')}, "
                    f"episode time limit reached, best distance {info['best_distance']:.3f} m, "
                    f"punch range {info['punch_range']:.3f} m, "
                    f"facing {info['facing_alignment']:.2f})."
                )
                obs, reset_info = env.reset(options=reset_options)
                print_episode_start(reset_info)

            elapsed = time.time() - step_start
            frame_time = env.action_dt * args.slowdown
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)


def parse_args():
    parser = argparse.ArgumentParser(description="Replay a trained PPO punch policy.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--episode-steps", type=int, default=35)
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
    parser.add_argument(
        "--target-mode",
        choices=("categories", "legacy"),
        default="categories",
        help="Target sampling mode when --target is not set. Default: categories",
    )
    parser.add_argument(
        "--tries-per-category",
        type=int,
        default=1,
        help="Number of replay episodes per target category before cycling. Default: 1",
    )
    parser.add_argument(
        "--target-categories",
        type=parse_category_list,
        default=None,
        help="Comma-separated target categories to replay, such as close_low_right,far_top_left.",
    )
    parser.add_argument(
        "--no-shuffle-target-categories",
        dest="shuffle_target_categories",
        action="store_false",
        help="Keep category replay order deterministic.",
    )
    parser.set_defaults(shuffle_target_categories=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
