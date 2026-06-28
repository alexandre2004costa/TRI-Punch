import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from stable_baselines3 import PPO

from punch_env2 import (
    TARGET_DEPTH_BANDS,
    TARGET_HEIGHT_BANDS,
    TARGET_SIDE_BANDS,
    PunchArmEnv,
    filter_target_category_names,
    target_category_names,
)
import sidecar as sidecar_utils


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_POLICY = MODELS_DIR / "different_targets.zip"
CONTROL_MODE = "arm-wheels"
FRAME_SKIP = 2


def parse_category_list(text):
    if text is None:
        return None
    categories = [part.strip() for part in text.split(",") if part.strip()]
    if not categories:
        raise argparse.ArgumentTypeError("Provide at least one target category.")
    valid = set(target_category_names())
    unknown = [category for category in categories if category not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown target categories: {', '.join(unknown)}. "
            f"Valid: {', '.join(target_category_names())}"
        )
    return categories


def parse_axis_list(text, valid_values, axis_name):
    if text is None:
        return None
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values or values == ["all"]:
        return None
    unknown = [value for value in values if value not in valid_values]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown {axis_name}: {', '.join(unknown)}. "
            f"Valid values: {', '.join(valid_values)}, all"
        )
    return values


def parse_depth_list(text):
    return parse_axis_list(text, TARGET_DEPTH_BANDS, "target depths")


def parse_height_list(text):
    return parse_axis_list(text, TARGET_HEIGHT_BANDS, "target heights")


def parse_side_list(text):
    return parse_axis_list(text, TARGET_SIDE_BANDS, "target sides")


def selected_target_categories(args):
    if args.target_categories is not None:
        return args.target_categories
    filtered = filter_target_category_names(
        depths=args.target_depths,
        heights=args.target_heights,
        sides=args.target_sides,
    )
    return filtered if filtered else target_category_names()


def run_episode(env, model, deterministic):
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    info = {}
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1

    return {
        "category": info.get("target_category", "unknown"),
        "hit": bool(info.get("hit", False)),
        "reward": total_reward,
        "steps": steps,
        "impact_speed": float(info.get("impact_speed", 0.0)),
        "impact_force": float(info.get("impact_force", 0.0)),
        "max_contact_force": float(info.get("max_contact_force", 0.0)),
        "max_windup_speed": float(info.get("max_windup_speed", 0.0)),
        "best_distance": float(info.get("best_distance", float("inf"))),
        "final_distance": float(info.get("distance", float("inf"))),
        "punch_range": float(info.get("punch_range", 0.0)),
        "punch_range_error": float(info.get("punch_range_error", 0.0)),
        "facing_alignment": float(info.get("facing_alignment", 0.0)),
        "max_arm_qvel": float(info.get("max_arm_qvel", 0.0)),
        "max_arm_torque": float(info.get("max_arm_torque", 0.0)),
    }


def _stats(values):
    if not values:
        return {"n": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def aggregate(records):
    if not records:
        return {"episodes": 0}

    rewards = [r["reward"] for r in records]
    best_distances = [r["best_distance"] for r in records]
    final_distances = [r["final_distance"] for r in records]
    windup_speeds = [r["max_windup_speed"] for r in records]
    facing = [r["facing_alignment"] for r in records]
    range_errors = [r["punch_range_error"] for r in records]
    max_forces_all = [r["max_contact_force"] for r in records]
    peak_qvels = [r["max_arm_qvel"] for r in records]
    peak_torques = [r["max_arm_torque"] for r in records]

    hits = [r for r in records if r["hit"]]
    hit_speeds = [r["impact_speed"] for r in hits]
    hit_forces = [r["impact_force"] for r in hits]
    steps_to_hit = [r["steps"] for r in hits]

    return {
        "episodes": len(records),
        "hits": len(hits),
        "hit_rate": len(hits) / len(records),
        "reward": _stats(rewards),
        "best_distance": _stats(best_distances),
        "final_distance": _stats(final_distances),
        "max_windup_speed": _stats(windup_speeds),
        "facing_alignment": _stats(facing),
        "punch_range_error": _stats(range_errors),
        "max_contact_force": _stats(max_forces_all),
        "max_arm_qvel": _stats(peak_qvels),
        "max_arm_torque": _stats(peak_torques),
        "impact_speed_on_hit": _stats(hit_speeds),
        "impact_force_on_hit": _stats(hit_forces),
        "steps_to_hit": _stats(steps_to_hit),
    }


def _fmt_pct(value):
    return f"{value * 100:5.1f}%"


def _fmt_num(value, width=7, decimals=2):
    return f"{value:>{width}.{decimals}f}"


def print_summary(per_category, overall, label):
    print(f"\n=== {label} ===")
    header = (
        f"{'Category':<26} {'N':>4} {'Hit%':>6} "
        f"{'Reward':>9} {'BestD':>7} {'Wind':>6} "
        f"{'Face':>6} {'RErr':>6} {'ImpV':>6} {'ImpF':>7} "
        f"{'Vmax':>6} {'Tmax':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in sorted(per_category):
        agg = per_category[name]
        if agg["episodes"] == 0:
            continue
        line = (
            f"{name:<26} "
            f"{agg['episodes']:>4d} "
            f"{_fmt_pct(agg['hit_rate']):>6} "
            f"{_fmt_num(agg['reward']['mean'], 9, 2)} "
            f"{_fmt_num(agg['best_distance']['mean'], 7, 3)} "
            f"{_fmt_num(agg['max_windup_speed']['mean'], 6, 2)} "
            f"{_fmt_num(agg['facing_alignment']['mean'], 6, 2)} "
            f"{_fmt_num(agg['punch_range_error']['mean'], 6, 3)} "
            f"{_fmt_num(agg['impact_speed_on_hit']['mean'], 6, 2)} "
            f"{_fmt_num(agg['impact_force_on_hit']['mean'], 7, 1)} "
            f"{_fmt_num(agg['max_arm_qvel']['mean'], 6, 2)} "
            f"{_fmt_num(agg['max_arm_torque']['mean'], 7, 1)}"
        )
        print(line)

    print("-" * len(header))
    line = (
        f"{'OVERALL':<26} "
        f"{overall['episodes']:>4d} "
        f"{_fmt_pct(overall['hit_rate']):>6} "
        f"{_fmt_num(overall['reward']['mean'], 9, 2)} "
        f"{_fmt_num(overall['best_distance']['mean'], 7, 3)} "
        f"{_fmt_num(overall['max_windup_speed']['mean'], 6, 2)} "
        f"{_fmt_num(overall['facing_alignment']['mean'], 6, 2)} "
        f"{_fmt_num(overall['punch_range_error']['mean'], 6, 3)} "
        f"{_fmt_num(overall['impact_speed_on_hit']['mean'], 6, 2)} "
        f"{_fmt_num(overall['impact_force_on_hit']['mean'], 7, 1)} "
        f"{_fmt_num(overall['max_arm_qvel']['mean'], 6, 2)} "
        f"{_fmt_num(overall['max_arm_torque']['mean'], 7, 1)}"
    )
    print(line)
    print(
        "\nLegend: BestD=closest hand-to-face distance (m), Wind=peak wind-up speed (m/s), "
        "Face=avg facing alignment in [-1,1], RErr=punch-range error from ideal (m), "
        "ImpV=impact speed on hit (m/s), ImpF=impact normal force on hit (N), "
        "Vmax=peak arm joint velocity (rad/s), Tmax=peak arm actuator torque (N·m)."
    )


def run(args):
    if args.target_categories is not None and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("--target-categories cannot be combined with target filters.")

    categories = selected_target_categories(args)
    total_episodes = len(categories) * args.episodes_per_category
    motion = (
        "static target"
        if args.target_speed_factor <= 0
        else f"moving target (speed factor {args.target_speed_factor:.2f})"
    )
    print(
        f"Testing policy: {args.policy}\n"
        f"  Categories: {len(categories)} "
        f"(x {args.episodes_per_category} episodes each = {total_episodes} total)\n"
        f"  Episode steps: {args.episode_steps}\n"
        f"  Deterministic: {args.deterministic}\n"
        f"  Target motion: {motion}\n"
        f"  Seed: {args.seed}\n"
    )

    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=FRAME_SKIP,
        randomize_target=True,
        target_speed_factor=args.target_speed_factor,
        target_mode="categories",
        tries_per_category=args.episodes_per_category,
        shuffle_target_categories=False,
        target_categories=categories,
        control_mode=CONTROL_MODE,
        seed=args.seed,
    )
    try:
        model = PPO.load(args.policy, env=env)
    except ValueError as exc:
        raise SystemExit(
            f"{args.policy} is not compatible with the current action/observation "
            "spaces. Train a new policy before testing."
        ) from exc

    records = []
    by_category = defaultdict(list)
    start = time.time()
    for index in range(total_episodes):
        record = run_episode(env, model, args.deterministic)
        records.append(record)
        by_category[record["category"]].append(record)

        if args.verbose:
            outcome = "HIT" if record["hit"] else "miss"
            print(
                f"  [{index + 1:>4d}/{total_episodes}] "
                f"{record['category']:<26} {outcome:<4} "
                f"R={record['reward']:>7.2f} "
                f"bestD={record['best_distance']:.3f} "
                f"impV={record['impact_speed']:.2f} "
                f"impF={record['impact_force']:.1f}"
            )
        elif (index + 1) % max(1, total_episodes // 20) == 0:
            elapsed = time.time() - start
            print(
                f"  progress {index + 1:>4d}/{total_episodes} "
                f"({100 * (index + 1) / total_episodes:5.1f}%, {elapsed:.1f}s)"
            )

    elapsed = time.time() - start
    per_category = {name: aggregate(items) for name, items in by_category.items()}
    overall = aggregate(records)

    print_summary(per_category, overall, f"Results (eval took {elapsed:.1f}s)")

    if args.output is not None:
        payload = {
            "policy": str(args.policy),
            "episodes_per_category": args.episodes_per_category,
            "categories": categories,
            "deterministic": args.deterministic,
            "seed": args.seed,
            "elapsed_seconds": elapsed,
            "overall": overall,
            "per_category": per_category,
            "episodes": records if args.dump_episodes else None,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, default=_json_default))
        print(f"\nSaved results to {args.output}")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Headless evaluation of a PPO punch policy across target categories."
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument(
        "--from-sidecar",
        type=Path,
        default=None,
        help=(
            "Load env-shaping args from a training metadata sidecar so evaluation matches "
            "training conditions. Accepts the .json sidecar or the .zip model next to it. "
            "Explicit CLI flags still take precedence."
        ),
    )
    parser.add_argument(
        "--episodes-per-category",
        type=int,
        default=20,
        help="Number of evaluation episodes per target category. Default: 20",
    )
    parser.add_argument("--episode-steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        help="Sample actions stochastically instead of deterministically.",
    )
    parser.set_defaults(deterministic=True)
    parser.add_argument(
        "--target-categories",
        type=parse_category_list,
        default=None,
        help="Comma-separated target categories to test, e.g. close_low_right,far_top_left.",
    )
    parser.add_argument(
        "--target-depths",
        type=parse_depth_list,
        default=None,
        help="Comma-separated depth buckets: close,middle,far, or all.",
    )
    parser.add_argument(
        "--target-heights",
        type=parse_height_list,
        default=None,
        help="Comma-separated height buckets: low,middle,top, or all.",
    )
    parser.add_argument(
        "--target-sides",
        type=parse_side_list,
        default=None,
        help="Comma-separated side buckets: left,middle,right, or all.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save full results as JSON.",
    )
    parser.add_argument(
        "--dump-episodes",
        action="store_true",
        help="Include per-episode records in the JSON output (off by default).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print one line per episode instead of a periodic progress update.",
    )
    parser.add_argument(
        "--target-speed-factor",
        type=float,
        default=0.0,
        help="Speed multiplier for moving targets. 0 keeps the target static; "
        "1.0 uses the default speed range; larger values move it faster. Default: 0.0",
    )
    return parser


def parse_args():
    parser = build_parser()
    args = parser.parse_args()

    if args.from_sidecar is not None:
        sidecar_path = sidecar_utils.resolve_sidecar_path(args.from_sidecar)
        sidecar = sidecar_utils.load_sidecar(sidecar_path)
        applied = sidecar_utils.apply_to_args(args, sidecar, parser)
        sidecar_utils.print_applied(sidecar_path, applied)

        if args.policy == parser.get_default("policy"):
            args.policy = sidecar_utils.policy_from_sidecar(sidecar_path)
            print(f"  policy = {args.policy}")

    return args


if __name__ == "__main__":
    run(parse_args())
