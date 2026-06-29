import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from stable_baselines3 import PPO

from continuous_punch_env import (
    MIN_PUNCH_SPEED,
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
BEST_MODELS_DIR = ROOT / "best_models"
DEFAULT_POLICY = BEST_MODELS_DIR / "continuous_v5_51040000_steps.zip"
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


def run_attempt_sequence(env, model, obs, deterministic, total_attempts, max_steps_per_target):
    """Drive one continuous pass through `total_attempts` sequential targets.

    The env only relocates the target on contact (any contact, not just a
    clean punch), so each resolved attempt is either a real hit or a forced
    give-up after `max_steps_per_target` steps. Steps spent in the post-hit
    recovery blackout are skipped: they belong to settling back to guard, not
    to pursuing any particular box, so they are excluded from both an
    attempt's step count and its reward, but still counted in total_reward.

    Returns (records, total_reward).
    """
    records = []
    total_reward = 0.0
    attempt_steps = 0
    attempt_reward = 0.0

    while len(records) < total_attempts:
        pre_category = env.current_target_category
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, _terminated, _truncated, info = env.step(action)
        total_reward += float(reward)

        if info.get("recovering", False):
            continue

        attempt_steps += 1
        attempt_reward += float(reward)

        hit = bool(info.get("hit", False))
        gave_up = (not hit) and attempt_steps >= max_steps_per_target
        if not (hit or gave_up):
            continue

        if gave_up:
            env.force_next_target()
            obs = env.observation

        records.append(
            {
                "category": pre_category,
                "hit": hit,
                "valid_punch": hit and float(info.get("impact_speed", 0.0)) >= MIN_PUNCH_SPEED,
                "timed_out": gave_up,
                "reward": attempt_reward,
                "steps": attempt_steps,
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
        )
        attempt_steps = 0
        attempt_reward = 0.0

    return records, total_reward, obs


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
    valid_punches = [r for r in records if r["valid_punch"]]
    timed_out = [r for r in records if r["timed_out"]]
    hit_speeds = [r["impact_speed"] for r in hits]
    hit_forces = [r["impact_force"] for r in hits]
    steps_to_hit = [r["steps"] for r in hits]

    return {
        "episodes": len(records),
        "hits": len(hits),
        "hit_rate": len(hits) / len(records),
        "valid_punches": len(valid_punches),
        "valid_punch_rate": len(valid_punches) / len(records),
        "timed_out": len(timed_out),
        "timed_out_rate": len(timed_out) / len(records),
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


def summarize_runs(run_aggregates):
    """Mean/std/min/max across independent runs of the run-level aggregates.

    This is the "rerun N times and average" headline: each run already pooled
    its own attempts into one aggregate (hit_rate, reward, etc.); here we look
    at how stable those run-level numbers are across runs.
    """
    return {
        "n_runs": len(run_aggregates),
        "hit_rate": _stats([a["hit_rate"] for a in run_aggregates]),
        "valid_punch_rate": _stats([a["valid_punch_rate"] for a in run_aggregates]),
        "timed_out_rate": _stats([a["timed_out_rate"] for a in run_aggregates]),
        "total_reward": _stats([a["total_reward"] for a in run_aggregates]),
        "impact_speed_on_hit": _stats(
            [a["impact_speed_on_hit"]["mean"] for a in run_aggregates if a["hits"] > 0]
        ),
        "steps_to_hit": _stats(
            [a["steps_to_hit"]["mean"] for a in run_aggregates if a["hits"] > 0]
        ),
    }


def _fmt_pct(value):
    return f"{value * 100:5.1f}%"


def _fmt_num(value, width=7, decimals=2):
    return f"{value:>{width}.{decimals}f}"


def print_category_summary(per_category, overall, label):
    print(f"\n=== {label} ===")
    header = (
        f"{'Category':<26} {'N':>4} {'Hit%':>6} {'Valid%':>7} {'TO%':>6} "
        f"{'Reward':>8} {'BestD':>7} {'Wind':>6} "
        f"{'Face':>6} {'RErr':>6} {'ImpV':>6} {'ImpF':>7} "
        f"{'Vmax':>6} {'Tmax':>7} {'Steps':>6}"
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
            f"{_fmt_pct(agg['valid_punch_rate']):>7} "
            f"{_fmt_pct(agg['timed_out_rate']):>6} "
            f"{_fmt_num(agg['reward']['mean'], 8, 2)} "
            f"{_fmt_num(agg['best_distance']['mean'], 7, 3)} "
            f"{_fmt_num(agg['max_windup_speed']['mean'], 6, 2)} "
            f"{_fmt_num(agg['facing_alignment']['mean'], 6, 2)} "
            f"{_fmt_num(agg['punch_range_error']['mean'], 6, 3)} "
            f"{_fmt_num(agg['impact_speed_on_hit']['mean'], 6, 2)} "
            f"{_fmt_num(agg['impact_force_on_hit']['mean'], 7, 1)} "
            f"{_fmt_num(agg['max_arm_qvel']['mean'], 6, 2)} "
            f"{_fmt_num(agg['max_arm_torque']['mean'], 7, 1)} "
            f"{_fmt_num(agg['steps_to_hit']['mean'], 6, 1)}"
        )
        print(line)

    print("-" * len(header))
    line = (
        f"{'OVERALL (pooled)':<26} "
        f"{overall['episodes']:>4d} "
        f"{_fmt_pct(overall['hit_rate']):>6} "
        f"{_fmt_pct(overall['valid_punch_rate']):>7} "
        f"{_fmt_pct(overall['timed_out_rate']):>6} "
        f"{_fmt_num(overall['reward']['mean'], 8, 2)} "
        f"{_fmt_num(overall['best_distance']['mean'], 7, 3)} "
        f"{_fmt_num(overall['max_windup_speed']['mean'], 6, 2)} "
        f"{_fmt_num(overall['facing_alignment']['mean'], 6, 2)} "
        f"{_fmt_num(overall['punch_range_error']['mean'], 6, 3)} "
        f"{_fmt_num(overall['impact_speed_on_hit']['mean'], 6, 2)} "
        f"{_fmt_num(overall['impact_force_on_hit']['mean'], 7, 1)} "
        f"{_fmt_num(overall['max_arm_qvel']['mean'], 6, 2)} "
        f"{_fmt_num(overall['max_arm_torque']['mean'], 7, 1)} "
        f"{_fmt_num(overall['steps_to_hit']['mean'], 6, 1)}"
    )
    print(line)
    print(
        "\nLegend: Hit%=any contact resolved the attempt, Valid%=hit met the "
        f"{MIN_PUNCH_SPEED:.1f} m/s punch-speed threshold (counted as a real "
        "punch, not a lazy touch), TO%=gave up after the per-target step cap, "
        "BestD=closest hand-to-face distance (m), Wind=peak wind-up speed (m/s), "
        "Face=avg facing alignment in [-1,1], RErr=punch-range error from ideal (m), "
        "ImpV=impact speed on hit (m/s), ImpF=impact normal force on hit (N), "
        "Vmax=peak arm joint velocity (rad/s), Tmax=peak arm actuator torque (N·m), "
        "Steps=mean env steps spent per resolved attempt."
    )


def print_run_level_summary(run_level, runs, total_attempts_per_run):
    print(f"\n=== Stability across {runs} independent runs ({total_attempts_per_run} attempts each) ===")
    print(
        f"  Hit rate:          {run_level['hit_rate']['mean'] * 100:5.1f}% "
        f"+/- {run_level['hit_rate']['std'] * 100:4.1f}% "
        f"(min {run_level['hit_rate']['min'] * 100:5.1f}%, max {run_level['hit_rate']['max'] * 100:5.1f}%)"
    )
    print(
        f"  Valid punch rate:  {run_level['valid_punch_rate']['mean'] * 100:5.1f}% "
        f"+/- {run_level['valid_punch_rate']['std'] * 100:4.1f}% "
        f"(min {run_level['valid_punch_rate']['min'] * 100:5.1f}%, max {run_level['valid_punch_rate']['max'] * 100:5.1f}%)"
    )
    print(
        f"  Timed-out rate:    {run_level['timed_out_rate']['mean'] * 100:5.1f}% "
        f"+/- {run_level['timed_out_rate']['std'] * 100:4.1f}%"
    )
    print(
        f"  Total reward/run:  {run_level['total_reward']['mean']:8.2f} "
        f"+/- {run_level['total_reward']['std']:7.2f}"
    )
    if run_level["impact_speed_on_hit"]["n"] > 0:
        print(
            f"  Impact speed/hit:  {run_level['impact_speed_on_hit']['mean']:6.2f} m/s "
            f"+/- {run_level['impact_speed_on_hit']['std']:5.2f}"
        )
    if run_level["steps_to_hit"]["n"] > 0:
        print(
            f"  Steps per attempt: {run_level['steps_to_hit']['mean']:6.1f} "
            f"+/- {run_level['steps_to_hit']['std']:5.1f}"
        )


CATEGORY_CSV_FIELDS = [
    "category",
    "n",
    "hit_rate",
    "valid_punch_rate",
    "timed_out_rate",
    "reward_mean",
    "best_distance_mean",
    "windup_speed_mean",
    "facing_alignment_mean",
    "range_error_mean",
    "impact_speed_mean",
    "impact_force_mean",
    "max_arm_qvel_mean",
    "max_arm_torque_mean",
    "steps_to_hit_mean",
]


def _category_csv_row(name, agg):
    return {
        "category": name,
        "n": agg["episodes"],
        "hit_rate": agg["hit_rate"],
        "valid_punch_rate": agg["valid_punch_rate"],
        "timed_out_rate": agg["timed_out_rate"],
        "reward_mean": agg["reward"]["mean"],
        "best_distance_mean": agg["best_distance"]["mean"],
        "windup_speed_mean": agg["max_windup_speed"]["mean"],
        "facing_alignment_mean": agg["facing_alignment"]["mean"],
        "range_error_mean": agg["punch_range_error"]["mean"],
        "impact_speed_mean": agg["impact_speed_on_hit"]["mean"],
        "impact_force_mean": agg["impact_force_on_hit"]["mean"],
        "max_arm_qvel_mean": agg["max_arm_qvel"]["mean"],
        "max_arm_torque_mean": agg["max_arm_torque"]["mean"],
        "steps_to_hit_mean": agg["steps_to_hit"]["mean"],
    }


def write_category_csv(path, per_category, overall):
    """One row per category (plus an OVERALL row) with the same numbers as
    the printed per-category table, for dropping straight into a spreadsheet
    or a LaTeX table generator."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CATEGORY_CSV_FIELDS)
        writer.writeheader()
        for name in sorted(per_category):
            agg = per_category[name]
            if agg["episodes"] == 0:
                continue
            writer.writerow(_category_csv_row(name, agg))
        writer.writerow(_category_csv_row("OVERALL", overall))


def write_attempts_csv(path, records):
    """One row per resolved attempt across every run, for per-box histograms
    or scatter plots that the category-level means would hide."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def run(args):
    if args.target_categories is not None and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("--target-categories cannot be combined with target filters.")

    categories = selected_target_categories(args)
    total_attempts_per_run = len(categories) * args.tries_per_category
    motion = (
        "static target"
        if args.target_speed_factor <= 0
        else f"moving target (speed factor {args.target_speed_factor:.2f})"
    )
    print(
        f"Testing continuous policy: {args.policy}\n"
        f"  Categories: {len(categories)} (x {args.tries_per_category} tries each = "
        f"{total_attempts_per_run} attempts per run)\n"
        f"  Runs: {args.runs}\n"
        f"  Per-target step cap: {args.max_steps_per_target}\n"
        f"  Post-hit recovery steps: {args.post_hit_recovery_steps}\n"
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
        tries_per_category=args.tries_per_category,
        shuffle_target_categories=True,
        target_categories=categories,
        control_mode=CONTROL_MODE,
        seed=args.seed,
        continuous_play=True,
        post_hit_recovery_steps=args.post_hit_recovery_steps,
        # The env's own give-up timeout (continuous_punch_env.TARGET_TIMEOUT_STEPS)
        # stays off here: this harness already gives up via --max-steps-per-target
        # / force_next_target(), with its own per-category bookkeeping. Leaving
        # the env's timeout on too would let it silently relocate the target
        # mid-attempt without the harness knowing, desyncing which category a
        # later hit actually gets attributed to.
        target_timeout_steps=0,
    )
    try:
        model = PPO.load(args.policy, env=env)
    except ValueError as exc:
        raise SystemExit(
            f"{args.policy} is not compatible with the current action/observation "
            "spaces. Train a new policy before testing."
        ) from exc

    all_records = []
    run_aggregates = []
    by_category = defaultdict(list)
    start = time.time()
    for run_index in range(args.runs):
        obs, _ = env.reset(seed=args.seed + run_index)
        records, total_reward, obs = run_attempt_sequence(
            env,
            model,
            obs,
            args.deterministic,
            total_attempts_per_run,
            args.max_steps_per_target,
        )
        for record in records:
            record["run"] = run_index
            by_category[record["category"]].append(record)
        all_records.extend(records)

        run_agg = aggregate(records)
        run_agg["total_reward"] = total_reward
        run_aggregates.append(run_agg)

        elapsed = time.time() - start
        print(
            f"  run {run_index + 1:>3d}/{args.runs} done "
            f"(hit rate {run_agg['hit_rate'] * 100:5.1f}%, "
            f"reward {total_reward:8.2f}, {elapsed:.1f}s elapsed)"
        )

    elapsed = time.time() - start
    per_category = {name: aggregate(items) for name, items in by_category.items()}
    overall = aggregate(all_records)
    run_level = summarize_runs(run_aggregates)

    print_category_summary(per_category, overall, f"Per-category results (eval took {elapsed:.1f}s)")
    print_run_level_summary(run_level, args.runs, total_attempts_per_run)

    if args.output is not None:
        payload = {
            "policy": str(args.policy),
            "runs": args.runs,
            "tries_per_category": args.tries_per_category,
            "categories": categories,
            "max_steps_per_target": args.max_steps_per_target,
            "post_hit_recovery_steps": args.post_hit_recovery_steps,
            "target_speed_factor": args.target_speed_factor,
            "deterministic": args.deterministic,
            "seed": args.seed,
            "elapsed_seconds": elapsed,
            "overall": overall,
            "per_category": per_category,
            "run_level": run_level,
            "attempts": all_records if args.dump_attempts else None,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, default=_json_default))
        print(f"\nSaved results to {args.output}")

    if args.csv is not None:
        write_category_csv(args.csv, per_category, overall)
        print(f"Saved per-category CSV to {args.csv}")

    if args.attempts_csv is not None:
        write_attempts_csv(args.attempts_csv, all_records)
        print(f"Saved per-attempt CSV to {args.attempts_csv}")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Headless evaluation of a continuous-sparring PPO punch policy. "
            "Drives the policy through all 27 target categories in random "
            "order without ever resetting the arm/base (matching how the "
            "policy is actually used), repeats that pass --runs times, and "
            "reports both pooled per-category stats and run-to-run stability."
        )
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument(
        "--from-sidecar",
        type=Path,
        default=None,
        help=(
            "Load env-shaping args (episode_steps, post_hit_recovery_steps, "
            "target_speed_factor, ...) from a training metadata sidecar so "
            "evaluation matches training conditions. Accepts the .json sidecar "
            "or the .zip model next to it. Target mode/categories are always "
            "forced to the categorized 27-box sweep regardless of the sidecar. "
            "Explicit CLI flags still take precedence."
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of independent passes through all selected categories "
        "to average statistics over. Default: 20",
    )
    parser.add_argument(
        "--tries-per-category",
        type=int,
        default=1,
        help="Number of times each category appears within a single run's "
        "shuffled sequence. Default: 1",
    )
    parser.add_argument(
        "--max-steps-per-target",
        type=int,
        default=250,
        help="Env steps to spend pursuing one target before giving up "
        "(counted as a miss) and forcing the next one. The env only "
        "advances on contact, so this bounds worst-case runtime per "
        "attempt. Default: 250",
    )
    parser.add_argument("--episode-steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--post-hit-recovery-steps",
        type=int,
        default=0,
        help="Must match what the policy was trained with or the "
        "recovery-to-guard behavior won't engage during evaluation. "
        "Default: 0 (off, safe for models trained before this existed). "
        "--from-sidecar fills this in automatically for models that used it.",
    )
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
        "--target-speed-factor",
        type=float,
        default=0.0,
        help="Speed multiplier for moving targets. 0 keeps the target static; "
        "1.0 uses the default speed range; larger values move it faster. Default: 0.0",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save full results as JSON.",
    )
    parser.add_argument(
        "--dump-attempts",
        action="store_true",
        help="Include per-attempt records in the JSON output (off by default).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to save the per-category summary table (plus an "
        "OVERALL row) as CSV — the same numbers as the printed table.",
    )
    parser.add_argument(
        "--attempts-csv",
        type=Path,
        default=None,
        help="Optional path to save every individual attempt as a CSV row "
        "(category, hit, valid_punch, timed_out, reward, steps, impact "
        "speed/force, etc.) — useful for per-box histograms or scatter plots.",
    )
    return parser


# Unlike the other scripts' --from-sidecar, this one never adopts the
# sidecar's target_mode/category-filter keys: the whole point of this script
# is to force the categorized 27-box sweep regardless of how the policy was
# trained (most continuous checkpoints trained with target_mode="random").
# Only the env-shaping knobs that don't change target *placement* are worth
# matching to training conditions.
SIDECAR_KEYS = ("episode_steps", "target_speed_factor", "post_hit_recovery_steps")


def parse_args():
    parser = build_parser()
    args = parser.parse_args()

    if args.from_sidecar is not None:
        sidecar_path = sidecar_utils.resolve_sidecar_path(args.from_sidecar)
        sidecar = sidecar_utils.load_sidecar(sidecar_path)
        sidecar_args = sidecar.get("args", {})
        applied = {}
        for key in SIDECAR_KEYS:
            if key not in sidecar_args:
                continue
            if getattr(args, key) != parser.get_default(key):
                continue
            setattr(args, key, sidecar_args[key])
            applied[key] = sidecar_args[key]
        sidecar_utils.print_applied(sidecar_path, applied)

        if args.policy == parser.get_default("policy"):
            args.policy = sidecar_utils.policy_from_sidecar(sidecar_path)
            print(f"  policy = {args.policy}")

    return args


if __name__ == "__main__":
    run(parse_args())
