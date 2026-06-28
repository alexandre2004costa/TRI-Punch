import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from continuous_punch_env import (
    LOW_GUARD_POSE,
    POST_HIT_RECOVERY_STEPS,
    TARGET_DEPTH_BANDS,
    TARGET_HEIGHT_BANDS,
    TARGET_SIDE_BANDS,
    TARGET_TIMEOUT_STEPS,
    WHEEL_STOP,
    PunchArmEnv,
    filter_target_category_names,
    target_category_names,
)
import sidecar as sidecar_utils


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_POLICY = MODELS_DIR / "continuous_v2_stageA_8960000_steps"
CONTROL_MODE = "arm-wheels"
FRAME_SKIP = 2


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


def parse_axis_list(text, valid_values, axis_name):
    if text is None:
        return None
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values or values == ["all"]:
        return None
    unknown = [value for value in values if value not in valid_values]
    if unknown:
        valid = ", ".join(valid_values)
        raise argparse.ArgumentTypeError(
            f"Unknown {axis_name}: {', '.join(unknown)}. Valid values: {valid}, all"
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
    return filter_target_category_names(
        depths=args.target_depths,
        heights=args.target_heights,
        sides=args.target_sides,
    )


def play_hit_recovery(env, viewer, pre_hit_target_pos, impact_speed, duration, slowdown):
    """Animate the just-hit target flying off while the arm drops back to guard.

    Runs real physics (scripted ctrl, no policy) instead of just freezing the
    render, so the recovery the user sees is an actual settle of the arm, not
    a fake pause. The next target only appears once this finishes.
    """
    if duration <= 0:
        return

    direction = pre_hit_target_pos - env.torso_pos
    direction[2] = 0.0
    direction_norm = np.linalg.norm(direction)
    direction = direction / direction_norm if direction_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    throw_distance = min(0.25 + impact_speed * 0.18, 1.1)
    arc_height = 0.20

    env.commanded = LOW_GUARD_POSE.copy()
    env.wheel_command = WHEEL_STOP.copy()
    env.data.ctrl[env.arm_actuator_ids] = env.commanded
    env.data.ctrl[env.wheel_actuator_ids] = env.wheel_command

    dt = env.model.opt.timestep
    steps = max(1, int(round(duration / dt)))
    for step_index in range(1, steps + 1):
        t = step_index / steps
        target_pos = pre_hit_target_pos.copy()
        target_pos += direction * throw_distance * t
        target_pos[2] += arc_height * 4.0 * t * (1.0 - t)
        env.model.body_pos[env.target_body_id, :3] = target_pos

        mujoco.mj_step(env.model, env.data)
        viewer.sync()
        time.sleep(dt * slowdown)

    # The arm/torso moved during this scripted recovery without going through
    # env.step(), so the velocity term in the next observation would otherwise
    # see a bogus multi-step jump; resync it to a clean zero before handing
    # control back to the policy.
    env.previous_end_effector_pos = env.end_effector_pos.copy()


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
    if args.target_categories is not None and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("--target-categories cannot be combined with target filters.")
    if args.target is not None and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("--target cannot be combined with target filters.")
    if args.target_mode != "categories" and (
        args.target_categories is not None
        or args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("Target category filters only work with --target-mode categories.")

    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=FRAME_SKIP,
        randomize_target=args.target is None,
        target_speed_factor=args.target_speed_factor,
        target_mode=args.target_mode,
        tries_per_category=args.tries_per_category,
        shuffle_target_categories=args.shuffle_target_categories,
        target_categories=selected_target_categories(args),
        control_mode=CONTROL_MODE,
        seed=args.seed,
        continuous_play=True,
        post_hit_recovery_steps=args.post_hit_recovery_steps,
        target_timeout_steps=args.target_timeout_steps,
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
        f"  Target movement: {'off' if args.target_speed_factor <= 0 else f'speed factor {args.target_speed_factor:.2f}'}.\n"
        "  Robot controls: arm + wheels.\n"
        f"  Playback slowdown: {args.slowdown:.2f}x.\n"
        "  Session: continuous — runs forever, never resets.\n"
        f"  Post-hit recovery: {'off' if args.post_hit_recovery_steps <= 0 else f'{args.post_hit_recovery_steps} steps'}.\n"
        f"  Per-target timeout: {'off' if args.target_timeout_steps <= 0 else f'{args.target_timeout_steps} steps'}.\n"
    )
    print_episode_start(reset_info)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            # body_pos, not env.target_pos (the site): the site has its own
            # small fixed local offset, so capturing/restoring via the site
            # position would bake that offset in twice when reassigned back
            # into body_pos below.
            pre_step_target_pos = env.model.body_pos[env.target_body_id, :3].copy()
            pre_step_category = env.current_target_category
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)
            viewer.sync()

            # Check the info dictionary for a hit instead of termination
            if info.get("hit", False):
                print(
                    f"PUNCH HIT #{info.get('total_hits', 1)}! "
                    f"(category {pre_step_category}, "
                    f"impact speed {info['impact_speed']:.2f} m/s, "
                    f"wind-up speed {info['max_windup_speed']:.2f} m/s)."
                )
                # The env already teleported the target to its next spot
                # inside env.step() above, so the frame we just synced shows
                # the *new* target, not the impact. Rewind to the pre-hit
                # position, throw it away from the punch, and let the arm
                # settle back to guard before the new target appears.
                post_hit_target_pos = env.model.body_pos[env.target_body_id, :3].copy()
                play_hit_recovery(
                    env,
                    viewer,
                    pre_hit_target_pos=pre_step_target_pos,
                    impact_speed=info["impact_speed"],
                    duration=args.recovery_pause,
                    slowdown=args.slowdown,
                )
                obs = env.observation
                env.model.body_pos[env.target_body_id, :3] = post_hit_target_pos
                mujoco.mj_forward(env.model, env.data)
                viewer.sync()

                # Notice we DO NOT call env.reset() here anymore! continuous_play=True
                # on the env also means it never truncates on its own, so this
                # session keeps running — robot pose and combo count persist
                # across hits — until the viewer window is closed.
            elif info.get("target_gave_up", False):
                # The target already relocated inside env.step() above with
                # no throw-away animation (nothing was hit), so the frame just
                # synced shows the new target directly.
                print(
                    f"Gave up on {pre_step_category} after "
                    f"{args.target_timeout_steps} steps; moving on."
                )

            elapsed = time.time() - step_start
            frame_time = env.action_dt * args.slowdown
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Replay the static arm+wheels PPO punch policy."
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument(
        "--from-sidecar",
        type=Path,
        default=None,
        help=(
            "Load env-shaping args from a training metadata sidecar so replay matches "
            "training conditions. Accepts the .json sidecar or the .zip model next to it. "
            "Explicit CLI flags still take precedence."
        ),
    )
    parser.add_argument("--episode-steps", type=int, default=600)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for target placement. Default: unset, so every run gets "
        "a fresh random sequence. Pass a fixed value to reproduce an exact replay.",
    )
    parser.add_argument(
        "--slowdown",
        type=float,
        default=1.0,
        help="Wall-clock slowdown factor for replay. 2.0 plays at half speed.",
    )
    parser.add_argument(
        "--post-hit-recovery-steps",
        type=int,
        default=0,
        help="Must match what the policy was trained with (train_continuous.py "
        "defaults to 25) or the recovery-to-guard behavior won't engage at "
        "all during replay - the env will just go target-live immediately, "
        "same as the old pre-recovery behavior. Default: 0 (off, safe for "
        "models trained before this existed). --from-sidecar fills this in "
        "automatically for a model's *final* save, but not for individual "
        f"numbered checkpoints, which have no sidecar of their own. ({POST_HIT_RECOVERY_STEPS} "
        "is train_continuous.py's current default.)",
    )
    parser.add_argument(
        "--target-timeout-steps",
        type=int,
        default=TARGET_TIMEOUT_STEPS,
        help="Live (non-recovery) steps to let a target sit unhit before it "
        "gives up and relocates on its own, so a stuck policy doesn't just "
        "stare at the same target forever during replay. Unlike recovery "
        "steps, this only changes env dynamics (not observation/action "
        "space), so it's safe for any checkpoint regardless of training era. "
        f"0 disables it. Default: {TARGET_TIMEOUT_STEPS}",
    )
    parser.add_argument(
        "--recovery-pause",
        type=float,
        default=0.5,
        help="Seconds after a hit spent throwing the old target away and "
        "settling the arm back to guard before the next target appears. "
        "0 disables the recovery beat and shows the next target immediately. "
        "Default: 0.5",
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
        "--target-depths",
        type=parse_depth_list,
        default=None,
        help="Comma-separated depth buckets to replay: close,middle,far, or all.",
    )
    parser.add_argument(
        "--target-heights",
        type=parse_height_list,
        default=None,
        help="Comma-separated height buckets to replay: low,middle,top, or all.",
    )
    parser.add_argument(
        "--target-sides",
        type=parse_side_list,
        default=None,
        help="Comma-separated side buckets to replay: left,middle,right, or all.",
    )
    parser.add_argument(
        "--no-shuffle-target-categories",
        dest="shuffle_target_categories",
        action="store_false",
        help="Keep category replay order deterministic.",
    )
    parser.set_defaults(shuffle_target_categories=True)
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
