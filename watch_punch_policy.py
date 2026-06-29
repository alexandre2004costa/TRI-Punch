import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from punch_env import (
    TARGET_DEPTH_BANDS,
    TARGET_HEIGHT_BANDS,
    TARGET_SIDE_BANDS,
    PunchArmEnv,
    filter_target_category_names,
    target_category_names,
)
import sidecar as sidecar_utils
from spawn_jitter import apply_spawn_jitter


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_POLICY = MODELS_DIR / "different_targets.zip"
CONTROL_MODE = "arm-wheels"
FRAME_SKIP = 2
UNLIMITED_EPISODE_STEPS = 10**9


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


def format_hit_message(info, include_windup=True):
    windup = (
        f", wind-up speed {info['max_windup_speed']:.2f} m/s)."
        if include_windup
        else ")."
    )
    return (
        "PUNCH HIT "
        f"(category {info.get('target_category', 'unknown')}, "
        f"impact speed {info['impact_speed']:.2f} m/s, "
        f"impact force {info['impact_force']:.1f} N, "
        f"punch range {info['punch_range']:.3f} m, "
        f"facing {info['facing_alignment']:.2f}"
        f"{windup}"
    )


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

    episode_steps = UNLIMITED_EPISODE_STEPS if args.no_episode_limit else args.episode_steps

    env = PunchArmEnv(
        episode_steps=episode_steps,
        frame_skip=FRAME_SKIP,
        randomize_target=args.target is None,
        target_speed_factor=args.target_speed_factor,
        target_mode=args.target_mode,
        tries_per_category=args.tries_per_category,
        shuffle_target_categories=args.shuffle_target_categories,
        target_categories=selected_target_categories(args),
        control_mode=CONTROL_MODE,
        seed=args.seed,
        kamikaze=args.kamikaze,
        defense_mode=args.defense_mode,
        multi_agent=args.multi_agent,
        opp_model_path=args.opp_policy
    )
    try:
        model = PPO.load(args.policy, env=env)
    except ValueError as exc:
        raise SystemExit(
            f"{args.policy} is not compatible with the current action/observation "
            "spaces. Train a new policy before replaying."
        ) from exc
    reset_options = {"target": args.target} if args.target is not None else None
    jitter_rng = np.random.default_rng(args.seed)
    obs, reset_info = env.reset(seed=args.seed, options=reset_options)
    apply_spawn_jitter(env, jitter_rng, args.position_jitter, args.yaw_jitter_deg)
    obs = env.observation

    print(
        "Watching PPO punch policy\n"
        "  Close the viewer to stop.\n"
        "  A hit prints impact speed and contact force in the terminal.\n"
        f"  Target mode: {'manual' if args.target is not None else args.target_mode}.\n"
        f"  Target movement: {'off' if args.target_speed_factor <= 0 else f'speed factor {args.target_speed_factor:.2f}'}.\n"
        "  Robot controls: arm + wheels.\n"
        f"  Playback slowdown: {args.slowdown:.2f}x.\n"
        f"  Continuous mode: {'on (no reset on hit or timeout)' if args.continuous else 'off'}.\n"
        f"  Spawn jitter: +/-{args.position_jitter:.3f} m, +/-{args.yaw_jitter_deg:.1f} deg.\n"
        f"  Episode time limit: {'none' if args.no_episode_limit else f'{args.episode_steps} steps'}.\n"
    )
    print_episode_start(reset_info)

    hit_active = False
    timeout_announced = False

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            viewer.sync()

            if args.continuous:
                if terminated and not hit_active:
                    print(format_hit_message(info))
                hit_active = terminated

                if truncated and not timeout_announced:
                    print("Episode step limit reached; continuing without reset (--continuous).")
                timeout_announced = truncated
            elif terminated:
                print(format_hit_message(info))
                time.sleep(0.7)
                obs, reset_info = env.reset(options=reset_options)
                apply_spawn_jitter(env, jitter_rng, args.position_jitter, args.yaw_jitter_deg)
                obs = env.observation
                print_episode_start(reset_info)
            elif truncated:
                print(
                    f"FALHOU ({info.get('target_category', 'unknown')}):\n"
                    f"  -> Distância final: {info['distance']:.3f} m (Melhor: {info['best_distance']:.3f} m)\n"
                    f"  -> Altura (Z): Alvo={info['target'][2]:.3f}m | Mão={info['hand_pos'][2]:.3f}m\n"
                    f"  -> Motores do Braço: {np.round(info['arm_joints'], 2)}\n"
                    f"  -> Facing: {info['facing_alignment']:.2f} | Punch Range: {info['punch_range']:.3f} m\n"
                )
                obs, reset_info = env.reset(options=reset_options)
                apply_spawn_jitter(env, jitter_rng, args.position_jitter, args.yaw_jitter_deg)
                obs = env.observation
                print_episode_start(reset_info)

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
    parser.add_argument("--episode-steps", type=int, default=35)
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

    parser.add_argument('--kamikaze', 
                        action='store_true', 
                        help='Faz o alvo perseguir o peito do robô')
    
    parser.add_argument('--defense-mode',
                        action='store_true',
                        help='Ativa penalizações de dano e recompensas de bloqueio')
    
    parser.add_argument('--multi-agent', 
                        action='store_true', 
                        help='Ativa o modo de 2 robôs para Self-Play')
    
    parser.add_argument('--opp-policy',
                        type=str,
                        default=None,
                        help='Caminho para o modelo do adversário (ex: models/gen_7.zip)'
                    )
    parser.add_argument(
        '--continuous',
        action='store_true',
        help='Keep simulating without resetting on hit or timeout, so both '
        'policies keep fighting continuously (useful with --multi-agent).'
    )
    parser.add_argument(
        "--position-jitter",
        type=float,
        default=0.0,
        help="Max +/- meters to randomize each robot's starting x/y spawn position on every "
        "reset, so repeated episodes between the same deterministic policies don't always "
        "play out identically. 0 disables it. Try 0.05 for --multi-agent duels. Default: 0.0",
    )
    parser.add_argument(
        "--yaw-jitter-deg",
        type=float,
        default=0.0,
        help="Max +/- degrees to randomize each robot's starting yaw on every reset. "
        "0 disables it. Try 15.0 for --multi-agent duels. Default: 0.0",
    )
    parser.add_argument(
        "--no-episode-limit",
        action="store_true",
        help="Remove the episode step timeout, so the episode only ends on a hit "
        "(or never, if combined with --continuous) instead of being cut off after "
        "--episode-steps steps.",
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
