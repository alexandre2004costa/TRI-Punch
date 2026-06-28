import argparse
import datetime as _dt
from email import parser
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import termios
import tty

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from continuous_punch_env import (
    POST_HIT_RECOVERY_STEPS,
    TARGET_DEPTH_BANDS,
    TARGET_HEIGHT_BANDS,
    TARGET_SIDE_BANDS,
    TARGET_TIMEOUT_STEPS,
    PunchArmEnv,
    filter_target_category_names,
    target_category_names,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_OUTPUT = MODELS_DIR / "continuous"
CHECKPOINT_RE = re.compile(r"_(\d+)_steps\.zip$")
UNLIMITED_TRAIN_CHUNK = 10_000

# The trainer is intentionally fixed to the wheeled humanoid punch setup.
# Target motion stays static; target placement can still vary through the
# category/legacy options below.
CONTROL_MODE = "arm-wheels"
FRAME_SKIP = 2


class StopOnSpaceCallback(BaseCallback):
    """Stop training when Space is pressed in an interactive terminal."""

    def __init__(self):
        super().__init__()
        self._fd = None
        self._old_terminal_settings = None
        self.stop_requested = False

    def _on_training_start(self) -> None:
        if not sys.stdin.isatty():
            print("No interactive terminal detected; use Ctrl+C to stop training.")
            return

        self._fd = sys.stdin.fileno()
        self._old_terminal_settings = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        print("Training without a timestep limit. Press Space to stop after the current PPO step.")

    def _on_step(self) -> bool:
        if self._fd is None:
            return True

        while select.select([sys.stdin], [], [], 0)[0]:
            char = os.read(self._fd, 1)
            if char == b" ":
                self.stop_requested = True
                print("\nSpace pressed; stopping training and saving the model...")
                return False
        return True

    def _on_training_end(self) -> None:
        self.restore_terminal()

    def restore_terminal(self) -> None:
        if self._fd is not None and self._old_terminal_settings is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_terminal_settings)
        self._fd = None
        self._old_terminal_settings = None


class StopAfterHitsCallback(BaseCallback):
    """Stop training after a fixed number of successful hits across all envs."""

    def __init__(self, total_hits_target):
        super().__init__()
        self.total_hits_target = total_hits_target
        self.completed_hits = 0
        self.stop_requested = False

    def _on_training_start(self) -> None:
        print(f"Training for {self.total_hits_target} total successful hits.")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            # We look for the exact step where the hit occurred
            if info.get("hit", False):
                self.completed_hits += 1
                category = info.get("target_category", "unknown")
                speed = info.get("impact_speed", 0.0)
                
                print(
                    f"Hit {self.completed_hits}/{self.total_hits_target} "
                    f"(category={category}, speed={speed:.2f} m/s)."
                )
                
                if self.completed_hits >= self.total_hits_target:
                    self.stop_requested = True
                    print("Requested hit count reached; stopping training.")
                    return False
        return True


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


def selected_category_count(args):
    return len(selected_target_categories(args))


def make_env(args, rank=0):
    def _init():
        return PunchArmEnv(
            episode_steps=args.episode_steps,
            frame_skip=FRAME_SKIP,
            randomize_target=True,
            target_speed_factor=args.target_speed_factor,
            target_mode=args.target_mode,
            tries_per_category=args.tries_per_category,
            shuffle_target_categories=args.shuffle_target_categories,
            target_categories=selected_target_categories(args),
            control_mode=CONTROL_MODE,
            seed=args.seed + rank if args.seed is not None else None,
            post_hit_recovery_steps=args.post_hit_recovery_steps,
            target_timeout_steps=args.target_timeout_steps,
        )

    return _init


def checkpoint_step(path):
    match = CHECKPOINT_RE.search(path.name)
    if match is None:
        return -1
    return int(match.group(1))


def latest_checkpoint(output):
    checkpoint_pattern = f"{output.name}_*_steps.zip"
    checkpoints = list(output.parent.glob(checkpoint_pattern))
    if checkpoints:
        return max(checkpoints, key=lambda path: (checkpoint_step(path), path.stat().st_mtime))

    final_model = output.with_suffix(".zip")
    if final_model.exists():
        return final_model

    if output.exists():
        return output

    return None


def create_model(args, env):
    policy_kwargs = {"net_arch": [args.hidden_size] * args.num_layers}
    return PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        policy_kwargs=policy_kwargs,
        device=args.device,
        verbose=1,
        seed=args.seed,
        tensorboard_log=str(args.tensorboard_log) if args.tensorboard_log else None,
    )


def load_model(path, args, env):
    try:
        model = PPO.load(path, env=env, device=args.device)
        model.set_env(env)
    except ValueError as exc:
        raise ValueError(
            f"{path} is not compatible with this static wheeled humanoid setup. "
            "Start a new model or resume from a checkpoint trained with the same action "
            "and observation spaces."
        ) from exc

    model.verbose = 1
    if args.tensorboard_log is not None:
        model.tensorboard_log = str(args.tensorboard_log)
    return model


def learn(model, args, callback, reset_num_timesteps):
    callbacks = [callback]
    hit_callback = None

    if args.total_hits is not None:
        hit_callback = StopAfterHitsCallback(args.total_hits)
        callbacks.append(hit_callback)

    if args.total_timesteps is not None:
        try:
            model.learn(
                total_timesteps=args.total_timesteps,
                progress_bar=True,
                callback=CallbackList(callbacks),
                reset_num_timesteps=reset_num_timesteps,
            )
        except KeyboardInterrupt:
            print("\nInterrupted; saving the model...")
        return

    stop_callback = None
    if hit_callback is None:
        stop_callback = StopOnSpaceCallback()
        callbacks.append(stop_callback)

    callback_list = CallbackList(callbacks)
    try:
        first_chunk = True
        while True:
            model.learn(
                total_timesteps=UNLIMITED_TRAIN_CHUNK,
                progress_bar=False,
                callback=callback_list,
                reset_num_timesteps=reset_num_timesteps and first_chunk,
            )
            first_chunk = False
            if stop_callback is not None and stop_callback.stop_requested:
                break
            if hit_callback is not None and hit_callback.stop_requested:
                break
    except KeyboardInterrupt:
        print("\nInterrupted; saving the model...")
    finally:
        if stop_callback is not None:
            stop_callback.restore_terminal()


def validate_args(args):
    if args.tries_per_category < 1:
        raise SystemExit("--tries-per-category must be at least 1.")
    if args.total_hits is not None and args.total_hits < 1:
        raise SystemExit("--total-hits must be at least 1.")
    if args.num_envs < 1:
        raise SystemExit("--num-envs must be at least 1.")
    if args.target_categories is not None and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("--target-categories cannot be combined with target filters.")
    if args.target_mode == "categories" and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        pass # Allow filters if using categories
    elif args.target_mode != "categories" and (
        args.target_categories is not None
        or args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("Target category filters only work with --target-mode categories.")


def build_vec_env(args):
    if args.num_envs > 1:
        env = SubprocVecEnv([make_env(args, i) for i in range(args.num_envs)])
    else:
        env = DummyVecEnv([make_env(args, 0)])
    return VecMonitor(env)


def choose_model(args, env):
    if args.resume_from is not None:
        model = load_model(args.resume_from, args, env)
        print(f"Resuming training from {args.resume_from}")
        return model, False

    if args.new_model:
        print("Creating a new PPO model because --new-model was passed.")
        return create_model(args, env), True

    latest_model = latest_checkpoint(args.output)
    if latest_model is None:
        print("No checkpoint found; creating a new PPO model.")
        return create_model(args, env), True

    try:
        model = load_model(latest_model, args, env)
    except ValueError as exc:
        print(f"Could not resume from {latest_model}: {exc}")
        print("Creating a new PPO model.")
        return create_model(args, env), True

    print(f"Resuming training from latest checkpoint {latest_model}")
    return model, False


METADATA_SCHEMA_VERSION = 1


def _git_info(repo_root):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        ).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        ).decode()
        dirty = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        dirty = None

    return {"commit": commit, "dirty": dirty}


def _args_to_dict(args):
    out = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def write_metadata_sidecar(args, model, mean_reward, std_reward):
    """Write a JSON sidecar next to the saved model describing this training run."""
    sidecar_path = args.output.with_suffix(".json")
    payload = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "saved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git": _git_info(ROOT),
        "model_path": str(args.output.with_suffix(".zip")),
        "total_trained_timesteps": int(getattr(model, "num_timesteps", 0)),
        "control_mode": CONTROL_MODE,
        "frame_skip": FRAME_SKIP,
        "selected_target_categories": selected_target_categories(args),
        "eval": {
            "n_episodes": args.eval_episodes,
            "mean_reward": float(mean_reward),
            "std_reward": float(std_reward),
        },
        "args": _args_to_dict(args),
    }
    sidecar_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"  Wrote training metadata to {sidecar_path}")


def train(args):
    validate_args(args)

    if args.target_mode == "categories" and args.total_timesteps is None and args.total_hits is None:
        # Give the agent a target of 10 hits per category/try combination
        args.total_hits = selected_category_count(args) * args.tries_per_category * 10
        print(
            f"Training for {args.total_hits} total hits across all categories."
        )

    print(
        "Training setup\n"
        f"  Robot controls: arm + wheels\n"
        f"  Target motion: static\n"
        f"  Target mode: {args.target_mode}\n"
        f"  Target categories: {selected_category_count(args)} selected\n"
        f"  Parallel environments: {args.num_envs}"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.tensorboard_log is not None:
        args.tensorboard_log.mkdir(parents=True, exist_ok=True)

    env = build_vec_env(args)
    eval_env = VecMonitor(DummyVecEnv([make_env(args, 0)]))

    try:
        model, reset_num_timesteps = choose_model(args, env)
        checkpoint_callback = CheckpointCallback(
            save_freq=args.checkpoint_freq,
            save_path=str(args.output.parent),
            name_prefix=args.output.name,
        )

        learn(model, args, checkpoint_callback, reset_num_timesteps)
        model.save(args.output)

        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=args.eval_episodes,
            deterministic=True,
        )
    finally:
        env.close()
        eval_env.close()

    print(
        "Training complete\n"
        f"  Saved PPO policy to {args.output}.zip\n"
        f"  Mean eval reward over {args.eval_episodes} episodes: {mean_reward:.2f}\n"
        f"  Eval reward std: {std_reward:.2f}"
    )

    write_metadata_sidecar(args, model, mean_reward, std_reward)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the static wheeled humanoid punch policy with PPO."
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help=(
            "Optional PPO environment steps to train for. If omitted, category mode "
            "trains one balanced target pass; legacy mode trains until Space is pressed."
        ),
    )
    parser.add_argument("--episode-steps", type=int, default=600)
    parser.add_argument(
        "--target-mode",
        choices=("categories", "legacy", "random"),  # <-- Added random
        default="random",                            # <-- Made it the default!
        help="Target sampling mode. Default: random",
    )
    parser.add_argument(
        "--tries-per-category",
        type=int,
        default=3,
        help="Number of tries per target category in category mode. Default: 3",
    )
    parser.add_argument(
        "--target-categories",
        type=parse_category_list,
        default=None,
        help=(
            "Comma-separated target categories to train on, for example "
            "close_low_right,far_top_left."
        ),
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
        "--total-hits", # <-- RENAMED
        type=int,
        default=None,
        help="Stop after this many successful hits are landed.",
    )
    parser.add_argument(
        "--no-shuffle-target-categories",
        dest="shuffle_target_categories",
        action="store_false",
        help="Keep category tries in deterministic order.",
    )
    parser.set_defaults(shuffle_target_categories=True)
    parser.add_argument(
        "--target-speed-factor",
        type=float,
        default=0.0,
        help="Speed multiplier for moving targets. 0 keeps the target static; "
        "1.0 uses the default speed range; larger values move it faster. Default: 0.0",
    )
    parser.add_argument(
        "--post-hit-recovery-steps",
        type=int,
        default=POST_HIT_RECOVERY_STEPS,
        help="Env steps after each hit during which the new target is hidden "
        "from observation and the only reward is for bringing the arm back "
        "to LOW_GUARD_POSE. 0 disables this and goes target-live immediately, "
        f"matching the old behavior. Default: {POST_HIT_RECOVERY_STEPS}",
    )
    parser.add_argument(
        "--target-timeout-steps",
        type=int,
        default=TARGET_TIMEOUT_STEPS,
        help="Live (non-recovery) env steps to let a target sit unhit before "
        "it gives up and relocates on its own, the same as Stage 0-2's "
        "per-attempt episode timeout used to. Avoids burning the rest of a "
        "long continuous episode stuck on one unsolved placement. 0 disables "
        f"it, matching the old unlimited behavior. Default: {TARGET_TIMEOUT_STEPS}",
    )

    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.003,
        help=(
            "PPO entropy bonus. Continuous sparring needs the policy to keep "
            "exploring drive-then-punch behavior across a wide arena instead "
            "of collapsing onto a single safe routine early, but 0.01 (this "
            "project's old default) was too strong once the extension/"
            "action-rate/recovery penalties were raised: train/std climbed "
            "from ~14 to ~22 over 19M steps with no sign of leveling off, "
            "meaning the optimizer was chasing the entropy bonus instead of "
            "settling on a policy. 0.0 (the PPO library default) avoids that "
            "but risks collapsing onto a single safe routine early. "
            "Default: 0.003"
        ),
    )
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)

    parser.add_argument("--checkpoint-freq", type=int, default=20_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="PyTorch device for PPO. Default: auto",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional existing PPO model path to continue training from.",
    )
    parser.add_argument(
        "--new-model",
        action="store_true",
        help="Start a new PPO model instead of automatically resuming the latest checkpoint.",
    )
    parser.add_argument(
        "--tensorboard-log",
        type=Path,
        default=None,
        help="Optional directory for TensorBoard logs.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="Number of parallel environments. Default: 4",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
