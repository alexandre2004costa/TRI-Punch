import argparse
import os
from pathlib import Path
import re
import select
import sys
import termios
import tty

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import torch

from punch_env import PunchArmEnv, target_category_names


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_OUTPUT = MODELS_DIR / "different_targets"
CHECKPOINT_RE = re.compile(r"_(\d+)_steps\.zip$")
UNLIMITED_TRAIN_CHUNK = 10_000
OLD_ARM_OBS_SIZE = 25
OLD_ARM_ACTION_SIZE = 3
OLD_WHEEL_OBS_SIZE = 29
WHEEL_ACTION_SIZE = 5
WHEEL_OBS_INSERT_AT = 9
WHEEL_OBS_SIZE = 4
RANGE_AND_FACING_OBS_SIZE = 6
EXPANDED_OBS_SIZE = WHEEL_OBS_SIZE + RANGE_AND_FACING_OBS_SIZE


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


class StopAfterTriesCallback(BaseCallback):
    """Stop training after a fixed number of completed episodes."""

    def __init__(self, total_tries):
        super().__init__()
        self.total_tries = total_tries
        self.completed_tries = 0
        self.stop_requested = False

    def _on_training_start(self) -> None:
        print(f"Training for {self.total_tries} completed tries.")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.completed_tries += 1
                category = info.get("target_category", "unknown")
                print(
                    f"Try {self.completed_tries}/{self.total_tries} complete "
                    f"(category={category}, reward={info['episode']['r']:.2f}, "
                    f"length={info['episode']['l']})."
                )
                if self.completed_tries >= self.total_tries:
                    self.stop_requested = True
                    print("Requested try count reached; stopping training.")
                    return False
        return True


def build_env(args):
    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        randomize_target=True,
        moving_target=not args.static_target,
        target_mode=args.target_mode,
        tries_per_category=args.tries_per_category,
        shuffle_target_categories=args.shuffle_target_categories,
        target_categories=args.target_categories,
        seed=args.seed,
    )
    return Monitor(env)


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


def selected_category_count(args):
    if args.target_categories is not None:
        return len(args.target_categories)
    return len(target_category_names())


def create_model(args, env):
    policy_kwargs = {"net_arch": [args.hidden_size, args.hidden_size]}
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


def _copy_obs_layer_with_insert(new_tensor, old_tensor, insert_at, inserted_size):
    if new_tensor.shape[0] != old_tensor.shape[0]:
        raise ValueError(
            f"hidden size mismatch: old layer has {old_tensor.shape[0]} rows, "
            f"new layer has {new_tensor.shape[0]}"
        )
    expected_width = old_tensor.shape[1] + inserted_size
    if new_tensor.shape[1] != expected_width:
        raise ValueError(
            f"expected new observation width {expected_width}, got {new_tensor.shape[1]}"
        )

    new_tensor[:, :insert_at] = old_tensor[:, :insert_at]
    new_tensor[:, insert_at + inserted_size :] = old_tensor[:, insert_at:]


def _copy_arm_obs_expanded_layer(new_tensor, old_tensor):
    if old_tensor.shape[1] != OLD_ARM_OBS_SIZE:
        raise ValueError(f"expected old observation width {OLD_ARM_OBS_SIZE}, got {old_tensor.shape[1]}")
    _copy_obs_layer_with_insert(
        new_tensor,
        old_tensor,
        WHEEL_OBS_INSERT_AT,
        EXPANDED_OBS_SIZE,
    )


def _copy_wheel_obs_expanded_layer(new_tensor, old_tensor):
    if old_tensor.shape[1] != OLD_WHEEL_OBS_SIZE:
        raise ValueError(f"expected old observation width {OLD_WHEEL_OBS_SIZE}, got {old_tensor.shape[1]}")
    _copy_obs_layer_with_insert(
        new_tensor,
        old_tensor,
        WHEEL_OBS_INSERT_AT + WHEEL_OBS_SIZE,
        RANGE_AND_FACING_OBS_SIZE,
    )


def initialize_from_arm_policy(model, arm_policy_path):
    old_model = PPO.load(arm_policy_path, device=model.device)
    if old_model.action_space.shape != (OLD_ARM_ACTION_SIZE,):
        raise ValueError(
            f"{arm_policy_path} has action space {old_model.action_space.shape}, "
            f"expected ({OLD_ARM_ACTION_SIZE},)"
        )
    if old_model.observation_space.shape != (OLD_ARM_OBS_SIZE,):
        raise ValueError(
            f"{arm_policy_path} has observation space {old_model.observation_space.shape}, "
            f"expected ({OLD_ARM_OBS_SIZE},)"
        )

    old_state = old_model.policy.state_dict()
    new_state = model.policy.state_dict()
    transferred = []

    with torch.no_grad():
        for name, old_tensor in old_state.items():
            if name not in new_state:
                continue

            new_tensor = new_state[name]
            if new_tensor.shape == old_tensor.shape:
                new_tensor.copy_(old_tensor)
                transferred.append(name)
            elif name in (
                "mlp_extractor.policy_net.0.weight",
                "mlp_extractor.value_net.0.weight",
            ):
                _copy_arm_obs_expanded_layer(new_tensor, old_tensor)
                transferred.append(name)
            elif name == "action_net.weight":
                new_tensor[:OLD_ARM_ACTION_SIZE, :].copy_(old_tensor)
                transferred.append(name)
            elif name == "action_net.bias":
                new_tensor[:OLD_ARM_ACTION_SIZE].copy_(old_tensor)
                transferred.append(name)
            elif name == "log_std":
                new_tensor[:OLD_ARM_ACTION_SIZE].copy_(old_tensor)
                transferred.append(name)

    model.policy.load_state_dict(new_state)
    return transferred


def initialize_from_wheel_policy(model, wheel_policy_path):
    old_model = PPO.load(wheel_policy_path, device=model.device)
    if old_model.action_space.shape != (WHEEL_ACTION_SIZE,):
        raise ValueError(
            f"{wheel_policy_path} has action space {old_model.action_space.shape}, "
            f"expected ({WHEEL_ACTION_SIZE},)"
        )
    if old_model.observation_space.shape != (OLD_WHEEL_OBS_SIZE,):
        raise ValueError(
            f"{wheel_policy_path} has observation space {old_model.observation_space.shape}, "
            f"expected ({OLD_WHEEL_OBS_SIZE},) for a pre-range/facing wheel policy"
        )

    old_state = old_model.policy.state_dict()
    new_state = model.policy.state_dict()
    transferred = []

    with torch.no_grad():
        for name, old_tensor in old_state.items():
            if name not in new_state:
                continue

            new_tensor = new_state[name]
            if new_tensor.shape == old_tensor.shape:
                new_tensor.copy_(old_tensor)
                transferred.append(name)
            elif name in (
                "mlp_extractor.policy_net.0.weight",
                "mlp_extractor.value_net.0.weight",
            ):
                _copy_wheel_obs_expanded_layer(new_tensor, old_tensor)
                transferred.append(name)

    model.policy.load_state_dict(new_state)
    return transferred


def load_model(path, args, env):
    try:
        model = PPO.load(path, env=env, device=args.device)
        model.set_env(env)
    except ValueError as exc:
        raise ValueError(
            f"{path} is not compatible with the current environment spaces. "
            "A checkpoint can have the right 5-action space but still fail if "
            "its observation width differs. Use --init-from-wheel-policy for "
            "old 5-action/29-observation wheel policies, or --init-from-arm-policy "
            "for old 3-action/25-observation arm policies."
        ) from exc
    model.verbose = 1
    if args.tensorboard_log is not None:
        model.tensorboard_log = str(args.tensorboard_log)
    return model


def learn(model, args, callback, reset_num_timesteps):
    callbacks = [callback]
    try_callback = None
    if args.total_tries is not None:
        try_callback = StopAfterTriesCallback(args.total_tries)
        callbacks.append(try_callback)

    if args.total_timesteps is not None:
        model.learn(
            total_timesteps=args.total_timesteps,
            progress_bar=True,
            callback=CallbackList(callbacks),
            reset_num_timesteps=reset_num_timesteps,
        )
        return

    stop_callback = None
    if try_callback is None:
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
            if try_callback is not None and try_callback.stop_requested:
                break
    except KeyboardInterrupt:
        print("\nInterrupted; saving the model...")
    finally:
        if stop_callback is not None:
            stop_callback.restore_terminal()


def train(args):
    init_args = [
        name
        for name, value in (
            ("--resume-from", args.resume_from),
            ("--init-from-arm-policy", args.init_from_arm_policy),
            ("--init-from-wheel-policy", args.init_from_wheel_policy),
        )
        if value is not None
    ]
    if len(init_args) > 1:
        raise SystemExit(f"{' and '.join(init_args)} cannot be used together.")
    if args.tries_per_category < 1:
        raise SystemExit("--tries-per-category must be at least 1.")
    if args.total_tries is not None and args.total_tries < 1:
        raise SystemExit("--total-tries must be at least 1.")
    if args.target_mode != "categories" and args.target_categories is not None:
        raise SystemExit("--target-categories only works with --target-mode categories.")
    if args.target_mode == "categories" and args.total_timesteps is None and args.total_tries is None:
        args.total_tries = selected_category_count(args) * args.tries_per_category
        print(
            f"Using one balanced target pass: {args.tries_per_category} tries x "
            f"{selected_category_count(args)} categories = {args.total_tries} tries."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.tensorboard_log is not None:
        args.tensorboard_log.mkdir(parents=True, exist_ok=True)

    env = build_env(args)
    eval_env = build_env(args)

    if args.init_from_arm_policy is not None:
        model = create_model(args, env)
        try:
            transferred = initialize_from_arm_policy(model, args.init_from_arm_policy)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"Created a new wheel-enabled PPO model initialized from {args.init_from_arm_policy}"
        )
        print(f"Transferred {len(transferred)} policy tensors from the arm-only model.")
        reset_num_timesteps = True
    elif args.init_from_wheel_policy is not None:
        model = create_model(args, env)
        try:
            transferred = initialize_from_wheel_policy(model, args.init_from_wheel_policy)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"Created a new range/facing PPO model initialized from {args.init_from_wheel_policy}"
        )
        print(f"Transferred {len(transferred)} policy tensors from the previous wheel model.")
        reset_num_timesteps = True
    elif args.resume_from is not None:
        try:
            model = load_model(args.resume_from, args, env)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Resuming training from {args.resume_from}")
        reset_num_timesteps = False
    elif not args.new_model:
        latest_model = latest_checkpoint(args.output)
        if latest_model is not None:
            try:
                model = load_model(latest_model, args, env)
                print(f"Resuming training from latest checkpoint {latest_model}")
                reset_num_timesteps = False
            except ValueError as exc:
                print(f"Could not resume from {latest_model}: {exc}")
                print("Creating a new PPO model for the wheel-enabled action space.")
                model = create_model(args, env)
                reset_num_timesteps = True
        else:
            model = create_model(args, env)
            print("No checkpoint found; creating a new PPO model")
            reset_num_timesteps = True
    else:
        model = create_model(args, env)
        print("Creating a new PPO model because --new-model was passed")
        reset_num_timesteps = True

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

    print(
        "Training complete\n"
        f"  Saved PPO policy to {args.output}.zip\n"
        f"  Mean eval reward over {args.eval_episodes} episodes: {mean_reward:.2f}\n"
        f"  Eval reward std: {std_reward:.2f}"
    )

    env.close()
    eval_env.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a MuJoCo wheeled punch policy with PPO."
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help=(
            "Optional total PPO environment steps to train for. If omitted, "
            "category mode trains one balanced try pass; legacy mode trains until Space is pressed."
        ),
    )
    parser.add_argument("--episode-steps", type=int, default=35)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument(
        "--static-target",
        action="store_true",
        help="Keep the opponent head still instead of moving it during training.",
    )
    parser.add_argument(
        "--target-mode",
        choices=("categories", "legacy"),
        default="categories",
        help="Target sampling mode. categories balances tries across difficulty buckets. Default: categories",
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
            "Comma-separated target categories to train on. "
            "Examples: low is invalid; use names like close_low_right,far_top_left."
        ),
    )
    parser.add_argument(
        "--total-tries",
        type=int,
        default=None,
        help="Stop training after this many completed tries/episodes. Default: one balanced category pass in category mode.",
    )
    parser.add_argument(
        "--no-shuffle-target-categories",
        dest="shuffle_target_categories",
        action="store_false",
        help="Keep category tries in deterministic order instead of shuffling each pass.",
    )
    parser.set_defaults(shuffle_target_categories=True)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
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
        help="Optional existing PPO model path to continue training from. Overrides automatic latest-checkpoint resume.",
    )
    parser.add_argument(
        "--init-from-arm-policy",
        type=Path,
        default=None,
        help=(
            "Start a new 5-action wheel policy initialized from an old 3-action "
            "arm-only PPO policy. This is transfer learning, not a normal resume."
        ),
    )
    parser.add_argument(
        "--init-from-wheel-policy",
        type=Path,
        default=None,
        help=(
            "Start a new current-observation policy initialized from an older "
            "5-action wheel PPO policy that did not yet observe punch range or facing. "
            "This is transfer learning, not a normal resume."
        ),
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
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
