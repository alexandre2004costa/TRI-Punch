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

from punch_env import PunchArmEnv


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_OUTPUT = MODELS_DIR / "punch_policy_ppo_new"
CHECKPOINT_RE = re.compile(r"_(\d+)_steps\.zip$")
UNLIMITED_TRAIN_CHUNK = 10_000
OLD_ARM_OBS_SIZE = 25
OLD_ARM_ACTION_SIZE = 3
WHEEL_OBS_INSERT_AT = 9
WHEEL_OBS_SIZE = 4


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


def build_env(args):
    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        randomize_target=True,
        moving_target=not args.static_target,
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


def _copy_obs_expanded_layer(new_tensor, old_tensor):
    if old_tensor.shape[1] != OLD_ARM_OBS_SIZE:
        raise ValueError(f"expected old observation width {OLD_ARM_OBS_SIZE}, got {old_tensor.shape[1]}")
    if new_tensor.shape[1] != OLD_ARM_OBS_SIZE + WHEEL_OBS_SIZE:
        raise ValueError(f"expected new observation width {OLD_ARM_OBS_SIZE + WHEEL_OBS_SIZE}, got {new_tensor.shape[1]}")
    if new_tensor.shape[0] != old_tensor.shape[0]:
        raise ValueError(
            f"hidden size mismatch: old layer has {old_tensor.shape[0]} rows, "
            f"new layer has {new_tensor.shape[0]}"
        )

    new_tensor[:, :WHEEL_OBS_INSERT_AT] = old_tensor[:, :WHEEL_OBS_INSERT_AT]
    new_tensor[:, WHEEL_OBS_INSERT_AT + WHEEL_OBS_SIZE :] = old_tensor[:, WHEEL_OBS_INSERT_AT:]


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
                _copy_obs_expanded_layer(new_tensor, old_tensor)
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


def load_model(path, args, env):
    try:
        model = PPO.load(path, env=env, device=args.device)
        model.set_env(env)
    except ValueError as exc:
        raise ValueError(
            f"{path} is not compatible with the current environment spaces. "
            "The wheel-enabled model now uses 5 actions, so older 3-action "
            "checkpoints need a fresh PPO model."
        ) from exc
    model.verbose = 1
    if args.tensorboard_log is not None:
        model.tensorboard_log = str(args.tensorboard_log)
    return model


def learn(model, args, callback, reset_num_timesteps):
    if args.total_timesteps is not None:
        model.learn(
            total_timesteps=args.total_timesteps,
            progress_bar=True,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
        )
        return

    stop_callback = StopOnSpaceCallback()
    callbacks = CallbackList([callback, stop_callback])
    try:
        first_chunk = True
        while not stop_callback.stop_requested:
            model.learn(
                total_timesteps=UNLIMITED_TRAIN_CHUNK,
                progress_bar=False,
                callback=callbacks,
                reset_num_timesteps=reset_num_timesteps and first_chunk,
            )
            first_chunk = False
    except KeyboardInterrupt:
        print("\nInterrupted; saving the model...")
    finally:
        stop_callback.restore_terminal()


def train(args):
    if args.resume_from is not None and args.init_from_arm_policy is not None:
        raise SystemExit("--resume-from and --init-from-arm-policy cannot be used together.")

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
        description="Train a MuJoCo arm punch policy with PPO."
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Optional total PPO environment steps to train for. If omitted, train until Space is pressed.",
    )
    parser.add_argument("--episode-steps", type=int, default=20)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument(
        "--static-target",
        action="store_true",
        help="Keep the opponent head still instead of moving it during training.",
    )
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
