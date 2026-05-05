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
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor

from punch_env import (
    TARGET_DEPTH_BANDS,
    TARGET_HEIGHT_BANDS,
    TARGET_SIDE_BANDS,
    PunchArmEnv,
    filter_target_category_names,
    target_category_names,
)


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
CONTROL_MODES = ("arm", "arm-wheels", "arm-torso", "full")

CURRICULUM_PHASES = {
    "smoke": {
        "control_mode": "arm",
        "target_motion": "static",
        "target_categories": ["close_middle_middle"],
        "total_timesteps": 2_000,
        "output": MODELS_DIR / "smoke_arm_static_close",
        "new_model": True,
    },
    "arm-static-center": {
        "control_mode": "arm",
        "target_motion": "static",
        "target_categories": ["close_middle_middle", "middle_middle_middle"],
        "output": MODELS_DIR / "arm_static_center",
    },
    "arm-static-varied": {
        "control_mode": "arm",
        "target_motion": "static",
        "target_categories": filter_target_category_names(depths=("close", "middle")),
        "output": MODELS_DIR / "arm_static_varied",
    },
    "arm-torso-static-turning": {
        "control_mode": "arm-torso",
        "target_motion": "static",
        "target_categories": [
            "close_middle_middle",
            "middle_middle_middle",
            "close_middle_left",
            "close_middle_right",
            "middle_middle_left",
            "middle_middle_right",
        ],
        "output": MODELS_DIR / "arm_torso_static_turning",
        "total_tries": 6_000,
    },
    "full-static-center": {
        "control_mode": "full",
        "target_motion": "static",
        "target_categories": ["close_middle_middle", "middle_middle_middle"],
        "output": MODELS_DIR / "full_static_center",
        "total_tries": 2_000,
    },
    "wheel-static-center": {
        "control_mode": "arm-wheels",
        "target_motion": "static",
        "target_categories": ["close_middle_middle", "middle_middle_middle"],
        "output": MODELS_DIR / "wheel_static_center",
        "total_tries": 2_000,
    },
    "full-static-turning": {
        "control_mode": "full",
        "target_motion": "static",
        "target_categories": [
            "close_middle_middle",
            "middle_middle_middle",
            "close_middle_left",
            "close_middle_right",
            "middle_middle_left",
            "middle_middle_right",
        ],
        "output": MODELS_DIR / "full_static_turning",
        "total_tries": 6_000,
    },
    "wheel-static-turning": {
        "control_mode": "arm-wheels",
        "target_motion": "static",
        "target_categories": [
            "close_middle_middle",
            "middle_middle_middle",
            "close_middle_left",
            "close_middle_right",
            "middle_middle_left",
            "middle_middle_right",
        ],
        "output": MODELS_DIR / "wheel_static_turning",
        "total_tries": 6_000,
    },
    "wheel-static-range": {
        "control_mode": "arm-wheels",
        "target_motion": "static",
        "target_categories": [
            "close_middle_middle",
            "middle_middle_middle",
            "far_middle_middle",
            "far_middle_left",
            "far_middle_right",
        ],
        "output": MODELS_DIR / "wheel_static_range",
        "total_tries": 6_000,
    },
    "static-all-targets": {
        "control_mode": "full",
        "target_motion": "static",
        "target_categories": None,
        "output": MODELS_DIR / "static_all_targets",
        "total_tries": 10_000,
    },
    "moving-easy": {
        "control_mode": "full",
        "target_motion": "moving",
        "target_categories": [
            "close_middle_middle",
            "middle_middle_middle",
            "close_middle_left",
            "close_middle_right",
        ],
        "output": MODELS_DIR / "moving_easy",
        "total_tries": 6_000,
    },
    "moving-turn-range": {
        "control_mode": "full",
        "target_motion": "moving",
        "target_categories": [
            "close_middle_left",
            "close_middle_right",
            "middle_middle_left",
            "middle_middle_right",
            "far_middle_left",
            "far_middle_right",
            "far_middle_middle",
        ],
        "output": MODELS_DIR / "moving_turn_range",
        "total_tries": 10_000,
    },
    "final": {
        "control_mode": "full",
        "target_motion": "moving",
        "target_categories": None,
        "output": MODELS_DIR / "punch_policy_ppo_final",
        "total_tries": 20_000,
    },
}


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


def make_env(args, rank=0):
    """Fábrica de ambientes para paralelização."""
    def _init():
        env = PunchArmEnv(
            episode_steps=args.episode_steps,
            frame_skip=args.frame_skip,
            randomize_target=True,
            moving_target=not target_is_static(args),
            target_mode=args.target_mode,
            tries_per_category=args.tries_per_category,
            shuffle_target_categories=args.shuffle_target_categories,
            target_categories=selected_target_categories(args),
            control_mode=args.control_mode,
            # Sementes diferentes para cada processo não gerarem a mesma sequência
            seed=args.seed + rank if args.seed is not None else None,
        )
        return env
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


def target_is_static(args):
    if args.static_target:
        return True
    return args.target_motion == "static"


def option_was_provided(*option_names):
    prefixes = tuple(f"{option}=" for option in option_names)
    return any(
        arg in option_names or arg.startswith(prefixes)
        for arg in sys.argv[1:]
    )


def apply_curriculum_phase(args):
    if args.curriculum_phase is None:
        return

    phase = CURRICULUM_PHASES[args.curriculum_phase]
    option_map = {
        "control_mode": ("--control-mode",),
        "target_motion": ("--target-motion", "--static-target"),
        "target_categories": ("--target-categories", "--target-depths", "--target-heights", "--target-sides"),
        "total_timesteps": ("--total-timesteps",),
        "total_tries": ("--total-tries",),
        "output": ("--output",),
        "new_model": (
            "--new-model",
            "--resume-from",
            "--init-from-arm-policy",
            "--init-from-wheel-policy",
            "--init-from-control-policy",
        ),
    }
    for key, option_names in option_map.items():
        if key not in phase or option_was_provided(*option_names):
            continue
        setattr(args, key, phase[key])

    if "target_categories" in phase and not option_was_provided(
        "--target-categories", "--target-depths", "--target-heights", "--target-sides"
    ):
        args.target_depths = None
        args.target_heights = None
        args.target_sides = None


def create_model(args, env):
    # Isto cria uma lista com a largura repetida 'num_layers' vezes. 
    # Ex: se hidden_size=128 e num_layers=3, gera [128, 128, 128]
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
    if old_model.observation_space.shape not in (
        (OLD_ARM_OBS_SIZE,),
        model.observation_space.shape,
    ):
        raise ValueError(
            f"{arm_policy_path} has observation space {old_model.observation_space.shape}, "
            f"expected ({OLD_ARM_OBS_SIZE},) or {model.observation_space.shape}"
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
            ) and old_tensor.shape[1] == OLD_ARM_OBS_SIZE:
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
    if old_model.observation_space.shape not in (
        (OLD_WHEEL_OBS_SIZE,),
        model.observation_space.shape,
    ):
        raise ValueError(
            f"{wheel_policy_path} has observation space {old_model.observation_space.shape}, "
            f"expected ({OLD_WHEEL_OBS_SIZE},) or {model.observation_space.shape}"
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
            ) and old_tensor.shape[1] == OLD_WHEEL_OBS_SIZE:
                _copy_wheel_obs_expanded_layer(new_tensor, old_tensor)
                transferred.append(name)
            elif name == "action_net.weight":
                action_count = min(new_tensor.shape[0], old_tensor.shape[0])
                new_tensor[:action_count, :].copy_(old_tensor[:action_count, :])
                transferred.append(name)
            elif name == "action_net.bias":
                action_count = min(new_tensor.shape[0], old_tensor.shape[0])
                new_tensor[:action_count].copy_(old_tensor[:action_count])
                transferred.append(name)
            elif name == "log_std":
                action_count = min(new_tensor.shape[0], old_tensor.shape[0])
                new_tensor[:action_count].copy_(old_tensor[:action_count])
                transferred.append(name)

    model.policy.load_state_dict(new_state)
    return transferred


def action_index_map(control_mode):
    control_mode = str(control_mode).replace("_", "-")
    action_names = ["arm_0", "arm_1", "arm_2"]
    if control_mode in ("arm-wheels", "full"):
        action_names.extend(["wheel_left", "wheel_right"])
    if control_mode in ("arm-torso", "full"):
        action_names.append("torso")
    return {name: index for index, name in enumerate(action_names)}


def infer_control_mode_from_action_size(action_size):
    return {
        3: "arm",
        4: "arm-torso",
        5: "arm-wheels",
        6: "full",
    }.get(action_size)


def _copy_action_rows_by_name(new_tensor, old_tensor, new_control_mode, old_control_mode):
    new_actions = action_index_map(new_control_mode)
    old_actions = action_index_map(old_control_mode)
    copied = 0
    for action_name, old_index in old_actions.items():
        if action_name not in new_actions:
            continue
        new_index = new_actions[action_name]
        new_tensor[new_index].copy_(old_tensor[old_index])
        copied += 1
    return copied


def initialize_from_control_policy(model, policy_path):
    old_model = PPO.load(policy_path, device=model.device)
    old_action_size = old_model.action_space.shape[0]
    new_action_size = model.action_space.shape[0]
    old_control_mode = infer_control_mode_from_action_size(old_action_size)
    new_control_mode = infer_control_mode_from_action_size(new_action_size)
    if old_control_mode is None or new_control_mode is None:
        raise ValueError(
            f"Cannot infer control modes from action spaces "
            f"{old_model.action_space.shape} -> {model.action_space.shape}"
        )
    if old_model.observation_space.shape != model.observation_space.shape:
        raise ValueError(
            f"{policy_path} has observation space {old_model.observation_space.shape}, "
            f"expected {model.observation_space.shape}. Use --init-from-arm-policy "
            "or --init-from-wheel-policy for legacy observation spaces."
        )
    if old_action_size > new_action_size:
        raise ValueError(
            f"{policy_path} has action space {old_model.action_space.shape}, "
            f"which is wider than the new action space {model.action_space.shape}"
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
            elif name == "action_net.weight":
                _copy_action_rows_by_name(
                    new_tensor,
                    old_tensor,
                    new_control_mode,
                    old_control_mode,
                )
                transferred.append(name)
            elif name == "action_net.bias":
                _copy_action_rows_by_name(
                    new_tensor,
                    old_tensor,
                    new_control_mode,
                    old_control_mode,
                )
                transferred.append(name)
            elif name == "log_std":
                _copy_action_rows_by_name(
                    new_tensor,
                    old_tensor,
                    new_control_mode,
                    old_control_mode,
                )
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
    apply_curriculum_phase(args)
    init_args = [
        name
        for name, value in (
            ("--resume-from", args.resume_from),
            ("--init-from-arm-policy", args.init_from_arm_policy),
            ("--init-from-wheel-policy", args.init_from_wheel_policy),
            ("--init-from-control-policy", args.init_from_control_policy),
        )
        if value is not None
    ]
    if len(init_args) > 1:
        raise SystemExit(f"{' and '.join(init_args)} cannot be used together.")
    if args.tries_per_category < 1:
        raise SystemExit("--tries-per-category must be at least 1.")
    if args.total_tries is not None and args.total_tries < 1:
        raise SystemExit("--total-tries must be at least 1.")
    if args.target_categories is not None and (
        args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("--target-categories cannot be combined with target filters.")
    if args.target_mode != "categories" and (
        args.target_categories is not None
        or args.target_depths is not None
        or args.target_heights is not None
        or args.target_sides is not None
    ):
        raise SystemExit("Target category filters only work with --target-mode categories.")
    if args.target_mode == "categories" and args.total_timesteps is None and args.total_tries is None:
        args.total_tries = selected_category_count(args) * args.tries_per_category
        print(
            f"Using one balanced target pass: {args.tries_per_category} tries x "
            f"{selected_category_count(args)} categories = {args.total_tries} tries."
        )
    if args.curriculum_phase is not None:
        print(f"Using curriculum phase: {args.curriculum_phase}")
    print(
        "Training setup\n"
        f"  Control mode: {args.control_mode}\n"
        f"  Target motion: {'static' if target_is_static(args) else 'moving'}\n"
        f"  Target categories: {selected_category_count(args)} selected"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.tensorboard_log is not None:
        args.tensorboard_log.mkdir(parents=True, exist_ok=True)

    print(f"  Num Envs: {args.num_envs}")
    
    # Criar o ambiente de treino vetorizado
    if args.num_envs > 1:
        # Usa multiprocessing para N ambientes
        env = SubprocVecEnv([make_env(args, i) for i in range(args.num_envs)])
    else:
        # Fallback normal se num_envs == 1
        env = DummyVecEnv([make_env(args, 0)])
    
    # VecMonitor lida com o tracking de rewards e lengths para múltiplos ambientes
    env = VecMonitor(env)

    # Para a avaliação final, um único ambiente (Dummy) é geralmente preferível e suficiente
    eval_env = DummyVecEnv([make_env(args, 0)])
    eval_env = VecMonitor(eval_env)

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
    elif args.init_from_control_policy is not None:
        model = create_model(args, env)
        try:
            transferred = initialize_from_control_policy(model, args.init_from_control_policy)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"Created a new PPO model initialized from {args.init_from_control_policy}"
        )
        print(f"Transferred {len(transferred)} compatible policy tensors.")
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
        "--curriculum-phase",
        choices=tuple(CURRICULUM_PHASES),
        default=None,
        help=(
            "Apply defaults for one TODO curriculum phase. Explicit CLI arguments "
            "override the phase defaults."
        ),
    )
    parser.add_argument(
        "--control-mode",
        choices=CONTROL_MODES,
        default="arm-wheels",
        help=(
            "Which controls PPO can command: arm, arm-wheels, arm-torso, or full. "
            "Changing this changes the action space."
        ),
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
        help="Alias for --target-motion static.",
    )
    parser.add_argument(
        "--target-motion",
        choices=("moving", "static"),
        default="moving",
        help="Whether the opponent head moves during training. Default: moving",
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
        "--target-depths",
        type=parse_depth_list,
        default=None,
        help="Comma-separated depth buckets to train on: close,middle,far, or all.",
    )
    parser.add_argument(
        "--target-heights",
        type=parse_height_list,
        default=None,
        help="Comma-separated height buckets to train on: low,middle,top, or all.",
    )
    parser.add_argument(
        "--target-sides",
        type=parse_side_list,
        default=None,
        help="Comma-separated side buckets to train on: left,middle,right, or all.",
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
            "Start a new policy initialized from a 3-action arm-only PPO policy. "
            "This is transfer learning, not a normal resume."
        ),
    )
    parser.add_argument(
        "--init-from-wheel-policy",
        type=Path,
        default=None,
        help=(
            "Start a new policy initialized from a 5-action wheel PPO policy. "
            "This can also upgrade older checkpoints that did not observe punch range or facing. "
            "This is transfer learning, not a normal resume."
        ),
    )
    parser.add_argument(
        "--init-from-control-policy",
        type=Path,
        default=None,
        help=(
            "Start a new policy by copying compatible weights from a current-observation "
            "policy with fewer actions, such as arm -> arm-torso or arm-torso -> full."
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
    parser.add_argument(
        "--num-envs", 
        type=int, 
        default=4, # Podes ajustar o default consoante o número de cores do teu CPU
        help="Number of parallel environments to run. Default: 4",
    )
    parser.add_argument(
        "--num-layers", 
        type=int, default=2, 
        help="Number of hidden layers (depth) in the policy network.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
