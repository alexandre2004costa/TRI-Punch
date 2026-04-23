import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from duel_env import DuelPunchEnv


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_OUTPUT = MODELS_DIR / "duel_policy_ppo"


def build_env(args):
    env = DuelPunchEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        seed=args.seed,
        opponent_delay_range=(args.opponent_delay_min, args.opponent_delay_max),
        opponent_windup_steps=args.opponent_windup_steps,
        opponent_punch_steps=args.opponent_punch_steps,
        opponent_recover_steps=args.opponent_recover_steps,
    )
    return Monitor(env)


def train(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.tensorboard_log is not None:
        args.tensorboard_log.mkdir(parents=True, exist_ok=True)

    env = build_env(args)
    eval_env = build_env(args)

    model = PPO(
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
        policy_kwargs={"net_arch": [args.hidden_size, args.hidden_size]},
        verbose=1,
        seed=args.seed,
        tensorboard_log=str(args.tensorboard_log) if args.tensorboard_log else None,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(args.output.parent),
        name_prefix=args.output.name,
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        progress_bar=True,
        callback=checkpoint_callback,
    )
    model.save(args.output)

    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )

    print(
        "Duel training complete\n"
        f"  Saved PPO policy to {args.output}.zip\n"
        f"  Mean eval reward over {args.eval_episodes} episodes: {mean_reward:.2f}\n"
        f"  Eval reward std: {std_reward:.2f}"
    )

    env.close()
    eval_env.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a PPO fighter in the two-humanoid duel environment."
    )
    parser.add_argument("--total-timesteps", type=int, default=300_000)
    parser.add_argument("--episode-steps", type=int, default=140)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--opponent-delay-min", type=int, default=12)
    parser.add_argument("--opponent-delay-max", type=int, default=30)
    parser.add_argument("--opponent-windup-steps", type=int, default=14)
    parser.add_argument("--opponent-punch-steps", type=int, default=18)
    parser.add_argument("--opponent-recover-steps", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=96)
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
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tensorboard-log",
        type=Path,
        default=None,
        help="Optional directory for TensorBoard logs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
