import argparse
from pathlib import Path

import numpy as np

from punch_env import PunchArmEnv


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "punch_policy.npz"


class MLPPolicy:
    def __init__(self, obs_size, hidden_size=24, action_size=3):
        self.obs_size = obs_size
        self.hidden_size = hidden_size
        self.action_size = action_size
        self.param_size = (
            obs_size * hidden_size
            + hidden_size
            + hidden_size * action_size
            + action_size
        )

    def unpack(self, params):
        cursor = 0
        w1_size = self.obs_size * self.hidden_size
        w1 = params[cursor : cursor + w1_size].reshape(
            self.obs_size, self.hidden_size
        )
        cursor += w1_size

        b1 = params[cursor : cursor + self.hidden_size]
        cursor += self.hidden_size

        w2_size = self.hidden_size * self.action_size
        w2 = params[cursor : cursor + w2_size].reshape(
            self.hidden_size, self.action_size
        )
        cursor += w2_size

        b2 = params[cursor : cursor + self.action_size]
        return w1, b1, w2, b2

    def act(self, params, obs):
        w1, b1, w2, b2 = self.unpack(params)
        hidden = np.tanh(obs @ w1 + b1)
        return np.tanh(hidden @ w2 + b2)


def evaluate(policy, params, env, episode_seeds):
    total_reward = 0.0
    hits = 0
    impact_speeds = []
    best_distances = []

    for seed in episode_seeds:
        obs = env.reset(seed=int(seed))
        episode_reward = 0.0
        last_info = {}

        while True:
            action = policy.act(params, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            last_info = info
            if terminated or truncated:
                break

        total_reward += episode_reward
        hits += int(last_info.get("hit", False))
        impact_speeds.append(last_info.get("impact_speed", 0.0))
        best_distances.append(last_info.get("best_distance", 1.0))

    episode_count = len(episode_seeds)
    return {
        "score": total_reward / episode_count,
        "hit_rate": hits / episode_count,
        "impact_speed": float(np.mean(impact_speeds)),
        "best_distance": float(np.mean(best_distances)),
    }


def train(args):
    rng = np.random.default_rng(args.seed)
    env = PunchArmEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        randomize_target=True,
        seed=args.seed,
    )
    policy = MLPPolicy(env.observation_size, args.hidden_size, env.action_size)

    mean = np.zeros(policy.param_size, dtype=np.float64)
    std = np.full(policy.param_size, args.initial_std, dtype=np.float64)

    best_params = mean.copy()
    best_stats = {
        "score": -float("inf"),
        "hit_rate": 0.0,
        "impact_speed": 0.0,
        "best_distance": 1.0,
    }

    elite_count = max(1, int(args.population * args.elite_fraction))

    for generation in range(1, args.generations + 1):
        episode_seeds = rng.integers(
            0, 2**31 - 1, size=args.episodes_per_candidate
        )
        samples = mean + std * rng.standard_normal(
            (args.population, policy.param_size)
        )

        stats = []
        for params in samples:
            stats.append(evaluate(policy, params, env, episode_seeds))

        scores = np.array([item["score"] for item in stats])
        elite_indices = np.argsort(scores)[-elite_count:]
        elites = samples[elite_indices]

        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), args.min_std)

        generation_best_index = int(np.argmax(scores))
        generation_best_stats = stats[generation_best_index]
        if generation_best_stats["score"] > best_stats["score"]:
            best_stats = generation_best_stats
            best_params = samples[generation_best_index].copy()
            save_policy(args.output, policy, best_params, best_stats, generation)

        print(
            f"gen={generation:03d} "
            f"score={generation_best_stats['score']:8.2f} "
            f"best={best_stats['score']:8.2f} "
            f"hit={generation_best_stats['hit_rate']:.2f} "
            f"speed={generation_best_stats['impact_speed']:.2f} "
            f"dist={generation_best_stats['best_distance']:.3f}"
        )

    save_policy(args.output, policy, best_params, best_stats, args.generations)
    print(f"Saved best policy to {args.output}")


def save_policy(path, policy, params, stats, generation):
    np.savez(
        path,
        params=params,
        obs_size=policy.obs_size,
        hidden_size=policy.hidden_size,
        action_size=policy.action_size,
        generation=generation,
        score=stats["score"],
        hit_rate=stats["hit_rate"],
        impact_speed=stats["impact_speed"],
        best_distance=stats["best_distance"],
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a MuJoCo arm policy to punch a target."
    )
    parser.add_argument("--generations", type=int, default=80)
    parser.add_argument("--population", type=int, default=36)
    parser.add_argument("--elite-fraction", type=float, default=0.2)
    parser.add_argument("--episodes-per-candidate", type=int, default=3)
    parser.add_argument("--episode-steps", type=int, default=180)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=24)
    parser.add_argument("--initial-std", type=float, default=0.45)
    parser.add_argument("--min-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
