import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

from duel_env import DuelPunchEnv


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DEFAULT_POLICY = MODELS_DIR / "duel_policy_ppo"


def run(args):
    model = PPO.load(args.policy)
    env = DuelPunchEnv(
        episode_steps=args.episode_steps,
        frame_skip=args.frame_skip,
        seed=args.seed,
        opponent_delay_range=(args.opponent_delay_min, args.opponent_delay_max),
        opponent_windup_steps=args.opponent_windup_steps,
        opponent_punch_steps=args.opponent_punch_steps,
        opponent_recover_steps=args.opponent_recover_steps,
    )
    obs, _ = env.reset(seed=args.seed)

    print(
        "Watching duel PPO policy\n"
        "  Fighter A (red) is controlled by PPO.\n"
        "  Fighter B (blue) uses the scripted opponent.\n"
        "  Close the viewer to stop.\n"
        f"  Playback slowdown: {args.slowdown:.2f}x.\n"
    )

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            viewer.sync()

            if terminated or truncated:
                if info["winner"] == "fighter_a":
                    print(
                        "FIGHTER A WINS "
                        f"(agent speed {info['agent_punch_speed']:.2f} m/s)."
                    )
                elif info["winner"] == "fighter_b":
                    print(
                        "FIGHTER B WINS "
                        f"(opponent speed {info['opponent_punch_speed']:.2f} m/s)."
                    )
                elif info["winner"] == "draw":
                    print("ROUND DRAW (simultaneous head contact).")
                else:
                    print(
                        "ROUND ENDED WITHOUT WINNER "
                        f"(best distances: A {info['best_agent_distance']:.3f} m, "
                        f"B {info['best_opponent_distance']:.3f} m)."
                    )
                time.sleep(0.7)
                obs, _ = env.reset()

            elapsed = time.time() - step_start
            frame_time = env.action_dt * args.slowdown
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)


def parse_args():
    parser = argparse.ArgumentParser(description="Replay a PPO duel policy.")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--episode-steps", type=int, default=140)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--opponent-delay-min", type=int, default=12)
    parser.add_argument("--opponent-delay-max", type=int, default=30)
    parser.add_argument("--opponent-windup-steps", type=int, default=14)
    parser.add_argument("--opponent-punch-steps", type=int, default=18)
    parser.add_argument("--opponent-recover-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--slowdown",
        type=float,
        default=1.0,
        help="Wall-clock slowdown factor for replay. 2.0 plays at half speed.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
