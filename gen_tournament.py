"""Round-robin tournament between the self-play `models/gen_*.zip` checkpoints.

Each pairing plays out as several one-on-one matches in the multi-agent duel
scene (`humanoid_punch_multi.xml`): one model is the actively-controlled
"hero" (the side whose punches/body-hits the engine can detect), the other is
the frozen "ghost" opponent loaded internally by `PunchArmEnv`. Every match
starts from a slightly randomized spawn position/orientation so repeated
matches between the same pair don't always play out identically. Roles are
swapped across rounds so every model gets evaluated as both hero and ghost
against every other model.

Win condition per match:
  - hero lands a clean punch (`info["hit"]`)        -> hero wins
  - hero's body gets hit instead (`info["body_damaged"]`) -> ghost wins
  - neither happens before the episode step limit    -> draw
"""

import argparse
import json
import re
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from punch_env import PunchArmEnv
from spawn_jitter import apply_spawn_jitter


class TournamentInterrupted(Exception):
    """Raised when the user closes the viewer mid-tournament."""


class PauseState:
    def __init__(self):
        self.paused = False

    def toggle(self):
        self.paused = not self.paused
        print("Paused (press SPACE to resume)." if self.paused else "Resumed.")


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
CONTROL_MODE = "arm-wheels"
FRAME_SKIP = 2
GEN_NUMBER_RE = re.compile(r"gen_(\d+)\.zip$")
SPACE_KEYCODE = 32


def discover_gen_models(models_dir, pattern):
    paths = list(Path(models_dir).glob(pattern))
    if not paths:
        raise SystemExit(f"No models matching {models_dir}/{pattern}")

    def sort_key(path):
        match = GEN_NUMBER_RE.search(path.name)
        return int(match.group(1)) if match else path.name

    return sorted(paths, key=sort_key)


def play_match(env, hero_model, deterministic, viewer=None, slowdown=1.0, pause_state=None):
    obs = env.observation
    while True:
        if viewer is not None:
            if not viewer.is_running():
                raise TournamentInterrupted
            while pause_state is not None and pause_state.paused:
                if not viewer.is_running():
                    raise TournamentInterrupted
                viewer.sync()
                time.sleep(0.05)

        step_start = time.time()
        action, _ = hero_model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action)

        if viewer is not None:
            viewer.sync()
            elapsed = time.time() - step_start
            frame_time = env.action_dt * slowdown
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)

        if info.get("body_damaged"):
            return "ghost", info
        if terminated and info.get("hit"):
            return "hero", info
        if truncated:
            return "draw", info


def format_outcome(hero_name, ghost_name, result, info):
    if result == "hero":
        speed = info.get("impact_speed", 0.0) if info else 0.0
        force = info.get("contact_force", 0.0) if info else 0.0
        return f"{hero_name} WINS  (clean hit, {speed:.2f} m/s, {force:.0f} N)"
    if result == "ghost":
        return f"{ghost_name} WINS  (caught {hero_name} on the body)"
    return "DRAW  (no clean hit before the time limit)"


def format_score(name, s):
    return f"{name} [{s['wins']}W-{s['losses']}L-{s['draws']}D]"


def run_tournament(args):
    model_paths = discover_gen_models(args.models_dir, args.pattern)
    if len(model_paths) < 2:
        raise SystemExit("Need at least two gen_*.zip models to run a tournament.")

    total_matches = len(model_paths) * (len(model_paths) - 1) * args.rounds

    print(f"Found {len(model_paths)} generation models: {', '.join(p.name for p in model_paths)}")
    print(
        f"Rounds per direction: {args.rounds} (total games per pair: {2 * args.rounds}); "
        f"total matches: {total_matches}; "
        f"spawn jitter: +/-{args.position_jitter:.3f} m, +/-{args.yaw_jitter_deg:.1f} deg"
    )
    print(
        "Note: in each match the first-named model is the one whose punches/body-hits "
        "the engine tracks this round; the second is the frozen sparring partner. Roles "
        "swap across rounds so every model gets evaluated both ways.\n"
    )

    model_cache = {path: PPO.load(str(path), device="cpu") for path in model_paths}

    stats = {path: {"wins": 0, "losses": 0, "draws": 0} for path in model_paths}
    records = []
    match_counter = 0

    # One persistent env for the whole tournament: the "ghost" opponent is
    # swapped between pairings by reassigning `opponent_policy` directly,
    # instead of rebuilding the MuJoCo model/viewer for every matchup.
    env = PunchArmEnv(
        multi_agent=True,
        defense_mode=args.defense_mode,
        episode_steps=args.episode_steps,
        frame_skip=FRAME_SKIP,
        control_mode=CONTROL_MODE,
        seed=args.seed,
        opp_model_path=str(model_paths[0]),
    )

    pause_state = PauseState()
    viewer = None
    if args.render:
        def key_callback(keycode):
            if keycode == SPACE_KEYCODE:
                pause_state.toggle()

        viewer = mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_callback)
        print(
            "Rendering enabled. Press SPACE to pause/resume, close the viewer "
            "window to stop the tournament early.\n"
        )

    try:
        for ghost_path in model_paths:
            env.opponent_policy = model_cache[ghost_path]

            for hero_path in model_paths:
                if hero_path == ghost_path:
                    continue
                hero_model = model_cache[hero_path]

                for round_idx in range(args.rounds):
                    match_counter += 1
                    match_seed = args.seed + match_counter

                    if viewer is not None:
                        print(f"Match {match_counter}/{total_matches}: {hero_path.name} vs {ghost_path.name} ...")

                    env.reset(seed=match_seed)
                    jitter_rng = np.random.default_rng(match_seed + 1)
                    apply_spawn_jitter(env, jitter_rng, args.position_jitter, args.yaw_jitter_deg)

                    result, info = play_match(
                        env,
                        hero_model,
                        deterministic=not args.stochastic,
                        viewer=viewer,
                        slowdown=args.slowdown,
                        pause_state=pause_state,
                    )

                    if result == "hero":
                        stats[hero_path]["wins"] += 1
                        stats[ghost_path]["losses"] += 1
                    elif result == "ghost":
                        stats[hero_path]["losses"] += 1
                        stats[ghost_path]["wins"] += 1
                    else:
                        stats[hero_path]["draws"] += 1
                        stats[ghost_path]["draws"] += 1

                    records.append(
                        {
                            "hero": hero_path.name,
                            "ghost": ghost_path.name,
                            "round": round_idx,
                            "seed": match_seed,
                            "result": result,
                            "impact_speed": info.get("impact_speed") if info else None,
                            "contact_force": info.get("contact_force") if info else None,
                        }
                    )

                    outcome_text = format_outcome(hero_path.name, ghost_path.name, result, info)
                    score_text = (
                        f"{format_score(hero_path.name, stats[hero_path])}  "
                        f"{format_score(ghost_path.name, stats[ghost_path])}"
                    )

                    if viewer is not None:
                        print(f"  -> {outcome_text}")
                        print(f"     Score so far: {score_text}")
                        time.sleep(args.match_pause)
                    elif args.verbose:
                        print(
                            f"Match {match_counter}/{total_matches}: {hero_path.name} vs {ghost_path.name} "
                            f"-> {outcome_text}  |  {score_text}"
                        )
    except TournamentInterrupted:
        print(f"\nViewer closed; stopping early after {match_counter} matches.")
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    standings = print_standings(stats, model_paths)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"standings": standings, "matches": records}, indent=2)
        )
        print(f"\nSaved full results to {args.output}")


def print_standings(stats, model_paths):
    rows = []
    for path in model_paths:
        s = stats[path]
        total = s["wins"] + s["losses"] + s["draws"]
        win_rate = s["wins"] / total if total else 0.0
        rows.append(
            {
                "model": path.name,
                "wins": s["wins"],
                "losses": s["losses"],
                "draws": s["draws"],
                "played": total,
                "win_rate": win_rate,
            }
        )
    rows.sort(key=lambda r: (-r["wins"], -r["win_rate"], r["losses"]))

    print("=== Tournament standings ===")
    print(f"{'Rank':<5}{'Model':<16}{'W':>4}{'L':>4}{'D':>4}{'Played':>8}{'WinRate':>9}")
    for rank, row in enumerate(rows, start=1):
        print(
            f"{rank:<5}{row['model']:<16}{row['wins']:>4}{row['losses']:>4}{row['draws']:>4}"
            f"{row['played']:>8}{row['win_rate'] * 100:>8.1f}%"
        )

    if rows:
        best = rows[0]
        print(
            f"\nBest model: {best['model']} — {best['wins']} wins out of {best['played']} matches "
            f"({best['win_rate'] * 100:.1f}% win rate)"
        )

    return rows


def build_parser():
    parser = argparse.ArgumentParser(
        description="Round-robin tournament between gen_*.zip self-play checkpoints."
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--pattern", type=str, default="gen_*.zip")
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Matches to play with each model as hero against each other model. "
        "Total games per pair = 2 x rounds. Default: 2",
    )
    parser.add_argument("--episode-steps", type=int, default=35)
    parser.add_argument(
        "--defense-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the body-damage loss condition (matches self-play training conditions). Default: on",
    )
    parser.add_argument(
        "--position-jitter",
        type=float,
        default=0.05,
        help="Max +/- meters to randomize each robot's starting x/y spawn position per match. Default: 0.05",
    )
    parser.add_argument(
        "--yaw-jitter-deg",
        type=float,
        default=15.0,
        help="Max +/- degrees to randomize each robot's starting yaw per match. Default: 15.0",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions stochastically instead of taking the deterministic mean.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print one line per match.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save full match records and standings as JSON.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Open the MuJoCo viewer and play out every match visually instead of headless. "
        "Close the viewer window to stop the tournament early and still get standings "
        "for matches played so far.",
    )
    parser.add_argument(
        "--slowdown",
        type=float,
        default=1.0,
        help="Wall-clock slowdown factor for --render playback. 2.0 plays at half speed. Default: 1.0",
    )
    parser.add_argument(
        "--match-pause",
        type=float,
        default=1.0,
        help="Seconds to pause after each match when --render is set, so you can see the result. Default: 1.0",
    )
    return parser


if __name__ == "__main__":
    run_tournament(build_parser().parse_args())
