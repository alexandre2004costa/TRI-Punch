"""Render a policy to an MP4 offscreen (no viewer window needed).

Used to produce the clips in docs/media/. Requires `ffmpeg` on PATH.

    # Continuous sparring with the best single-agent policy
    python scripts/render_media.py sparring --output sparring.mp4

    # Two self-play generations fighting without resets
    python scripts/render_media.py duel --policy models/gen_116.zip \
        --opp-policy models/gen_25.zip --output duel.mp4

    # Same duel as separate matches (reset after every hit), at 1/3 speed
    python scripts/render_media.py duel --matches --slowdown 3 --output matches.mp4
"""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRAME_SKIP = 2
CONTROL_MODE = "arm-wheels"
MATCH_STEPS = 35
MATCH_PAUSE_FRAMES = 12


class VideoRecorder:
    """Pipe rendered frames to ffmpeg, following the action with a smoothed camera."""

    def __init__(self, env, args):
        self.env = env
        self.width, self.height = args.width, args.height
        self.max_frames = int(round(args.seconds / (env.action_dt * args.slowdown)))
        self.frames = 0
        self.renderer = mujoco.Renderer(env.model, self.height, self.width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = args.distance
        self.camera.azimuth = args.azimuth
        self.camera.elevation = args.elevation
        self.camera.lookat[:] = self._focus()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", f"{1.0 / (env.action_dt * args.slowdown):.4f}", "-i", "-",
                "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(args.output),
            ],
            stdin=subprocess.PIPE,
        )

    @property
    def done(self):
        return self.frames >= self.max_frames

    def _focus(self):
        focus = np.array(self.env.torso_pos, dtype=np.float64)
        if getattr(self.env, "multi_agent", False):
            focus[:2] = (focus[:2] + self.env.target_pos[:2]) / 2.0
        focus[2] -= 0.30  # frame the wheeled base as well as the head
        return focus

    def capture(self):
        if self.done:
            return
        self.camera.lookat[:] += 0.08 * (self._focus() - self.camera.lookat)
        self.renderer.update_scene(self.env.data, self.camera)
        self.ffmpeg.stdin.write(self.renderer.render().tobytes())
        self.frames += 1

    def close(self):
        self.ffmpeg.stdin.close()
        code = self.ffmpeg.wait()
        self.renderer.close()
        if code:
            raise SystemExit(f"ffmpeg failed with exit code {code}")


class RecoveryRecorder:
    """Viewer stand-in for play_hit_recovery(), which syncs once per physics step."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.syncs = 0

    def sync(self):
        self.syncs += 1
        if self.syncs % FRAME_SKIP == 0:
            self.recorder.capture()


def render_sparring(args):
    from continuous_punch_env import PunchArmEnv
    from watch_punch_policy_continuous import play_hit_recovery

    policy = args.policy or ROOT / "best_models/continuous_v5_51040000_steps.zip"
    env = PunchArmEnv(
        episode_steps=600,
        frame_skip=FRAME_SKIP,
        target_speed_factor=1.0,
        target_mode="random",
        control_mode=CONTROL_MODE,
        seed=args.seed,
        continuous_play=True,
        post_hit_recovery_steps=25,
        target_timeout_steps=150,
    )
    model = PPO.load(policy, device="cpu")
    obs, _ = env.reset(seed=args.seed)
    recorder = VideoRecorder(env, args)
    hits = 0
    while not recorder.done:
        before = env.model.body_pos[env.target_body_id, :3].copy()
        action, _ = model.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        if not info.get("hit"):
            recorder.capture()
            continue
        # Same sequence as the viewer script: knock the old target away, then
        # show the new one the environment has already placed.
        hits += 1
        after = env.model.body_pos[env.target_body_id, :3].copy()
        play_hit_recovery(env, RecoveryRecorder(recorder), before, info["impact_speed"], 0.5, 0.0)
        env.model.body_pos[env.target_body_id, :3] = after
        mujoco.mj_forward(env.model, env.data)
        obs = env.observation
    recorder.close()
    return f"{hits} hits"


def render_duel(args):
    from punch_env import PunchArmEnv
    from spawn_jitter import apply_spawn_jitter

    env = PunchArmEnv(
        episode_steps=MATCH_STEPS if args.matches else 10**9,
        frame_skip=FRAME_SKIP,
        control_mode=CONTROL_MODE,
        seed=args.seed,
        defense_mode=True,
        multi_agent=True,
        opp_model_path=str(args.opp_policy),
    )
    model = PPO.load(args.policy or ROOT / "models/gen_116.zip", device="cpu")
    rng = np.random.default_rng(args.seed)

    def restart(**kwargs):
        env.reset(**kwargs)
        apply_spawn_jitter(env, rng, 0.05, 15.0)
        return env.observation

    obs = restart(seed=args.seed)
    recorder = VideoRecorder(env, args)
    outcomes = {"hit": 0, "body": 0, "timeout": 0}
    touching = False
    while not recorder.done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        recorder.capture()
        if terminated and not touching:
            outcomes["body" if info["body_damaged"] else "hit"] += 1
        elif truncated:
            outcomes["timeout"] += 1
        touching = terminated
        if args.matches and (terminated or truncated):
            for _ in range(MATCH_PAUSE_FRAMES):
                recorder.capture()
            obs = restart()
            touching = False
    recorder.close()
    return str(outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=("sparring", "duel"))
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--opp-policy", type=Path, default=ROOT / "models/gen_25.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=15.0, help="Length of the output video.")
    parser.add_argument("--slowdown", type=float, default=1.0)
    parser.add_argument("--matches", action="store_true", help="Duel only: reset after every hit or timeout.")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--distance", type=float, default=3.0)
    parser.add_argument("--azimuth", type=float, default=120.0)
    parser.add_argument("--elevation", type=float, default=-22.0)
    args = parser.parse_args()
    summary = render_sparring(args) if args.scene == "sparring" else render_duel(args)
    print(f"{args.output}: {summary}")


if __name__ == "__main__":
    main()
