from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_duel.xml"

GUARD_POSE = np.array([0.109, -0.067, -0.7], dtype=np.float64)
OPPONENT_WINDUP_POSE = np.array([0.72, -0.62, -1.10], dtype=np.float64)
OPPONENT_PUNCH_POSE = np.array(
    [-0.34824837, 0.98941745, -1.74302259],
    dtype=np.float64,
)
JOINT_LOW = np.array([-1.4835, -1.4835, -1.7453], dtype=np.float64)
JOINT_HIGH = np.array([1.0472, 1.0472, 0.8727], dtype=np.float64)
JOINT_CENTER = 0.5 * (JOINT_LOW + JOINT_HIGH)
JOINT_HALF_RANGE = 0.5 * (JOINT_HIGH - JOINT_LOW)
HEAD_TARGET_RADIUS = 0.085
ARENA_SCALE = 0.75
MIN_PUNCH_SPEED = 1.0


def _name_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id == -1:
        raise RuntimeError(f"Could not find {object_type} named '{name}'")
    return object_id


def _norm(vector):
    return float(np.linalg.norm(vector))


def _unit(vector):
    length = _norm(vector)
    if length < 1e-8:
        return np.zeros_like(vector)
    return vector / length


def _distance_to_sphere(point, center, radius):
    return max(0.0, _norm(np.asarray(point) - np.asarray(center)) - radius)


def _move_toward(current, target, max_delta):
    delta = np.asarray(target, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    delta = np.clip(delta, -max_delta, max_delta)
    return np.asarray(current, dtype=np.float64) + delta


class DuelPunchEnv(gym.Env):
    """Single-agent duel environment with a scripted opponent.

    The PPO agent controls fighter A. Fighter B uses a built-in one-punch
    scripted routine. The first fighter to enter the opponent head target wins.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path=MODEL_PATH,
        episode_steps=140,
        frame_skip=2,
        seed=None,
        opponent_delay_range=(12, 30),
        opponent_windup_steps=14,
        opponent_punch_steps=18,
        opponent_recover_steps=12,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.episode_steps = episode_steps
        self.frame_skip = frame_skip
        self.rng = np.random.default_rng(seed)
        self.opponent_delay_range = opponent_delay_range
        self.opponent_windup_steps = opponent_windup_steps
        self.opponent_punch_steps = opponent_punch_steps
        self.opponent_recover_steps = opponent_recover_steps

        self.action_size = 3
        self.observation_size = 46
        self.action_dt = self.model.opt.timestep * self.frame_skip
        self.max_command_speed = np.array([3.0, 5.0, 6.0], dtype=np.float64)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.action_size,),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_size,),
            dtype=np.float32,
        )

        self.fighter_a = self._build_fighter_handles("fighter_a")
        self.fighter_b = self._build_fighter_handles("fighter_b")

        self.commanded_a = GUARD_POSE.copy()
        self.commanded_b = GUARD_POSE.copy()
        self.previous_a_hand = np.zeros(3, dtype=np.float64)
        self.previous_b_hand = np.zeros(3, dtype=np.float64)
        self.steps = 0
        self.best_a_distance = float("inf")
        self.best_b_distance = float("inf")
        self.opponent_delay_steps = 0

    def _build_fighter_handles(self, prefix):
        actuator_names = [
            f"{prefix}_shoulder_yaw_position",
            f"{prefix}_joint1_position",
            f"{prefix}_joint2_position",
        ]
        joint_names = [
            f"{prefix}_shoulder_yaw",
            f"{prefix}_joint1",
            f"{prefix}_joint2",
        ]
        actuator_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in actuator_names
            ],
            dtype=np.int32,
        )
        joint_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in joint_names
            ],
            dtype=np.int32,
        )
        qpos_adr = np.array(
            [self.model.jnt_qposadr[joint_id] for joint_id in joint_ids],
            dtype=np.int32,
        )
        qvel_adr = np.array(
            [self.model.jnt_dofadr[joint_id] for joint_id in joint_ids],
            dtype=np.int32,
        )
        hand_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_end_effector"
        )
        face_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_face_site"
        )
        return {
            "actuator_ids": actuator_ids,
            "qpos_adr": qpos_adr,
            "qvel_adr": qvel_adr,
            "hand_site_id": hand_site_id,
            "face_site_id": face_site_id,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        self.commanded_a = GUARD_POSE.copy()
        self.commanded_b = GUARD_POSE.copy()
        self._set_fighter_pose(self.fighter_a, self.commanded_a)
        self._set_fighter_pose(self.fighter_b, self.commanded_b)
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.opponent_delay_steps = int(
            self.rng.integers(
                self.opponent_delay_range[0],
                self.opponent_delay_range[1] + 1,
            )
        )
        self.previous_a_hand = self.a_hand_pos.copy()
        self.previous_b_hand = self.b_hand_pos.copy()
        self.best_a_distance = self.distance_a_to_b_face
        self.best_b_distance = self.distance_b_to_a_face
        return self.observation, self._info(
            winner="none",
            agent_hit=False,
            opponent_hit=False,
            agent_punch_speed=0.0,
            opponent_punch_speed=0.0,
        )

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        start_a_hand = self.a_hand_pos.copy()
        start_b_hand = self.b_hand_pos.copy()
        prev_a_distance = self.distance_a_to_b_face
        prev_b_distance = self.distance_b_to_a_face

        self.commanded_a += action * self.max_command_speed * self.action_dt
        self.commanded_a = np.clip(self.commanded_a, JOINT_LOW, JOINT_HIGH)
        self.commanded_b = self._scripted_opponent_command()

        self.data.ctrl[self.fighter_a["actuator_ids"]] = self.commanded_a
        self.data.ctrl[self.fighter_b["actuator_ids"]] = self.commanded_b

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.steps += 1

        end_a_hand = self.a_hand_pos.copy()
        end_b_hand = self.b_hand_pos.copy()
        a_to_b = self.b_face_pos - start_a_hand
        b_to_a = self.a_face_pos - start_b_hand
        a_velocity = (end_a_hand - start_a_hand) / self.action_dt
        b_velocity = (end_b_hand - start_b_hand) / self.action_dt
        agent_punch_speed = max(float(np.dot(a_velocity, _unit(a_to_b))), 0.0)
        opponent_punch_speed = max(float(np.dot(b_velocity, _unit(b_to_a))), 0.0)

        agent_distance = self.distance_a_to_b_face
        opponent_distance = self.distance_b_to_a_face
        agent_progress = prev_a_distance - agent_distance
        opponent_progress = prev_b_distance - opponent_distance

        agent_hit = agent_distance <= 1e-6
        opponent_hit = opponent_distance <= 1e-6
        draw = agent_hit and opponent_hit

        terminated = agent_hit or opponent_hit
        truncated = self.steps >= self.episode_steps

        reward = 0.0
        reward += 12.0 * agent_progress
        reward -= 10.0 * opponent_progress
        reward -= 1.1 * agent_distance
        reward += 0.9 * opponent_distance
        reward += 0.20 * agent_punch_speed
        reward -= 0.18 * opponent_punch_speed
        reward -= 0.015 * float(np.dot(action, action))
        reward -= 0.001 * float(
            np.dot(self.data.qvel[self.fighter_a["qvel_adr"]], self.data.qvel[self.fighter_a["qvel_adr"]])
        )

        winner = "none"
        if draw:
            reward += 0.0
            winner = "draw"
        elif agent_hit:
            reward += 60.0
            if agent_punch_speed < MIN_PUNCH_SPEED:
                reward -= 8.0
            winner = "fighter_a"
        elif opponent_hit:
            reward -= 60.0
            winner = "fighter_b"

        self.best_a_distance = min(self.best_a_distance, agent_distance)
        self.best_b_distance = min(self.best_b_distance, opponent_distance)
        self.previous_a_hand = end_a_hand
        self.previous_b_hand = end_b_hand

        info = self._info(
            winner=winner,
            agent_hit=agent_hit,
            opponent_hit=opponent_hit,
            agent_punch_speed=agent_punch_speed,
            opponent_punch_speed=opponent_punch_speed,
        )
        return self.observation, reward, terminated, truncated, info

    def _set_fighter_pose(self, fighter, pose):
        self.data.qpos[fighter["qpos_adr"]] = pose
        self.data.ctrl[fighter["actuator_ids"]] = pose

    def _scripted_opponent_command(self):
        max_delta = self.max_command_speed * self.action_dt
        if self.steps < self.opponent_delay_steps:
            target_pose = GUARD_POSE
        else:
            phase_step = self.steps - self.opponent_delay_steps
            if phase_step < self.opponent_windup_steps:
                target_pose = OPPONENT_WINDUP_POSE
            elif phase_step < self.opponent_windup_steps + self.opponent_punch_steps:
                target_pose = OPPONENT_PUNCH_POSE
            elif phase_step < (
                self.opponent_windup_steps
                + self.opponent_punch_steps
                + self.opponent_recover_steps
            ):
                target_pose = GUARD_POSE
            else:
                target_pose = GUARD_POSE
        updated = _move_toward(self.commanded_b, target_pose, max_delta)
        return np.clip(updated, JOINT_LOW, JOINT_HIGH)

    @property
    def a_face_pos(self):
        return self.data.site_xpos[self.fighter_a["face_site_id"]].copy()

    @property
    def b_face_pos(self):
        return self.data.site_xpos[self.fighter_b["face_site_id"]].copy()

    @property
    def a_hand_pos(self):
        return self.data.site_xpos[self.fighter_a["hand_site_id"]].copy()

    @property
    def b_hand_pos(self):
        return self.data.site_xpos[self.fighter_b["hand_site_id"]].copy()

    @property
    def distance_a_to_b_face(self):
        return _distance_to_sphere(self.a_hand_pos, self.b_face_pos, HEAD_TARGET_RADIUS)

    @property
    def distance_b_to_a_face(self):
        return _distance_to_sphere(self.b_hand_pos, self.a_face_pos, HEAD_TARGET_RADIUS)

    @property
    def observation(self):
        a_qpos = self.data.qpos[self.fighter_a["qpos_adr"]]
        b_qpos = self.data.qpos[self.fighter_b["qpos_adr"]]
        a_qvel = self.data.qvel[self.fighter_a["qvel_adr"]]
        b_qvel = self.data.qvel[self.fighter_b["qvel_adr"]]
        a_qpos_norm = (a_qpos - JOINT_CENTER) / JOINT_HALF_RANGE
        b_qpos_norm = (b_qpos - JOINT_CENTER) / JOINT_HALF_RANGE
        a_cmd_norm = (self.commanded_a - JOINT_CENTER) / JOINT_HALF_RANGE
        b_cmd_norm = (self.commanded_b - JOINT_CENTER) / JOINT_HALF_RANGE
        a_hand_vel = (self.a_hand_pos - self.previous_a_hand) / max(self.action_dt, 1e-8)
        b_hand_vel = (self.b_hand_pos - self.previous_b_hand) / max(self.action_dt, 1e-8)

        return np.concatenate(
            [
                a_qpos_norm,
                0.15 * a_qvel,
                a_cmd_norm,
                b_qpos_norm,
                0.15 * b_qvel,
                b_cmd_norm,
                self.a_face_pos / ARENA_SCALE,
                self.b_face_pos / ARENA_SCALE,
                self.a_hand_pos / ARENA_SCALE,
                self.b_hand_pos / ARENA_SCALE,
                (self.b_face_pos - self.a_hand_pos) / ARENA_SCALE,
                (self.a_face_pos - self.b_hand_pos) / ARENA_SCALE,
                0.20 * a_hand_vel,
                0.20 * b_hand_vel,
                np.array(
                    [
                        self.distance_a_to_b_face / ARENA_SCALE,
                        self.distance_b_to_a_face / ARENA_SCALE,
                        self.steps / self.episode_steps,
                        self.opponent_delay_steps / self.episode_steps,
                    ],
                    dtype=np.float64,
                ),
            ]
        ).astype(np.float32)

    def _info(
        self,
        winner,
        agent_hit,
        opponent_hit,
        agent_punch_speed,
        opponent_punch_speed,
    ):
        return {
            "winner": winner,
            "agent_hit": agent_hit,
            "opponent_hit": opponent_hit,
            "agent_punch_speed": agent_punch_speed,
            "opponent_punch_speed": opponent_punch_speed,
            "agent_distance": self.distance_a_to_b_face,
            "opponent_distance": self.distance_b_to_a_face,
            "best_agent_distance": self.best_a_distance,
            "best_opponent_distance": self.best_b_distance,
        }
