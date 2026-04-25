from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_punch.xml"

LOW_GUARD_POSE = np.array([0.109, -0.067, -0.7], dtype=np.float64)
JOINT_LOW = np.array([-1.4835, -1.4835, -1.7453], dtype=np.float64)
JOINT_HIGH = np.array([1.0472, 1.0472, 0.8727], dtype=np.float64)
JOINT_CENTER = 0.5 * (JOINT_LOW + JOINT_HIGH)
JOINT_HALF_RANGE = 0.5 * (JOINT_HIGH - JOINT_LOW)

MAX_REACH = 0.76
FACE_TARGET_RADIUS = 0.085
MIN_PUNCH_SPEED = 1.0
MAX_FORCE_REWARD = 600.0
REDIRECT_GRACE_STEPS = 2
REDIRECT_MIN_SPEED = 0.25
REDIRECT_ALIGNMENT_COS = 0.25
REVERSE_PROGRESS_TOLERANCE = -0.004
STANDARD_TARGET_X_RANGE = (0.38, 0.52)
STANDARD_TARGET_Y_RANGE = (-0.18, 0.18)
STANDARD_TARGET_Z_RANGE = (0.14, 0.30)
CHALLENGE_TARGET_PROBABILITY = 0.45
CHALLENGE_TARGET_X_RANGE = (0.34, 0.56)
CHALLENGE_TARGET_Y_RANGE = (-0.28, 0.28)
CHALLENGE_SIDE_Y_RANGES = ((-0.34, -0.18), (0.18, 0.30))
CHALLENGE_LOW_Z_RANGE = (0.05, 0.14)
CHALLENGE_HIGH_Z_RANGE = (0.30, 0.42)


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
    center_distance = _norm(np.asarray(point, dtype=np.float64) - np.asarray(center, dtype=np.float64))
    return max(0.0, center_distance - radius)


def _sample_range(rng, bounds):
    return float(rng.uniform(bounds[0], bounds[1]))


class PunchArmEnv(gym.Env):
    """Small MuJoCo RL environment for learning a fast arm punch.

    Action:
        Three values in [-1, 1]. They change the commanded positions of:
        shoulder yaw, shoulder pitch, and elbow bend.

    Reward:
        Dense distance/progress terms, a small wind-up reward for moving away
        from the opponent face early, and a large hit bonus scaled by impact
        velocity. Episodes are structured as a short setup phase followed by
        one committed punch window.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path=MODEL_PATH,
        episode_steps=180,
        frame_skip=2,
        randomize_target=True,
        seed=None,
        strike_deadline_steps=70,
        strike_window_steps=28,
        strike_commit_speed=0.75,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.episode_steps = episode_steps
        self.frame_skip = frame_skip
        self.randomize_target = randomize_target
        self.rng = np.random.default_rng(seed)
        self.strike_deadline_steps = strike_deadline_steps
        self.strike_window_steps = strike_window_steps
        self.strike_commit_speed = strike_commit_speed

        self.action_size = 3
        self.observation_size = 25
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

        self.actuator_ids = np.array(
            [
                _name_id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    "shoulder_yaw_position",
                ),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint1_position"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint2_position"),
            ],
            dtype=np.int32,
        )
        self.joint_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_yaw"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint2"),
            ],
            dtype=np.int32,
        )
        self.qpos_adr = np.array(
            [self.model.jnt_qposadr[joint_id] for joint_id in self.joint_ids],
            dtype=np.int32,
        )
        self.qvel_adr = np.array(
            [self.model.jnt_dofadr[joint_id] for joint_id in self.joint_ids],
            dtype=np.int32,
        )
        self.end_effector_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector"
        )
        self.target_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site"
        )
        self.target_body_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "target"
        )
        self.punch_hand_geom_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "punch_hand_geom"
        )
        self.target_contact_geom_ids = {
            _name_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "opponent_head_geom")
        }

        self.commanded = LOW_GUARD_POSE.copy()
        self.previous_end_effector_pos = np.zeros(3, dtype=np.float64)
        self.steps = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.best_distance = float("inf")
        self.strike_committed = False
        self.strike_steps = 0
        self.strike_direction = np.zeros(3, dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        target = options.get("target")

        mujoco.mj_resetData(self.model, self.data)
        self.commanded = LOW_GUARD_POSE.copy()
        self.data.qpos[self.qpos_adr] = LOW_GUARD_POSE
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.actuator_ids] = self.commanded

        if target is None:
            target = self._sample_target() if self.randomize_target else None
        if target is not None:
            self.model.body_pos[self.target_body_id, :3] = self._clamp_target(target)

        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.previous_end_effector_pos = self.end_effector_pos.copy()
        self.best_distance = self.distance_to_target
        self.strike_committed = False
        self.strike_steps = 0
        self.strike_direction = np.zeros(3, dtype=np.float64)
        return self.observation, self._info(
            distance=self.best_distance,
            hit=False,
            punch_speed=0.0,
            contact_force=0.0,
            windup_speed=self.max_windup_speed,
            throw_redirected=False,
        )

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        start_pos = self.end_effector_pos.copy()
        target_pos = self.target_pos.copy()
        direction_to_target = _unit(target_pos - start_pos)
        previous_distance = self.distance_to_face(start_pos)

        self.commanded += action * self.max_command_speed * self.action_dt
        self.commanded = np.clip(self.commanded, JOINT_LOW, JOINT_HIGH)
        self.data.ctrl[self.actuator_ids] = self.commanded

        contact_hit = False
        contact_force = 0.0
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            step_contact_hit, step_contact_force = self._target_contact()
            contact_hit = contact_hit or step_contact_hit
            contact_force = max(contact_force, step_contact_force)

        self.steps += 1

        end_pos = self.end_effector_pos.copy()
        end_velocity = (end_pos - start_pos) / self.action_dt
        distance = self.distance_to_face(end_pos)
        progress = previous_distance - distance
        forward_speed = float(np.dot(end_velocity, direction_to_target))
        punch_speed = max(forward_speed, 0.0)
        windup_speed = max(-forward_speed, 0.0)

        if self.steps < 55 and previous_distance > 0.12:
            self.max_windup_speed = max(self.max_windup_speed, windup_speed)

        if (
            not self.strike_committed
            and self.steps >= 8
            and punch_speed >= self.strike_commit_speed
        ):
            self.strike_committed = True
            self.strike_steps = 0
            self.strike_direction = _unit(end_velocity)

        if self.strike_committed:
            self.strike_steps += 1

        reward = 0.0
        reward += 9.0 * progress
        reward -= 1.4 * distance
        reward += 0.15 * punch_speed
        reward += 0.08 * self.max_windup_speed
        reward -= 0.015 * float(np.dot(action, action))
        arm_qvel = self.data.qvel[self.qvel_adr]
        reward -= 0.001 * float(np.dot(arm_qvel, arm_qvel))

        self.max_contact_force = max(self.max_contact_force, contact_force)

        hit = contact_hit
        throw_redirected = (
            False if hit else self._throw_redirected(end_velocity, progress)
        )
        terminated = hit
        timed_out = self.steps >= self.episode_steps
        missed_deadline = (
            not self.strike_committed and self.steps >= self.strike_deadline_steps
        )
        strike_window_expired = (
            self.strike_committed and self.strike_steps >= self.strike_window_steps
        )
        truncated = (
            timed_out or missed_deadline or strike_window_expired or throw_redirected
        )

        if hit:
            reward += 25.0
            reward += 14.0 * punch_speed
            reward += 0.015 * min(contact_force, MAX_FORCE_REWARD)
            reward += 5.0 * self.max_windup_speed
            if punch_speed < MIN_PUNCH_SPEED:
                reward -= 10.0
        elif missed_deadline:
            reward -= 8.0
        elif throw_redirected:
            reward -= 14.0
        elif strike_window_expired:
            reward -= 12.0

        self.best_distance = min(self.best_distance, distance)
        self.previous_end_effector_pos = end_pos

        info = self._info(
            distance=distance,
            hit=hit,
            punch_speed=punch_speed,
            contact_force=contact_force,
            windup_speed=self.max_windup_speed,
            throw_redirected=throw_redirected,
            timed_out=timed_out,
            missed_deadline=missed_deadline,
            strike_window_expired=strike_window_expired,
        )
        return self.observation, reward, terminated, truncated, info

    def _info(
        self,
        distance,
        hit,
        punch_speed,
        contact_force,
        windup_speed,
        throw_redirected,
        timed_out=False,
        missed_deadline=False,
        strike_window_expired=False,
    ):
        return {
            "distance": distance,
            "hit": hit,
            "impact_speed": punch_speed if hit else 0.0,
            "impact_force": contact_force if hit else 0.0,
            "contact_force": contact_force,
            "max_contact_force": self.max_contact_force,
            "forward_speed": punch_speed,
            "max_windup_speed": windup_speed,
            "best_distance": self.best_distance,
            "target": self.target_pos.copy(),
            "strike_committed": self.strike_committed,
            "strike_steps": self.strike_steps,
            "timed_out": timed_out,
            "missed_deadline": missed_deadline,
            "throw_redirected": throw_redirected,
            "strike_window_expired": strike_window_expired,
        }

    def _throw_redirected(self, end_velocity, progress):
        if not self.strike_committed or self.strike_steps <= REDIRECT_GRACE_STEPS:
            return False

        speed = _norm(end_velocity)
        if speed < REDIRECT_MIN_SPEED:
            return False

        moved_away = progress <= REVERSE_PROGRESS_TOLERANCE
        alignment = float(np.dot(_unit(end_velocity), self.strike_direction))
        sharply_changed_direction = alignment <= REDIRECT_ALIGNMENT_COS

        return moved_away or sharply_changed_direction

    def _target_contact(self):
        contact_hit = False
        max_normal_force = 0.0

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if not self._is_target_contact(contact):
                continue

            contact_hit = True
            force = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, self.data, contact_index, force)
            max_normal_force = max(max_normal_force, abs(float(force[0])))

        return contact_hit, max_normal_force

    def _is_target_contact(self, contact):
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        return (
            geom1 == self.punch_hand_geom_id
            and geom2 in self.target_contact_geom_ids
        ) or (
            geom2 == self.punch_hand_geom_id
            and geom1 in self.target_contact_geom_ids
        )

    @property
    def target_pos(self):
        return self.data.site_xpos[self.target_site_id].copy()

    @property
    def end_effector_pos(self):
        return self.data.site_xpos[self.end_effector_site_id].copy()

    @property
    def distance_to_target(self):
        return self.distance_to_face(self.end_effector_pos)

    def distance_to_face(self, point):
        return _distance_to_sphere(point, self.target_pos, FACE_TARGET_RADIUS)

    @property
    def observation(self):
        rel_target = (self.target_pos - self.end_effector_pos) / MAX_REACH
        end_velocity = (
            self.end_effector_pos - self.previous_end_effector_pos
        ) / max(self.action_dt, 1e-8)
        qpos_norm = (self.data.qpos[self.qpos_adr] - JOINT_CENTER) / JOINT_HALF_RANGE
        command_norm = (self.commanded - JOINT_CENTER) / JOINT_HALF_RANGE

        return np.concatenate(
            [
                qpos_norm,
                0.15 * self.data.qvel[self.qvel_adr],
                command_norm,
                self.target_pos / MAX_REACH,
                self.end_effector_pos / MAX_REACH,
                rel_target,
                0.20 * end_velocity,
                np.array(
                    [
                        self.distance_to_target / MAX_REACH,
                        self.steps / self.episode_steps,
                        self.max_windup_speed / 5.0,
                        1.0,
                    ],
                    dtype=np.float64,
                ),
            ]
        ).astype(np.float32)

    def _sample_target(self):
        if self.rng.random() >= CHALLENGE_TARGET_PROBABILITY:
            return np.array(
                [
                    _sample_range(self.rng, STANDARD_TARGET_X_RANGE),
                    _sample_range(self.rng, STANDARD_TARGET_Y_RANGE),
                    _sample_range(self.rng, STANDARD_TARGET_Z_RANGE),
                ],
                dtype=np.float64,
            )

        target = np.array(
            [
                _sample_range(self.rng, CHALLENGE_TARGET_X_RANGE),
                _sample_range(self.rng, CHALLENGE_TARGET_Y_RANGE),
                _sample_range(self.rng, STANDARD_TARGET_Z_RANGE),
            ],
            dtype=np.float64,
        )
        challenge_type = int(self.rng.integers(3))

        if challenge_type == 0:
            side_range = CHALLENGE_SIDE_Y_RANGES[
                int(self.rng.integers(len(CHALLENGE_SIDE_Y_RANGES)))
            ]
            target[1] = _sample_range(self.rng, side_range)
        elif challenge_type == 1:
            target[2] = _sample_range(self.rng, CHALLENGE_LOW_Z_RANGE)
        else:
            target[2] = _sample_range(self.rng, CHALLENGE_HIGH_Z_RANGE)

        return target

    def _clamp_target(self, target):
        target = np.asarray(target, dtype=np.float64).copy()
        distance = _norm(target)
        if distance > MAX_REACH:
            target *= MAX_REACH / distance
        return target
