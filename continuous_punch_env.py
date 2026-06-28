from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_punch.xml"

LOW_GUARD_POSE = np.array([0.109, -0.067, -0.7], dtype=np.float64)
WHEEL_STOP = np.zeros(2, dtype=np.float64)
TORSO_CENTER = 0.0
TORSO_LOW = -0.7854
TORSO_HIGH = 0.7854
JOINT_LOW = np.array([-1.4835, -1.4835, -1.7453], dtype=np.float64)
JOINT_HIGH = np.array([1.0472, 1.0472, 0.8727], dtype=np.float64)
JOINT_CENTER = 0.5 * (JOINT_LOW + JOINT_HIGH)
JOINT_HALF_RANGE = 0.5 * (JOINT_HIGH - JOINT_LOW)
MAX_WHEEL_SPEED = 10.0
MAX_TORSO_SPEED = 2.0

ARM_QVEL_SAFETY_LIMIT = np.array([4.0, 7.0, 8.0], dtype=np.float64)
ARM_TORQUE_SAFE_FRACTION = 0.8
# Raised from 0.03: the policy was thrashing the arm with rapid back-and-forth
# action changes even when not actively punching, so jitter is now costlier.
ACTION_RATE_PENALTY_COEF = 0.05
QVEL_SAFETY_PENALTY_COEF = 0.05
TORQUE_SAFETY_PENALTY_COEF = 3e-4
# Joint extension penalty: smooth, monotonic, mild below the breakpoint and
# steep above it. Raised from 0.02/3.2/0.25 - the arm was reaching full
# mechanical extension (180°) too often, which isn't realistic for a real
# arm to sustain.
EXTENSION_PENALTY_BREAKPOINT_DEG = 160.0
EXTENSION_PENALTY_LOW_SLOPE = 0.035
EXTENSION_PENALTY_HIGH_BASE = EXTENSION_PENALTY_LOW_SLOPE * EXTENSION_PENALTY_BREAKPOINT_DEG
EXTENSION_PENALTY_HIGH_SLOPE = 0.6

MAX_REACH = 0.76
PUNCH_RANGE_IDEAL = 0.46
PUNCH_RANGE_TOLERANCE = 0.02
PUNCH_RANGE_MAX_ERROR = 0.25
FACING_ALIGNMENT_MAX_ERROR = 2.0
FACE_TARGET_RADIUS = 0.085
MIN_PUNCH_SPEED = 1.5
MAX_FORCE_REWARD = 600.0
# After a hit, the target teleports immediately but is treated as "not live"
# for this many steps (action_dt=timestep*frame_skip, so 25 steps ~= 0.5s at
# the default 0.02s action_dt) - matches the watch script's recovery beat.
# During this blackout the policy can't see the target (observation masked)
# and is instead rewarded for bringing the arm back to guard.
POST_HIT_RECOVERY_STEPS = 25
# Stage 0-2's single-attempt episodes always had a hard step limit on a single
# target (a miss just timed out the episode); continuous sparring dropped that
# entirely, so a target the policy can't currently solve could otherwise sit
# there, untouched, for the rest of a long episode. This reinstates the same
# idea as a per-target give-up: after this many live (non-recovery) steps
# without a hit, the target relocates exactly as if it had been hit, just
# without the reward/total_hits bookkeeping a real hit gets. 0 disables it.
TARGET_TIMEOUT_STEPS = 150
RECOVERY_GUARD_MAX_ERROR = 1.2
# progress_coef lower than the normal target-chase's 12.0 (and reward_coef
# raised) on purpose: rewarding raw speed-of-closing as heavily as punching
# does taught the arm to snap back to guard as a violent recoil. Rewarding
# steady closeness more than how fast it just improved discourages that
# without removing the incentive to actually get back to guard.
RECOVERY_GUARD_PROGRESS_COEF = 4.0
RECOVERY_GUARD_REWARD_COEF = 2.0
# Extra multiplier on the qvel-safety-excess penalty during recovery only -
# there's no live target to chase, so going past the normal safe joint speed
# here is just an unrealistic snap, not a punch, and should cost more.
RECOVERY_QVEL_PENALTY_MULTIPLIER = 2.5
STANDARD_TARGET_X_RANGE = (0.38, 0.52)
STANDARD_TARGET_Y_RANGE = (-0.18, 0.18)
STANDARD_TARGET_Z_RANGE = (0.14, 0.30)
CHALLENGE_TARGET_PROBABILITY = 0.45
CHALLENGE_TARGET_X_RANGE = (0.34, 0.56)
CHALLENGE_TARGET_Y_RANGE = (-0.28, 0.28)
CHALLENGE_SIDE_Y_RANGES = ((-0.34, -0.18), (0.18, 0.30))
CHALLENGE_LOW_Z_RANGE = (0.05, 0.14)
CHALLENGE_HIGH_Z_RANGE = (0.30, 0.42)
MOVING_TARGET_X_RANGE = (0.32, 0.58)
MOVING_TARGET_Y_RANGE = (-0.34, 0.34)
MOVING_TARGET_X_SPEED_RANGE = (0.05, 0.14)
MOVING_TARGET_Y_SPEED_RANGE = (0.12, 0.28)
MAX_TARGET_DISTANCE = 1.5  # Expanded to allow a proper fighting arena
# "categories"/"legacy" target modes sample fixed world-frame coordinates that
# assume the robot is still near its spawn pose. Once the wheels drive it
# elsewhere, a freshly sampled target can land inside the robot's current arm
# or torso; these clearances push it back out regardless of target_mode.
MIN_TARGET_CLEARANCE_FROM_HAND = 0.22
MIN_TARGET_CLEARANCE_FROM_TORSO = 0.30
RANDOM_ARENA_X_RANGE = (-1.2, 1.2)
RANDOM_ARENA_Y_RANGE = (-1.2, 1.2)
# Matches the old "far" category's distance-from-robot band (0.72-1.03m,
# median 0.86m) instead of an unbounded "always drive" distance.
RANDOM_ARENA_MIN_ROBOT_DISTANCE = 0.72
RANDOM_ARENA_MAX_ROBOT_DISTANCE = 1.05
RANDOM_ARENA_FAILSAFE_DISTANCE = 1.0
RANDOM_ARENA_MAX_SAMPLE_ATTEMPTS = 150

TARGET_DEPTH_BANDS = {
    "close": (0.34, 0.44),
    "middle": (0.50, 0.64),
    "far": (0.72, 0.92),
}
TARGET_HEIGHT_BANDS = {
    "low": (0.06, 0.14),
    "middle": (0.16, 0.28),
    "top": (0.32, 0.44),
}
TARGET_SIDE_BANDS = {
    "right": (-0.30, -0.18),
    "middle": (-0.10, 0.10),
    "left": (0.18, 0.30),
}
TARGET_CATEGORIES = tuple(
    {
        "name": f"{depth}_{height}_{side}",
        "depth": depth,
        "height": height,
        "side": side,
        "x": x_range,
        "y": y_range,
        "z": z_range,
    }
    for depth, x_range in TARGET_DEPTH_BANDS.items()
    for height, z_range in TARGET_HEIGHT_BANDS.items()
    for side, y_range in TARGET_SIDE_BANDS.items()
)
TARGET_CATEGORIES_BY_NAME = {
    category["name"]: category for category in TARGET_CATEGORIES
}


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


def _deadband_error(value, target, tolerance):
    return max(0.0, abs(float(value) - float(target)) - float(tolerance))


def _sample_range(rng, bounds):
    return float(rng.uniform(bounds[0], bounds[1]))


def target_category_names():
    return [category["name"] for category in TARGET_CATEGORIES]


def filter_target_category_names(depths=None, heights=None, sides=None):
    depths = set(depths) if depths is not None else None
    heights = set(heights) if heights is not None else None
    sides = set(sides) if sides is not None else None

    names = []
    for category in TARGET_CATEGORIES:
        if depths is not None and category["depth"] not in depths:
            continue
        if heights is not None and category["height"] not in heights:
            continue
        if sides is not None and category["side"] not in sides:
            continue
        names.append(category["name"])
    return names


class PunchArmEnv(gym.Env):
    """Small MuJoCo RL environment for learning a fast arm punch.

    Action:
        Three to six values in [-1, 1], depending on control_mode. The arm is
        always controlled; wheels and torso rotation can be added.

    Reward:
        Dense hand distance/progress terms, punch-range shaping that rewards
        driving into the ideal arm reach from either side, and a large hit bonus
        scaled by impact velocity. The base is also rewarded for facing the
        target before committing the punch. A hit never ends the episode (the
        target just teleports); only the time limit truncates. If
        post_hit_recovery_steps > 0, each hit is followed by that many steps
        where the new target is hidden from observation and the only reward
        is for returning the arm to LOW_GUARD_POSE, before it goes live again.
        If target_timeout_steps > 0, a target that goes unhit for that many
        live steps also relocates, the same as a hit would, but without any
        reward or total_hits credit - a bookkeeping give-up, not a score.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path=MODEL_PATH,
        episode_steps=600, # ~4x the original single-try length: room for a few punches per episode
        frame_skip=2,
        randomize_target=True,
        moving_target=False,
        target_speed_factor=0.0,
        target_mode="legacy",
        tries_per_category=3,
        shuffle_target_categories=True,
        target_categories=None,
        control_mode="arm-wheels",
        seed=None,
        continuous_play=False,
        post_hit_recovery_steps=0,
        target_timeout_steps=0,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.episode_steps = episode_steps
        # PPO still needs bounded episodes to truncate on (advantage
        # estimation, periodic re-randomization), so training never sets
        # this. Watching/demoing a trained policy wants a session that
        # truly never ends, so continuous_play disables the time-based
        # truncation while keeping the steps/episode_steps observation
        # feature wrapped to the same range the policy was trained on.
        self.continuous_play = bool(continuous_play)
        # 0 reproduces the old behavior exactly (target goes live again the
        # instant it relocates) - existing checkpoints trained before this
        # existed never see recovery_steps_remaining > 0, so their observation
        # distribution is untouched.
        self.post_hit_recovery_steps = max(0, int(post_hit_recovery_steps))
        self.recovery_steps_remaining = 0
        # 0 reproduces the old behavior exactly (a target sits untouched for
        # as long as the policy fails to hit it) - this is a pure environment-
        # dynamics change, not an observation/action change, so it's safe to
        # turn on for any existing checkpoint without retraining.
        self.target_timeout_steps = max(0, int(target_timeout_steps))
        self.live_steps_since_target = 0
        self.frame_skip = frame_skip
        self.randomize_target = randomize_target
        if moving_target and target_speed_factor <= 0.0:
            target_speed_factor = 1.0
        self.target_speed_factor = max(0.0, float(target_speed_factor))
        self.moving_target = self.target_speed_factor > 0.0
        self.target_mode = target_mode
        self.tries_per_category = max(1, int(tries_per_category))
        self.shuffle_target_categories = shuffle_target_categories
        self.target_categories = self._resolve_target_categories(target_categories)
        self.selection_x_range, self.selection_y_range = (
            self._selection_motion_bounds()
        )
        self.control_mode = self._normalize_control_mode(control_mode)
        self.control_wheels = self.control_mode in ("arm-wheels", "full")
        self.control_torso = self.control_mode in ("arm-torso", "full")
        self.target_sequence = []
        self.target_sequence_index = 0
        self.rng = np.random.default_rng(seed)

        self.action_size = 3
        if self.control_wheels:
            self.action_size += 2
        if self.control_torso:
            self.action_size += 1
        self.observation_size = 26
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

        self.arm_actuator_ids = np.array(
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
        self.arm_actuator_force_limit = (
            self.model.actuator_forcerange[self.arm_actuator_ids, 1]
            .copy()
            .astype(np.float64)
        )
        self.wheel_actuator_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_left_vel"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_right_vel"),
            ],
            dtype=np.int32,
        )
        self.torso_actuator_id = None
        if self.control_torso:
            self.torso_actuator_id = _name_id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hold_abdomen_z"
            )
        self.arm_joint_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_yaw"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint1"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "joint2"),
            ],
            dtype=np.int32,
        )
        self.wheel_joint_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_left_joint"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_right_joint"),
            ],
            dtype=np.int32,
        )
        self.qpos_adr = np.array(
            [self.model.jnt_qposadr[joint_id] for joint_id in self.arm_joint_ids],
            dtype=np.int32,
        )
        self.qvel_adr = np.array(
            [self.model.jnt_dofadr[joint_id] for joint_id in self.arm_joint_ids],
            dtype=np.int32,
        )
        self.wheel_qvel_adr = np.array(
            [self.model.jnt_dofadr[joint_id] for joint_id in self.wheel_joint_ids],
            dtype=np.int32,
        )
        self.end_effector_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector"
        )
        self.vision_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "vision_target_pos"
        )
        if self.vision_sensor_id == -1:
            raise RuntimeError("Sensor 'vision_target_pos' não encontrado no XML!")
        self.target_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site"
        )
        self.target_body_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "target"
        )
        self.torso_body_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso"
        )
        self.punch_shoulder_body_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "punch_arm_right"
        )
        self.punch_hand_geom_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "punch_hand_geom"
        )
        self.target_contact_geom_ids = {
            _name_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "opponent_head_geom")
        }

        self.commanded = LOW_GUARD_POSE.copy()
        self.wheel_command = WHEEL_STOP.copy()
        self.torso_command = TORSO_CENTER
        self.previous_end_effector_pos = np.zeros(3, dtype=np.float64)
        self.previous_action = np.zeros(self.action_size, dtype=np.float64)
        self.steps = 0
        self.steps_since_target = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.max_arm_qvel = 0.0
        self.max_arm_torque = 0.0
        self.best_distance = float("inf")
        self.target_velocity = np.zeros(3, dtype=np.float64)
        self.current_target_category = "manual"
        self.current_target_category_def = None
        self.total_hits = 0
        self._rebuild_target_sequence()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._rebuild_target_sequence()
        options = options or {}
        target = options.get("target")
        self.current_target_category = "manual" if target is not None else "fixed"
        self.current_target_category_def = None

        mujoco.mj_resetData(self.model, self.data)
        self.commanded = LOW_GUARD_POSE.copy()
        self.wheel_command = WHEEL_STOP.copy()
        self.torso_command = TORSO_CENTER
        self.data.qpos[self.qpos_adr] = LOW_GUARD_POSE
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.arm_actuator_ids] = self.commanded
        self.data.ctrl[self.wheel_actuator_ids] = self.wheel_command
        if self.torso_actuator_id is not None:
            self.data.ctrl[self.torso_actuator_id] = self.torso_command

        # _sample_target() (random mode) needs real torso_pos/torso_forward to
        # do its distance/FOV check. Right after mj_resetData those are stale
        # zeros, so without this the check always fails and silently falls
        # back to placing the target on top of the robot.
        mujoco.mj_forward(self.model, self.data)

        if target is None:
            target = self._sample_target() if self.randomize_target else None
            if target is not None:
                target = self._ensure_target_clearance(target)
        if target is not None:
            self.model.body_pos[self.target_body_id, :3] = self._clamp_target(target)
        self._reset_target_motion()

        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.steps_since_target = 0
        self.live_steps_since_target = 0
        self.recovery_steps_remaining = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.max_arm_qvel = 0.0
        self.max_arm_torque = 0.0
        self.previous_action = np.zeros(self.action_size, dtype=np.float64)
        self.previous_end_effector_pos = self.end_effector_pos.copy()
        self.best_distance = self.distance_to_target
        self.total_hits = 0

        return self.observation, self._info(
            distance=self.best_distance,
            hit=False,
            punch_speed=0.0,
            contact_force=0.0,
            windup_speed=self.max_windup_speed,
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (self.action_size,):
            raise ValueError(
                f"Expected action shape ({self.action_size},), got {action.shape}"
            )
        action = np.clip(action, -1.0, 1.0)
        action_index = 0
        arm_action = action[action_index : action_index + 3]
        action_index += 3
        if self.control_wheels:
            wheel_action = action[action_index : action_index + 2]
            action_index += 2
        else:
            wheel_action = WHEEL_STOP
        if self.control_torso:
            torso_action = float(action[action_index])
        else:
            torso_action = 0.0

        if self.recovery_steps_remaining > 0:
            return self._recovery_step(action, arm_action, wheel_action, torso_action)

        start_pos = self.end_effector_pos.copy()
        target_pos = self.target_pos.copy()
        direction_to_target = _unit(target_pos - start_pos)
        previous_distance = self.distance_to_face(start_pos)
        previous_punch_range = self.punch_range_distance
        previous_range_error = self._punch_range_error(previous_punch_range)
        previous_facing_score = self.facing_target_score

        self.commanded += arm_action * self.max_command_speed * self.action_dt
        self.commanded = np.clip(self.commanded, JOINT_LOW, JOINT_HIGH)
        self.wheel_command = wheel_action * MAX_WHEEL_SPEED
        self.torso_command += torso_action * MAX_TORSO_SPEED * self.action_dt
        self.torso_command = float(np.clip(self.torso_command, TORSO_LOW, TORSO_HIGH))
        self.data.ctrl[self.arm_actuator_ids] = self.commanded
        self.data.ctrl[self.wheel_actuator_ids] = self.wheel_command
        if self.torso_actuator_id is not None:
            self.data.ctrl[self.torso_actuator_id] = self.torso_command

        contact_hit = False
        contact_force = 0.0
        for _ in range(self.frame_skip):
            self._move_target(self.model.opt.timestep)
            mujoco.mj_step(self.model, self.data)
            step_contact_hit, step_contact_force = self._target_contact()
            contact_hit = contact_hit or step_contact_hit
            contact_force = max(contact_force, step_contact_force)

        self.steps += 1
        self.steps_since_target += 1

        end_pos = self.end_effector_pos.copy()
        end_velocity = (end_pos - start_pos) / self.action_dt
        distance = self.distance_to_face(end_pos)
        progress = previous_distance - distance
        punch_range = self.punch_range_distance
        range_error = self._punch_range_error(punch_range)
        range_progress = previous_range_error - range_error
        range_score = self._punch_range_score(range_error)
        facing_alignment = self.facing_target_alignment
        facing_score = self._facing_score(facing_alignment)
        facing_progress = facing_score - previous_facing_score
        forward_speed = float(np.dot(end_velocity, direction_to_target))
        punch_speed = max(forward_speed, 0.0)
        windup_speed = max(-forward_speed, 0.0)
        arm_activity = _norm(arm_action)
        punch_setup_score = range_score * facing_score

        if self.steps_since_target < 55 and previous_distance > 0.12:
            self.max_windup_speed = max(self.max_windup_speed, windup_speed)

        reward = 0.0
        # Stronger progress reward and larger distance penalty to encourage
        # the agent to move closer to the target before attempting a punch.
        reward += 12.0 * progress
        reward -= 2.2 * distance
        reward += 4.5 * range_progress
        reward += 0.12 * range_score
        reward -= 0.45 * range_error
        reward += 1.5 * facing_progress
        reward += 0.25 * facing_score
        reward -= 0.12 * (1.0 - facing_score)
        reward += 2.0 * punch_setup_score
        reward += (0.10 + 0.20 * punch_setup_score) * punch_speed
        reward += 0.06 * arm_activity * punch_setup_score
        reward -= 0.03 * arm_activity * (1.0 - punch_setup_score)
        reward += 0.08 * self.max_windup_speed
        reward -= 0.015 * float(np.dot(arm_action, arm_action))
        reward -= 0.004 * float(np.dot(wheel_action, wheel_action))
        reward -= 0.003 * torso_action * torso_action
        arm_qvel = self.data.qvel[self.qvel_adr]
        reward -= 0.001 * float(np.dot(arm_qvel, arm_qvel))

        action_delta = action - self.previous_action
        reward -= ACTION_RATE_PENALTY_COEF * float(np.dot(action_delta, action_delta))

        arm_qvel_abs = np.abs(arm_qvel)
        arm_torque = self.data.actuator_force[self.arm_actuator_ids]
        arm_torque_abs = np.abs(arm_torque)
        self.max_arm_qvel = max(self.max_arm_qvel, float(arm_qvel_abs.max()))
        self.max_arm_torque = max(self.max_arm_torque, float(arm_torque_abs.max()))

        qvel_excess = np.maximum(arm_qvel_abs - ARM_QVEL_SAFETY_LIMIT, 0.0)
        torque_safe_threshold = ARM_TORQUE_SAFE_FRACTION * self.arm_actuator_force_limit
        torque_excess = np.maximum(arm_torque_abs - torque_safe_threshold, 0.0)
        reward -= QVEL_SAFETY_PENALTY_COEF * float(np.dot(qvel_excess, qvel_excess))
        reward -= TORQUE_SAFETY_PENALTY_COEF * float(np.dot(torque_excess, torque_excess))

        # Joint extension penalty: apply a smooth, monotonic cost.
        # Mild linear shaping below 160°; heavier penalty in the 160-180° zone.
        arm_qpos = self.data.qpos[self.qpos_adr]
        extension_pct = (arm_qpos - LOW_GUARD_POSE) / (JOINT_HIGH - LOW_GUARD_POSE)
        extension_pct = np.clip(extension_pct, 0.0, 1.0)
        extension_deg = extension_pct * 180.0

        for ext_deg in extension_deg:
            if ext_deg <= EXTENSION_PENALTY_BREAKPOINT_DEG:
                reward -= EXTENSION_PENALTY_LOW_SLOPE * ext_deg
            else:
                reward -= EXTENSION_PENALTY_HIGH_BASE + EXTENSION_PENALTY_HIGH_SLOPE * (
                    ext_deg - EXTENSION_PENALTY_BREAKPOINT_DEG
                )

        self.max_contact_force = max(self.max_contact_force, contact_force)

        hit = contact_hit
        timed_out = (not self.continuous_play) and self.steps >= self.episode_steps
        terminated = False  # <-- NEVER END ON HIT
        truncated = timed_out
        target_gave_up = False

        if hit:
            # Check if the robot actually threw a punch, or just lazily touched it
            is_valid_punch = punch_speed >= MIN_PUNCH_SPEED

            if is_valid_punch:
                # 1. Base Reward for making contact
                reward += 20.0
                
                # 2. THE MULTIPLIER: Massive bonus for high speed!
                reward += 15.0 * punch_speed 
                
                # 3. Bonus for pulling the arm back first (windup)
                reward += 5.0 * self.max_windup_speed
                reward += 5.0 * facing_score

                # 4. Bonus for actual physical force (measured in Newtons by MuJoCo)
                if facing_score >= 0.5:
                    reward += 0.01 * min(contact_force, MAX_FORCE_REWARD)
                
                # ONLY count it as a combo hit if it was a real punch
                self.total_hits += 1

            else:
                # THE THRESHOLD PENALTY
                # The agent just reached out and touched it. Give a severe penalty!
                reward -= 15.0 

            # --- CONTINUOUS SPARRING RESPAWN LOGIC ---
            # Teleport the target away regardless, so the robot can't just rest
            # its hand on the target to farm points or avoid penalties.
            self._relocate_target(enter_recovery=self.post_hit_recovery_steps > 0)

        else:
            self.live_steps_since_target += 1
            if (
                self.target_timeout_steps > 0
                and self.live_steps_since_target >= self.target_timeout_steps
            ):
                # Mirrors what Stage 0-2's per-attempt episode timeout used to
                # do: give up on a target the policy isn't reaching and move
                # on, instead of burning the rest of a long continuous episode
                # stuck on one unsolved placement. No reward or total_hits
                # credit, unlike a real hit - this is strictly a bookkeeping
                # give-up, not a scored outcome.
                target_gave_up = True
                self._relocate_target(enter_recovery=False)

        self.best_distance = min(self.best_distance, distance)
        self.previous_end_effector_pos = end_pos
        self.previous_action = action.copy()

        info = self._info(
            distance=distance,
            hit=hit,
            punch_speed=punch_speed,
            contact_force=contact_force,
            windup_speed=self.max_windup_speed,
            timed_out=timed_out,
        )
        info["recovering"] = False
        info["target_gave_up"] = target_gave_up
        info["action_delta_norm"] = float(np.linalg.norm(action_delta))
        info["arm_qvel_step"] = arm_qvel.copy()
        info["arm_qvel_max_step"] = float(arm_qvel_abs.max())
        info["arm_qvel_excess_step"] = float(np.linalg.norm(qvel_excess))
        info["arm_torque_step"] = arm_torque.copy()
        info["arm_torque_max_step"] = float(arm_torque_abs.max())
        info["arm_torque_excess_step"] = float(np.linalg.norm(torque_excess))
        return self.observation, reward, terminated, truncated, info

    def _recovery_step(self, action, arm_action, wheel_action, torso_action):
        """Step the sim while the just-hit target is still "not live".

        No target-seeking reward, no hit detection - just lets the arm
        actuators (still policy-driven) get rewarded for settling back
        toward LOW_GUARD_POSE before the next target appears.
        """
        previous_guard_error = self._recovery_guard_error(self.data.qpos[self.qpos_adr])

        self.commanded += arm_action * self.max_command_speed * self.action_dt
        self.commanded = np.clip(self.commanded, JOINT_LOW, JOINT_HIGH)
        self.wheel_command = wheel_action * MAX_WHEEL_SPEED
        self.torso_command += torso_action * MAX_TORSO_SPEED * self.action_dt
        self.torso_command = float(np.clip(self.torso_command, TORSO_LOW, TORSO_HIGH))
        self.data.ctrl[self.arm_actuator_ids] = self.commanded
        self.data.ctrl[self.wheel_actuator_ids] = self.wheel_command
        if self.torso_actuator_id is not None:
            self.data.ctrl[self.torso_actuator_id] = self.torso_command

        for _ in range(self.frame_skip):
            # No _move_target/_target_contact: the next target is physically
            # placed already but treated as inert until the blackout ends.
            mujoco.mj_step(self.model, self.data)

        self.steps += 1
        self.steps_since_target += 1
        self.recovery_steps_remaining -= 1

        end_pos = self.end_effector_pos.copy()
        arm_qpos = self.data.qpos[self.qpos_adr]
        guard_error = self._recovery_guard_error(arm_qpos)
        guard_progress = previous_guard_error - guard_error
        guard_score = self._recovery_guard_score(guard_error)

        reward = 0.0
        reward += RECOVERY_GUARD_PROGRESS_COEF * guard_progress
        reward += RECOVERY_GUARD_REWARD_COEF * guard_score
        reward -= 0.015 * float(np.dot(arm_action, arm_action))
        reward -= 0.004 * float(np.dot(wheel_action, wheel_action))
        reward -= 0.003 * torso_action * torso_action
        arm_qvel = self.data.qvel[self.qvel_adr]
        reward -= 0.001 * float(np.dot(arm_qvel, arm_qvel))

        action_delta = action - self.previous_action
        reward -= ACTION_RATE_PENALTY_COEF * float(np.dot(action_delta, action_delta))

        arm_qvel_abs = np.abs(arm_qvel)
        arm_torque = self.data.actuator_force[self.arm_actuator_ids]
        arm_torque_abs = np.abs(arm_torque)
        self.max_arm_qvel = max(self.max_arm_qvel, float(arm_qvel_abs.max()))
        self.max_arm_torque = max(self.max_arm_torque, float(arm_torque_abs.max()))

        qvel_excess = np.maximum(arm_qvel_abs - ARM_QVEL_SAFETY_LIMIT, 0.0)
        torque_safe_threshold = ARM_TORQUE_SAFE_FRACTION * self.arm_actuator_force_limit
        torque_excess = np.maximum(arm_torque_abs - torque_safe_threshold, 0.0)
        reward -= (
            RECOVERY_QVEL_PENALTY_MULTIPLIER
            * QVEL_SAFETY_PENALTY_COEF
            * float(np.dot(qvel_excess, qvel_excess))
        )
        reward -= TORQUE_SAFETY_PENALTY_COEF * float(np.dot(torque_excess, torque_excess))

        timed_out = (not self.continuous_play) and self.steps >= self.episode_steps
        terminated = False
        truncated = timed_out

        if self.recovery_steps_remaining == 0:
            # Blackout over: the already-placed target goes live next step.
            self.steps_since_target = 0
            self.best_distance = self.distance_to_target

        self.previous_end_effector_pos = end_pos
        self.previous_action = action.copy()

        info = self._info(
            distance=self.distance_to_target,
            hit=False,
            punch_speed=0.0,
            contact_force=0.0,
            windup_speed=self.max_windup_speed,
            timed_out=timed_out,
        )
        info["recovering"] = True
        info["target_gave_up"] = False
        info["recovery_steps_remaining"] = self.recovery_steps_remaining
        info["guard_error"] = guard_error
        info["action_delta_norm"] = float(np.linalg.norm(action_delta))
        info["arm_qvel_step"] = arm_qvel.copy()
        info["arm_qvel_max_step"] = float(arm_qvel_abs.max())
        info["arm_qvel_excess_step"] = float(np.linalg.norm(qvel_excess))
        info["arm_torque_step"] = arm_torque.copy()
        info["arm_torque_max_step"] = float(arm_torque_abs.max())
        info["arm_torque_excess_step"] = float(np.linalg.norm(torque_excess))
        return self.observation, reward, terminated, truncated, info

    def _info(
        self,
        distance,
        hit,
        punch_speed,
        contact_force,
        windup_speed,
        timed_out=False,
    ):
        punch_range = self.punch_range_distance
        punch_range_error = self._punch_range_error(punch_range)
        facing_alignment = self.facing_target_alignment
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
            "punch_range": punch_range,
            "punch_range_error": punch_range_error,
            "punch_range_score": self._punch_range_score(punch_range_error),
            "facing_alignment": facing_alignment,
            "facing_score": self._facing_score(facing_alignment),
            "target": self.target_pos.copy(),
            "target_category": self.current_target_category,
            "target_velocity": self.target_velocity.copy(),
            "control_mode": self.control_mode,
            "wheel_command": self.wheel_command.copy(),
            "wheel_velocity": self.data.qvel[self.wheel_qvel_adr].copy(),
            "torso_command": self.torso_command,
            "timed_out": timed_out,
            "target": self.target_pos.copy(),
            "hand_pos": self.end_effector_pos.copy(), # <- ADICIONA ISTO
            "arm_joints": self.data.qpos[self.qpos_adr].copy(), # <- ADICIONA ISTO
            "target_category": self.current_target_category,
            "max_arm_qvel": self.max_arm_qvel,
            "max_arm_torque": self.max_arm_torque,
            "arm_qvel_safety_limit": ARM_QVEL_SAFETY_LIMIT.copy(),
            "arm_torque_safety_limit": ARM_TORQUE_SAFE_FRACTION
            * self.arm_actuator_force_limit.copy(),
            "total_hits": self.total_hits,
        }

    def _relocate_target(self, enter_recovery):
        """Teleport to the next target in sequence and reset per-attempt trackers.

        Shared by the real hit path in `step()` and `force_next_target()`, which
        evaluation harnesses use to give up on an attempt the policy is stuck on
        without faking a hit that never happened.
        """
        new_target = self._ensure_target_clearance(self._sample_target())
        self.model.body_pos[self.target_body_id, :3] = self._clamp_target(new_target)
        self._reset_target_motion()

        mujoco.mj_forward(self.model, self.data)

        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.best_distance = float('inf')
        # Reset regardless of enter_recovery: during recovery this counter
        # simply doesn't move (only the live, non-recovery step() body
        # increments it), so it's already sitting at 0 once the target goes
        # live again.
        self.live_steps_since_target = 0
        if enter_recovery:
            # The new target is already placed above, but it stays "not
            # live" (hidden from observation, no hit detection) until the
            # recovery blackout ends - see _recovery_step.
            self.recovery_steps_remaining = self.post_hit_recovery_steps
        else:
            self.steps_since_target = 0

    def force_next_target(self):
        """Give up on the current target and relocate to the next one in sequence.

        The env only ever advances on contact, so an evaluation harness that
        bounds how long a single attempt may run needs an explicit way to move
        on after a timeout. Never enters the post-hit recovery phase, since
        nothing was actually hit. Caller must refresh its observation after
        calling this (no env.step() runs here, so self.observation won't
        reflect the new target until read again).
        """
        self._relocate_target(enter_recovery=False)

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
    def punch_shoulder_pos(self):
        return self.data.xpos[self.punch_shoulder_body_id].copy()

    @property
    def torso_pos(self):
        return self.data.xpos[self.torso_body_id].copy()

    @property
    def torso_forward(self):
        torso_xmat = self.data.xmat[self.torso_body_id].reshape(3, 3)
        return torso_xmat[:, 0].copy()

    @property
    def punch_range_distance(self):
        return _norm(self.target_pos - self.punch_shoulder_pos)

    @property
    def shoulder_to_target(self):
        return self.target_pos - self.punch_shoulder_pos

    @property
    def facing_target_alignment(self):
        forward = self.torso_forward
        target_direction = self.target_pos - self.torso_pos
        forward[2] = 0.0
        target_direction[2] = 0.0
        return float(np.clip(np.dot(_unit(forward), _unit(target_direction)), -1.0, 1.0))

    @property
    def facing_target_score(self):
        return self._facing_score(self.facing_target_alignment)

    @property
    def distance_to_target(self):
        return self.distance_to_face(self.end_effector_pos)

    def distance_to_face(self, point):
        return _distance_to_sphere(point, self.target_pos, FACE_TARGET_RADIUS)

    def _punch_range_error(self, range_distance):
        return _deadband_error(
            range_distance,
            PUNCH_RANGE_IDEAL,
            PUNCH_RANGE_TOLERANCE,
        )

    def _punch_range_score(self, range_error):
        return max(0.0, 1.0 - min(float(range_error) / PUNCH_RANGE_MAX_ERROR, 1.0))

    def _facing_score(self, facing_alignment):
        facing_error = 1.0 - float(facing_alignment)
        return max(0.0, 1.0 - min(facing_error / FACING_ALIGNMENT_MAX_ERROR, 1.0))

    def _recovery_guard_error(self, arm_qpos):
        return _norm(np.asarray(arm_qpos, dtype=np.float64) - LOW_GUARD_POSE)

    def _recovery_guard_score(self, guard_error):
        return max(0.0, 1.0 - min(float(guard_error) / RECOVERY_GUARD_MAX_ERROR, 1.0))

    @property
    def observation(self):
        # 1. Obter a posição de memória dos dados do sensor
        adr = self.model.sensor_adr[self.vision_sensor_id]
        dim = self.model.sensor_dim[self.vision_sensor_id]
        
        # 2. Ler os 3 valores (X, Y, Z) do sensor de visão real!
        # Este vetor é a posição do alvo RELATIVA à cabeça do robô
        sensor_relative_pos = self.data.sensordata[adr : adr + dim].copy()

        # During the post-hit recovery blackout the new target is already
        # placed physically but shouldn't be visible to the policy yet - hide
        # its position entirely so it can't "peek" and chase it early instead
        # of learning to settle back to guard.
        target_active = self.recovery_steps_remaining <= 0
        if not target_active:
            sensor_relative_pos = np.zeros_like(sensor_relative_pos)

        # Podes continuar a usar as outras variáveis como end_velocity, etc.
        end_velocity = (
            self.end_effector_pos - self.previous_end_effector_pos
        ) / max(self.action_dt, 1e-8)

        qpos_norm = (self.data.qpos[self.qpos_adr] - JOINT_CENTER) / JOINT_HALF_RANGE
        command_norm = (self.commanded - JOINT_CENTER) / JOINT_HALF_RANGE
        wheel_velocity_norm = self.data.qvel[self.wheel_qvel_adr] / MAX_WHEEL_SPEED
        wheel_command_norm = self.wheel_command / MAX_WHEEL_SPEED
        # In continuous_play, self.steps keeps growing forever since the
        # episode never truncates; wrap it so this feature stays in the same
        # [0, 1) range the policy saw during (bounded-episode) training.
        episode_steps_elapsed = (
            self.steps % self.episode_steps if self.continuous_play else self.steps
        )
        distance_feature = self.distance_to_target / MAX_REACH if target_active else 0.0

        # NOTA: O tamanho do array de observação vai mudar com isto!
        # Garante que ajustas o self.observation_size no __init__ se for preciso.
        return np.concatenate(
            [
                qpos_norm,
                0.15 * self.data.qvel[self.qvel_adr],
                command_norm,
                wheel_velocity_norm,
                wheel_command_norm,
                sensor_relative_pos / MAX_REACH, # O robô agora navega apenas pela visão!
                self.end_effector_pos / MAX_REACH,
                0.20 * end_velocity,
                np.array(
                    [
                        distance_feature,
                        episode_steps_elapsed / self.episode_steps,
                        self.max_windup_speed / 5.0,
                        # Repurposed from an always-1.0 constant into a
                        # target_active flag: old checkpoints never see this
                        # go to 0 (post_hit_recovery_steps=0 by default for
                        # any env that didn't ask for it), so this is fully
                        # backward compatible.
                        1.0 if target_active else 0.0,
                    ],
                    dtype=np.float64,
                ),
            ]
        ).astype(np.float32)

    def _resolve_target_categories(self, category_names):
        if category_names is None:
            return list(TARGET_CATEGORIES)

        categories = []
        for name in category_names:
            if name not in TARGET_CATEGORIES_BY_NAME:
                valid = ", ".join(target_category_names())
                raise ValueError(f"Unknown target category '{name}'. Valid categories: {valid}")
            categories.append(TARGET_CATEGORIES_BY_NAME[name])
        return categories

    def _selection_motion_bounds(self):
        if not self.target_categories:
            return MOVING_TARGET_X_RANGE, MOVING_TARGET_Y_RANGE
        x_lo = min(category["x"][0] for category in self.target_categories)
        x_hi = max(category["x"][1] for category in self.target_categories)
        y_lo = min(category["y"][0] for category in self.target_categories)
        y_hi = max(category["y"][1] for category in self.target_categories)
        return (x_lo, x_hi), (y_lo, y_hi)

    def _normalize_control_mode(self, control_mode):
        control_mode = str(control_mode).replace("_", "-")
        valid_modes = ("arm", "arm-wheels", "arm-torso", "full")
        if control_mode not in valid_modes:
            raise ValueError(
                f"Unknown control_mode '{control_mode}'. Valid modes: {', '.join(valid_modes)}"
            )
        return control_mode

    def _rebuild_target_sequence(self):
        self.target_sequence = []
        for category in self.target_categories:
            self.target_sequence.extend([category] * self.tries_per_category)

        if self.shuffle_target_categories and self.target_sequence:
            self.rng.shuffle(self.target_sequence)
        self.target_sequence_index = 0

    def _next_target_category(self):
        if not self.target_sequence:
            self._rebuild_target_sequence()
        if self.target_sequence_index >= len(self.target_sequence):
            self._rebuild_target_sequence()

        category = self.target_sequence[self.target_sequence_index]
        self.target_sequence_index += 1
        return category

    def _sample_category_target(self):
        category = self._next_target_category()
        self.current_target_category = category["name"]
        self.current_target_category_def = category
        return np.array(
            [
                _sample_range(self.rng, category["x"]),
                _sample_range(self.rng, category["y"]),
                _sample_range(self.rng, category["z"]),
            ],
            dtype=np.float64,
        )

    def _sample_target(self):
        if self.target_mode == "random":
            self.current_target_category = "random_arena"
            self.current_target_category_def = None
            
            robot_pos = self.torso_pos.copy()
            # Get the 2D forward vector of the robot's chest
            forward = _unit(self.torso_forward)
            forward[2] = 0.0
            forward = _unit(forward)

            # Rejection sampling: try several times to find a perfect spot
            for _ in range(RANDOM_ARENA_MAX_SAMPLE_ATTEMPTS):
                # 1. Random position inside the fixed map area (-1.2m to 1.2m)
                tx = _sample_range(self.rng, RANDOM_ARENA_X_RANGE)
                ty = _sample_range(self.rng, RANDOM_ARENA_Y_RANGE)
                tz = _sample_range(self.rng, (0.05, 0.45))
                candidate = np.array([tx, ty, tz], dtype=np.float64)

                # 2. Must land in the old "far" category's distance band so it
                # always sits just past arm's reach, never a long drive away.
                dist_to_robot = _norm(candidate[:2] - robot_pos[:2])
                if not (RANDOM_ARENA_MIN_ROBOT_DISTANCE <= dist_to_robot <= RANDOM_ARENA_MAX_ROBOT_DISTANCE):
                    continue

                # 3. Always in vision: Uses a dot product to ensure a 120-degree FOV cone
                to_target = _unit(candidate[:2] - robot_pos[:2])
                if np.dot(forward[:2], to_target) < 0.5: # cos(60 deg) = 0.5
                    continue

                return candidate

            # Failsafe: no valid arena point satisfied both constraints (e.g. the
            # robot is wedged in a corner facing outward). Spawn straight ahead of
            # the robot's *current* position instead of an absolute point near the
            # world origin — that guarantees the FOV and minimum-distance
            # constraints regardless of where the robot is, instead of risking a
            # target landing on top of the robot's body when it happens to be near
            # the origin already.
            lateral = np.array([-forward[1], forward[0], 0.0])
            candidate = (
                robot_pos
                + forward * RANDOM_ARENA_FAILSAFE_DISTANCE
                + lateral * _sample_range(self.rng, (-0.2, 0.2))
            )
            candidate[2] = _sample_range(self.rng, (0.15, 0.35))
            return candidate
        
        if self.target_mode == "categories":
            return self._sample_category_target()
        if self.target_mode != "legacy":
            raise ValueError(f"Unknown target_mode '{self.target_mode}'")

        self.current_target_category = "legacy_standard"
        self.current_target_category_def = None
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
            self.current_target_category = "legacy_side"
            side_range = CHALLENGE_SIDE_Y_RANGES[
                int(self.rng.integers(len(CHALLENGE_SIDE_Y_RANGES)))
            ]
            target[1] = _sample_range(self.rng, side_range)
        elif challenge_type == 1:
            self.current_target_category = "legacy_low"
            target[2] = _sample_range(self.rng, CHALLENGE_LOW_Z_RANGE)
        else:
            self.current_target_category = "legacy_top"
            target[2] = _sample_range(self.rng, CHALLENGE_HIGH_Z_RANGE)

        return target

    def _clamp_target(self, target):
        target = np.asarray(target, dtype=np.float64).copy()
        distance = _norm(target)
        if distance > MAX_TARGET_DISTANCE:
            target *= MAX_TARGET_DISTANCE / distance
        return target

    def _ensure_target_clearance(self, target):
        """Push a sampled target away from the robot's current torso/hand.

        Fixed-world-frame target modes (categories/legacy) don't know where
        the robot has driven to, so without this a respawn can land inside
        the robot's body or right on its hand.
        """
        target = np.asarray(target, dtype=np.float64).copy()
        for reference_pos, min_clearance in (
            (self.torso_pos, MIN_TARGET_CLEARANCE_FROM_TORSO),
            (self.end_effector_pos, MIN_TARGET_CLEARANCE_FROM_HAND),
        ):
            offset = target - reference_pos
            distance = _norm(offset)
            if distance < min_clearance:
                direction = _unit(offset)
                if _norm(direction) < 1e-6:
                    direction = np.array([1.0, 0.0, 0.0])
                target = reference_pos + direction * min_clearance
        return target

    def _reset_target_motion(self):
        if not self.moving_target:
            self.target_velocity[:] = 0.0
            return

        y_direction = float(self.rng.choice([-1.0, 1.0]))
        self.target_velocity = np.array(
            [
                _sample_range(self.rng, MOVING_TARGET_X_SPEED_RANGE),
                y_direction * _sample_range(self.rng, MOVING_TARGET_Y_SPEED_RANGE),
                0.0,
            ],
            dtype=np.float64,
        ) * self.target_speed_factor

    def _move_target(self, dt):
        if not self.moving_target:
            return

        target = self.model.body_pos[self.target_body_id, :3].copy()
        target += self.target_velocity * dt

        if self.current_target_category_def is not None:
            motion_bounds = (
                (0, self.selection_x_range),
                (1, self.selection_y_range),
            )
        elif self.target_mode == "random":
            # "random" targets are placed anywhere in the full arena; clamping
            # their drift to the narrow legacy box below would snap them back
            # next to the robot's spawn point regardless of where the target
            # (or the robot) actually is.
            motion_bounds = ((0, RANDOM_ARENA_X_RANGE), (1, RANDOM_ARENA_Y_RANGE))
        else:
            motion_bounds = ((0, MOVING_TARGET_X_RANGE), (1, MOVING_TARGET_Y_RANGE))

        for axis, bounds in motion_bounds:
            if target[axis] < bounds[0]:
                target[axis] = bounds[0]
                self.target_velocity[axis] = abs(self.target_velocity[axis])
            elif target[axis] > bounds[1]:
                target[axis] = bounds[1]
                self.target_velocity[axis] = -abs(self.target_velocity[axis])

        self.model.body_pos[self.target_body_id, :3] = self._clamp_target(target)
