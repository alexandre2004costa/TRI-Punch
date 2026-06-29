from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_punch.xml"
MULTI_MODEL_PATH = ROOT / "humanoid_punch_multi.xml"  # NOVO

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
ACTION_RATE_PENALTY_COEF = 0.03
QVEL_SAFETY_PENALTY_COEF = 0.05
TORQUE_SAFETY_PENALTY_COEF = 3e-4

MAX_REACH = 0.76
PUNCH_RANGE_IDEAL = 0.46
PUNCH_RANGE_TOLERANCE = 0.02
PUNCH_RANGE_MAX_ERROR = 0.25
FACING_ALIGNMENT_MAX_ERROR = 2.0
FACE_TARGET_RADIUS = 0.085
MIN_PUNCH_SPEED = 1.0
MAX_FORCE_REWARD = 600.0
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
MAX_TARGET_DISTANCE = 1.05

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
    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path=MODEL_PATH,
        episode_steps=180,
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
        kamikaze=False, 
        defense_mode=False,
        multi_agent=False,
        opp_model_path=None  # <--- É OBRIGATÓRIO ADICIONAR ISTO AQUI!
    ):
        self.multi_agent = multi_agent
        
        if self.multi_agent:
            from stable_baselines3 import PPO
            import os
            
            if opp_model_path is None:
                opp_model_path = os.path.join(str(ROOT), "models", "different_targets.zip")
                
            if not os.path.exists(opp_model_path):
                 print(f"[AVISO] O modelo {opp_model_path} não foi encontrado.")
                 self.opponent_policy = None
            else:
                 self.opponent_policy = PPO.load(opp_model_path, device="cpu")
                 
        self.kamikaze = kamikaze
        self.defense_mode = defense_mode
        # ESCOLHER O FICHEIRO XML BASEADO NA FLAG
        xml_to_load = MULTI_MODEL_PATH if self.multi_agent else model_path
        self.model = mujoco.MjModel.from_xml_path(str(xml_to_load))
        self.data = mujoco.MjData(self.model)
        self.episode_steps = episode_steps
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

        # ====================================================
        # INICIALIZAÇÃO MULTI-AGENT (IDs do Adversário)
        # ====================================================
        if self.multi_agent:
            # Atuadores (Motores) do Adversário
            self.opp_arm_actuator_ids = np.array([
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_shoulder_yaw_position"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_joint1_position"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_joint2_position"),
            ], dtype=np.int32)
            
            self.opp_wheel_actuator_ids = np.array([
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_wheel_left_vel"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_wheel_right_vel"),
            ], dtype=np.int32)

            # Articulações (Joints) do Adversário
            self.opp_arm_joint_ids = np.array([
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "opponent_shoulder_yaw"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "opponent_joint1"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "opponent_joint2"),
            ], dtype=np.int32)

            # Juntas das rodas do adversário (para ler a velocidade real via dof, não o id do atuador)
            self.opp_wheel_joint_ids = np.array([
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "opponent_wheel_left_joint"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "opponent_wheel_right_joint"),
            ], dtype=np.int32)
            self.opp_wheel_qvel_adr = np.array(
                [self.model.jnt_dofadr[joint_id] for joint_id in self.opp_wheel_joint_ids],
                dtype=np.int32,
            )

            self.opp_torso_body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "opponent_torso")
            self.opp_end_effector_site_id = _name_id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "opponent_end_effector"
            )
            self.hero_head_site_id = _name_id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "hero_head_site"
            )
            self.opp_vision_sensor_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SENSOR, "opponent_vision_target_pos"
            )
            if self.opp_vision_sensor_id == -1:
                raise RuntimeError("Sensor 'opponent_vision_target_pos' não encontrado no XML!")

            # ATENÇÃO: No modo multi-agente, o "alvo" principal do Herói é a cabeça do Oponente!
            self.target_body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "opponent_head")
            
        else:
            # Comportamento Clássico (Alvo Flutuante)
            self.target_body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
            
        # ====================================================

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
        if self.multi_agent:
            self.opp_commanded = LOW_GUARD_POSE.copy()
            self.opp_wheel_command = WHEEL_STOP.copy()
            self.opp_torso_command = TORSO_CENTER
            self.opp_previous_end_effector_pos = np.zeros(3, dtype=np.float64)
            self.opp_max_windup_speed = 0.0
        self.previous_end_effector_pos = np.zeros(3, dtype=np.float64)
        self.previous_action = np.zeros(self.action_size, dtype=np.float64)
        self.steps = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.max_arm_qvel = 0.0
        self.max_arm_torque = 0.0
        self.best_distance = float("inf")
        self.target_velocity = np.zeros(3, dtype=np.float64)
        self.current_target_category = "manual"
        self.current_target_category_def = None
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

        # ==========================================
        # MULTI-AGENT: Reset do Oponente
        # ==========================================
        if self.multi_agent:
            self.opp_commanded = LOW_GUARD_POSE.copy()
            self.opp_wheel_command = WHEEL_STOP.copy()
            
            # Reset suave das juntas e velocidades do oponente
            for i, joint_id in enumerate(self.opp_arm_joint_ids):
                qpos_adr = self.model.jnt_qposadr[joint_id]
                qvel_adr = self.model.jnt_dofadr[joint_id]
                self.data.qpos[qpos_adr] = LOW_GUARD_POSE[i]
                self.data.qvel[qvel_adr] = 0.0
                
            self.data.qvel[self.opp_wheel_qvel_adr] = 0.0

            self.data.ctrl[self.opp_arm_actuator_ids] = self.opp_commanded
            self.data.ctrl[self.opp_wheel_actuator_ids] = self.opp_wheel_command

        # Só posicionamos o alvo magicamente se não estivermos no modo multi-agent
        if not self.multi_agent:
            if target is None:
                target = self._sample_target() if self.randomize_target else None
            if target is not None:
                self.model.body_pos[self.target_body_id, :3] = self._clamp_target(target)
        self._reset_target_motion()

        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.max_arm_qvel = 0.0
        self.max_arm_torque = 0.0
        self.previous_action = np.zeros(self.action_size, dtype=np.float64)
        self.previous_end_effector_pos = self.end_effector_pos.copy()
        if self.multi_agent:
            self.opp_max_windup_speed = 0.0
            self.opp_previous_end_effector_pos = self.opp_end_effector_pos.copy()
        self.best_distance = self.distance_to_target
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
        start_pos = self.end_effector_pos.copy()
        target_pos = self.target_pos.copy()
        direction_to_target = _unit(target_pos - start_pos)
        previous_distance = self.distance_to_face(start_pos)
        previous_punch_range = self.punch_range_distance
        previous_range_error = self._punch_range_error(previous_punch_range)
        previous_facing_score = self.facing_target_score

        if self.multi_agent:
            opp_start_pos = self.opp_end_effector_pos.copy()
            opp_target_pos = self.hero_head_pos.copy()
            opp_direction_to_target = _unit(opp_target_pos - opp_start_pos)
            opp_previous_distance = self.opp_distance_to_target

        self.commanded += arm_action * self.max_command_speed * self.action_dt
        self.commanded = np.clip(self.commanded, JOINT_LOW, JOINT_HIGH)
        self.wheel_command = wheel_action * MAX_WHEEL_SPEED
        self.torso_command += torso_action * MAX_TORSO_SPEED * self.action_dt
        self.torso_command = float(np.clip(self.torso_command, TORSO_LOW, TORSO_HIGH))
        self.data.ctrl[self.arm_actuator_ids] = self.commanded
        self.data.ctrl[self.wheel_actuator_ids] = self.wheel_command
        if self.torso_actuator_id is not None:
            self.data.ctrl[self.torso_actuator_id] = self.torso_command

        # ==========================================
        # MULTI-AGENT: Ações do Oponente (O Fantasma)
        # ==========================================
        if self.multi_agent:
            opp_action = np.zeros(self.action_size, dtype=np.float64)
            
            # Se carregámos um modelo válido, pedimos a ação à rede neuronal
            if hasattr(self, 'opponent_policy') and self.opponent_policy is not None:
                # 1. Capturar o estado do mundo na perspetiva do Oponente
                opp_obs = self._get_opponent_observation()
                # 2. Pedir ao modelo (Fantasma) qual a melhor ação
                action_tuple, _ = self.opponent_policy.predict(opp_obs, deterministic=True)
                opp_action = np.asarray(action_tuple, dtype=np.float64)
            else:
                # Fallback: Se não houver modelo, movimentos espasmódicos
                opp_arm_action = self.rng.uniform(-0.6, 0.6, size=3)
                opp_wheel_action = self.rng.uniform(-0.3, 0.3, size=2)
                opp_action = np.concatenate([opp_arm_action, opp_wheel_action])

            # Processar a ação do oponente
            opp_action = np.clip(opp_action, -1.0, 1.0)
            opp_arm_action = opp_action[0:3]
            opp_wheel_action = opp_action[3:5] if self.control_wheels else WHEEL_STOP

            self.opp_commanded += opp_arm_action * self.max_command_speed * self.action_dt
            self.opp_commanded = np.clip(self.opp_commanded, JOINT_LOW, JOINT_HIGH)
            self.opp_wheel_command = opp_wheel_action * MAX_WHEEL_SPEED

            self.data.ctrl[self.opp_arm_actuator_ids] = self.opp_commanded
            self.data.ctrl[self.opp_wheel_actuator_ids] = self.opp_wheel_command

        contact_hit = False
        body_hit = False
        contact_force = 0.0
        for _ in range(self.frame_skip):
            self._move_target(self.model.opt.timestep)
            mujoco.mj_step(self.model, self.data)
            
            # ATUALIZADO: Agora recebemos 3 valores da função de contacto
            step_contact_hit, step_contact_force, step_body_hit = self._target_contact()
            contact_hit = contact_hit or step_contact_hit
            body_hit = body_hit or step_body_hit
            contact_force = max(contact_force, step_contact_force)

        self.steps += 1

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

        if self.steps < 55 and previous_distance > 0.12:
            self.max_windup_speed = max(self.max_windup_speed, windup_speed)

        if self.multi_agent:
            opp_end_pos = self.opp_end_effector_pos.copy()
            opp_end_velocity = (opp_end_pos - opp_start_pos) / self.action_dt
            opp_forward_speed = float(np.dot(opp_end_velocity, opp_direction_to_target))
            opp_windup_speed = max(-opp_forward_speed, 0.0)
            if self.steps < 55 and opp_previous_distance > 0.12:
                self.opp_max_windup_speed = max(self.opp_max_windup_speed, opp_windup_speed)
            self.opp_previous_end_effector_pos = opp_end_pos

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
            if ext_deg <= 160.0:
                reward -= 0.02 * ext_deg
            else:
                reward -= 3.2 + 0.25 * (ext_deg - 160.0)

        self.max_contact_force = max(self.max_contact_force, contact_force)

        # ATUALIZADO: Lógica de Terminação e Recompensas Defensivas
        hit = contact_hit
        
        # REMOVIDA A IMUNIDADE: Se o alvo tocou no corpo, doeu! (mesmo que o robô também tenha tocado)
        body_damaged = self.defense_mode and body_hit
        
        terminated = hit or body_damaged
        timed_out = self.steps >= self.episode_steps
        truncated = timed_out

        # Corpo magoado (defense_mode) anula qualquer tentativa de ataque nesse frame.
        if body_damaged:
            # Penalização BRUTAL. O robô tem de ter pânico de deixar o alvo aproximar-se do corpo.
            reward -= 100.0

        elif hit:
            reward += 20.0
            reward += 10.0 * punch_speed
            reward += 3.0 * self.max_windup_speed
            reward += 5.0 * facing_score

            if distance > 0.12 or facing_score < 0.5:
                reward -= 15.0

            if punch_speed >= MIN_PUNCH_SPEED and facing_score >= 0.5:
                reward += 0.01 * min(contact_force, MAX_FORCE_REWARD)

            if punch_speed < MIN_PUNCH_SPEED:
                reward -= 10.0
            if self.defense_mode:
                reward += 15.0  # Bónus limpo por intercetar o alvo longe do corpo

            if facing_score < 0.5:
                reward -= 5.0 * (0.5 - facing_score)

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
        info["body_damaged"] = body_damaged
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
            "hand_pos": self.end_effector_pos.copy(), 
            "arm_joints": self.data.qpos[self.qpos_adr].copy(), 
            "target_category": self.current_target_category,
            "max_arm_qvel": self.max_arm_qvel,
            "max_arm_torque": self.max_arm_torque,
            "arm_qvel_safety_limit": ARM_QVEL_SAFETY_LIMIT.copy(),
            "arm_torque_safety_limit": ARM_TORQUE_SAFE_FRACTION
            * self.arm_actuator_force_limit.copy(),
        }

    def _target_contact(self):
        contact_hit = False
        body_hit = False # NOVO: Detetar colisões com o corpo
        max_normal_force = 0.0

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            
            # Verificar se o alvo está envolvido na colisão
            is_target = (geom1 in self.target_contact_geom_ids) or (geom2 in self.target_contact_geom_ids)
            if not is_target:
                continue

            # Verificar se a colisão é com a luva/punho
            is_glove = (geom1 == self.punch_hand_geom_id) or (geom2 == self.punch_hand_geom_id)

            if is_glove:
                contact_hit = True
                force = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(self.model, self.data, contact_index, force)
                max_normal_force = max(max_normal_force, abs(float(force[0])))
            elif self.defense_mode:
                # Se o alvo chocou mas não foi com a luva, foi com o corpo!
                body_hit = True

        return contact_hit, max_normal_force, body_hit

    @property
    def target_pos(self):
        return self.data.site_xpos[self.target_site_id].copy()

    @property
    def end_effector_pos(self):
        return self.data.site_xpos[self.end_effector_site_id].copy()

    @property
    def opp_end_effector_pos(self):
        return self.data.site_xpos[self.opp_end_effector_site_id].copy()

    @property
    def hero_head_pos(self):
        return self.data.site_xpos[self.hero_head_site_id].copy()

    @property
    def opp_distance_to_target(self):
        return _distance_to_sphere(self.opp_end_effector_pos, self.hero_head_pos, FACE_TARGET_RADIUS)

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

    @property
    def observation(self):
        adr = self.model.sensor_adr[self.vision_sensor_id]
        dim = self.model.sensor_dim[self.vision_sensor_id]
        
        sensor_relative_pos = self.data.sensordata[adr : adr + dim].copy()
        
        end_velocity = (
            self.end_effector_pos - self.previous_end_effector_pos
        ) / max(self.action_dt, 1e-8)
        
        qpos_norm = (self.data.qpos[self.qpos_adr] - JOINT_CENTER) / JOINT_HALF_RANGE
        command_norm = (self.commanded - JOINT_CENTER) / JOINT_HALF_RANGE
        wheel_velocity_norm = self.data.qvel[self.wheel_qvel_adr] / MAX_WHEEL_SPEED
        wheel_command_norm = self.wheel_command / MAX_WHEEL_SPEED
        
        return np.concatenate(
            [
                qpos_norm,
                0.15 * self.data.qvel[self.qvel_adr],
                command_norm,
                wheel_velocity_norm,
                wheel_command_norm,
                sensor_relative_pos / MAX_REACH, 
                self.end_effector_pos / MAX_REACH,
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


    def _get_opponent_observation(self):
        """Observação do oponente (tamanho 26), espelhando exatamente a
        propriedade `observation` do herói: mesmo sensor de câmara (mas
        invertido, via `opponent_vision_target_pos`), mesma posição real da
        mão (via `opponent_end_effector`), mesma velocidade real da mão, e o
        mesmo wind-up real (não valores fixos/aproximados)."""
        opp_qpos = self.data.qpos[self.model.jnt_qposadr[self.opp_arm_joint_ids]]
        opp_qvel = self.data.qvel[self.model.jnt_dofadr[self.opp_arm_joint_ids]]
        opp_wheel_vel = self.data.qvel[self.opp_wheel_qvel_adr]

        qpos_norm = (opp_qpos - JOINT_CENTER) / JOINT_HALF_RANGE
        command_norm = (self.opp_commanded - JOINT_CENTER) / JOINT_HALF_RANGE
        wheel_velocity_norm = opp_wheel_vel / MAX_WHEEL_SPEED
        wheel_command_norm = self.opp_wheel_command / MAX_WHEEL_SPEED

        adr = self.model.sensor_adr[self.opp_vision_sensor_id]
        dim = self.model.sensor_dim[self.opp_vision_sensor_id]
        sensor_relative_pos = self.data.sensordata[adr : adr + dim].copy()

        opp_hand_pos = self.opp_end_effector_pos
        opp_end_velocity = (
            opp_hand_pos - self.opp_previous_end_effector_pos
        ) / max(self.action_dt, 1e-8)

        dist_to_hero = self.opp_distance_to_target

        return np.concatenate(
            [
                qpos_norm,
                0.15 * opp_qvel,
                command_norm,
                wheel_velocity_norm,
                wheel_command_norm,
                sensor_relative_pos / MAX_REACH,
                opp_hand_pos / MAX_REACH,
                0.20 * opp_end_velocity,
                np.array(
                    [
                        dist_to_hero / MAX_REACH,
                        self.steps / self.episode_steps,
                        self.opp_max_windup_speed / 5.0,
                        1.0,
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

    def _reset_target_motion(self):
        # NOVO: No modo multi-agent, não há alvo mágico voador
        if self.multi_agent:
            return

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
        # NOVO: No modo multi-agent, o oponente move-se com os motores, não por teletransporte
        if self.multi_agent:
            return

        if not self.moving_target:
            return

        target = self.model.body_pos[self.target_body_id, :3].copy()

        # ATUALIZADO: Lógica Kamikaze
        if self.kamikaze:
            robot_pos = self.torso_pos.copy()
            # Calcular vetor direção do alvo para o peito do robô
            direction = robot_pos - target
            direction[2] = 0.0 # Ignorar a altura (Z) para o alvo não afundar no chão
            distance = _norm(direction)
            
            if distance > 0.05:
                direction = direction / distance
                # O multiplicador 2.0 faz com que o alvo seja agressivo
                self.target_velocity = direction * (2.0 * self.target_speed_factor)
                
            target += self.target_velocity * dt
            
        else:
            # Lógica original de ricochete nas bordas
            target += self.target_velocity * dt

            if self.current_target_category_def is None:
                motion_bounds = ((0, MOVING_TARGET_X_RANGE), (1, MOVING_TARGET_Y_RANGE))
            else:
                motion_bounds = (
                    (0, self.selection_x_range),
                    (1, self.selection_y_range),
                )

            for axis, bounds in motion_bounds:
                if target[axis] < bounds[0]:
                    target[axis] = bounds[0]
                    self.target_velocity[axis] = abs(self.target_velocity[axis])
                elif target[axis] > bounds[1]:
                    target[axis] = bounds[1]
                    self.target_velocity[axis] = -abs(self.target_velocity[axis])

        self.model.body_pos[self.target_body_id, :3] = self._clamp_target(target)