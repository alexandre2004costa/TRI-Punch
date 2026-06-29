from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
import time
import random
import os
import torch


# Limitar drasticamente as threads do CPU para evitar o "Thread Thrashing"
# quando tens dezenas de ambientes a correr em paralelo.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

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
PUNCH_RANGE_TOLERANCE = 0.04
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
        episode_steps=1000,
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
                 # <--- ADICIONAR O SEMÁFORO AQUI --->
                 # Faz os 64 ambientes esperarem um tempo aleatório entre 0 e 5 segundos
                 # Assim carregam o ficheiro um de cada vez, sem encravar o disco/memória!
                 time.sleep(random.uniform(0.1, 5.0))
                 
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

        self.action_size = 6 # 3 para o direito, 3 para o esquerdo
        if self.control_wheels:
            self.action_size += 2
        if self.control_torso:
            self.action_size += 1
        self.observation_size = 29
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

        self.left_arm_actuator_ids = np.array([
            _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hold_shoulder1_left"),
            _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hold_shoulder2_left"),
            _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "hold_elbow_left"),
            ], 
            dtype=np.int32
        )

        self.left_commanded = LOW_GUARD_POSE.copy()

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
            
            self.opp_left_arm_actuator_ids = np.array([
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_hold_shoulder1_left"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_hold_shoulder2_left"),
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "opponent_hold_elbow_left"),
            ], dtype=np.int32)
            
            self.opp_left_commanded = LOW_GUARD_POSE.copy()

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

            self.opp_torso_body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "opponent_torso")
            
            # ATENÇÃO: No modo multi-agente, o "alvo" principal do Herói é a cabeça do Oponente!
            self.target_body_id = _name_id(self.model, mujoco.mjtObj.mjOBJ_BODY, "opponent_head")

            self.opp_end_effector_site_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, "opponent_end_effector"
                )
            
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
        self.previous_end_effector_pos = np.zeros(3, dtype=np.float64)
        self.previous_action = np.zeros(self.action_size, dtype=np.float64)
        self.steps = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.max_arm_qvel = 0.0
        self.max_arm_torque = 0.0
        self.hit_cooldown = 0
        self.damage_cooldown = 0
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
                
            for joint_id in self.opp_wheel_actuator_ids: # Assumindo que mapeiam para dof
                try:
                    qvel_adr = self.model.jnt_dofadr[joint_id]
                    self.data.qvel[qvel_adr] = 0.0
                except: pass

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
        self.hit_cooldown = 0
        self.damage_cooldown = 0
        self.max_windup_speed = 0.0
        self.max_contact_force = 0.0
        self.max_arm_qvel = 0.0
        self.max_arm_torque = 0.0
        self.previous_action = np.zeros(self.action_size, dtype=np.float64)
        self.previous_end_effector_pos = self.end_effector_pos.copy()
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

        # NOVO: Ações do braço esquerdo
        left_arm_action = action[action_index : action_index + 3]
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

        self.commanded += arm_action * self.max_command_speed * self.action_dt
        self.commanded = np.clip(self.commanded, JOINT_LOW, JOINT_HIGH)
        self.left_commanded += left_arm_action * self.max_command_speed * self.action_dt
        self.left_commanded = np.clip(self.left_commanded, JOINT_LOW, JOINT_HIGH)
        self.data.ctrl[self.left_arm_actuator_ids] = self.left_commanded

        MAX_WHEEL_ACCEL = 15.0  # Limite máximo de aceleração por segundo
        if not hasattr(self, 'wheel_command') or isinstance(self.wheel_command, (list, tuple)):
            self.wheel_command = np.zeros(2) # Garantir que existe como array Numpy
            
        self.wheel_command += wheel_action * MAX_WHEEL_ACCEL * self.action_dt
        self.wheel_command = np.clip(self.wheel_command, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)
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
                # Fallback: Se não houver modelo, movimentos espasmódicos (agora com 8 ações!)
                opp_arm_action = self.rng.uniform(-0.6, 0.6, size=3)
                opp_left_arm_action = self.rng.uniform(-0.6, 0.6, size=3) # Oponente agora também mexe o esquerdo
                opp_wheel_action = self.rng.uniform(-0.3, 0.3, size=2)
                opp_action = np.concatenate([opp_arm_action, opp_left_arm_action, opp_wheel_action])

            # Processar a ação do oponente
            opp_action = np.clip(opp_action, -1.0, 1.0)
            opp_arm_action = opp_action[0:3]
            opp_left_arm_action = opp_action[3:6]
            # Extrair as rodas corretamente no índice 6 a 8
            opp_wheel_action = opp_action[6:8] if self.control_wheels else WHEEL_STOP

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

        # ==========================================
        # VERIFICAÇÃO DE SAÚDE DA FÍSICA (ANTI-EXPLOSÃO)
        # ==========================================
        # Deteta NaNs, Infs E valores gigantescos (velocidades > 1000 são fisicamente impossíveis)
        qpos_is_bad = not np.isfinite(self.data.qpos).all() or np.max(np.abs(self.data.qpos)) > 1000.0
        qvel_is_bad = not np.isfinite(self.data.qvel).all() or np.max(np.abs(self.data.qvel)) > 1000.0
        
        if qpos_is_bad or qvel_is_bad:
            print("\n[🛡️ SEGURANÇA] Explosão Numérica evitada! A abortar ronda...", flush=True)
            
            # 1. Limpar a observação para não envenenar a rede neuronal
            safe_obs = np.zeros(self.observation_size, dtype=np.float32)
            
            # 2. Penalidade controlada (em vez de -10 mil milhões, damos apenas -50)
            safe_reward = -50.0 
            
            # 3. Forçar o fim do episódio IMEDIATO
            terminated = True
            truncated = True
            safe_info = {"timed_out": True}
            
            return safe_obs, safe_reward, terminated, truncated, safe_info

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

        reward = 0.0
        reward += 9.0 * progress
        reward -= 1.4 * distance
        reward += 3.0 * range_progress
        reward += 0.12 * range_score
        reward -= 0.45 * range_error
        reward += 0.8 * facing_progress
        reward += 0.10 * facing_score
        reward -= 0.12 * (1.0 - facing_score)
        reward += (0.05 + 0.16 * punch_setup_score) * punch_speed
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

        self.max_contact_force = max(self.max_contact_force, contact_force)

        # Atualizar os temporizadores de cooldown (se forem maiores que zero, subtrai 1)
        if self.hit_cooldown > 0:
            self.hit_cooldown -= 1
        if self.damage_cooldown > 0:
            self.damage_cooldown -= 1

        # Lógica Defensiva e Terminação
        hit = contact_hit
        body_damaged = self.defense_mode and body_hit

        # Penalizamos o duplo KO (para evitar ataques suicidas)
        if hit and body_damaged:
            hit = False 

        terminated = False # O combate continua sempre!
        timed_out = self.steps >= self.episode_steps
        truncated = timed_out

        # Se ele bloqueou com os braços (o alvo tocou nele, mas não no corpo)
        blocked = False
        if self.defense_mode and contact_force > 0 and not body_damaged and not hit:
            blocked = True

        # ---- NOVA LÓGICA COM COOLDOWN ----

        # Só sofre a penalização se não estiver em cooldown
        if body_damaged and self.damage_cooldown <= 0:
            reward -= 150.0  
            self.damage_cooldown = 50  # Fica imune a novas penalizações drásticas por 50 steps
            
        # Só ganha os pontos do soco se não estiver em cooldown
        elif hit and self.hit_cooldown <= 0: 
            if punch_speed >= MIN_PUNCH_SPEED:
                reward += 30.0
                reward += 10.0 * punch_speed 
                self.hit_cooldown = 50  # Impede de ganhar pontos repetidos por deixar a luva encostada
            else:
                reward -= 5.0
                self.hit_cooldown = 20  # Cooldown menor se foi apenas um esbarrão sem força
                
        if self.defense_mode:
            #if self.distance_to_target < 0.6:
            #    reward += 0.2
                
            if blocked and self.damage_cooldown <= 0: # Não faz spam de pontos de bloqueio
                reward += 20.0
                self.damage_cooldown = 30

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
        
        # 1. Descobrir onde está a mão do oponente
        if self.multi_agent and self.opp_end_effector_site_id != -1:
            opp_hand_pos = self.data.site_xpos[self.opp_end_effector_site_id].copy()
        else:
            # Fallback caso não seja multi-agent ou não encontre a mão
            opp_hand_pos = np.zeros(3) 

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
                # 2. ADICIONAR A MÃO DO OPONENTE AQUI
                opp_hand_pos / MAX_REACH, 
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
        """Calcula o vetor de observação (tamanho 26) para o Robô 2."""
        # 1. Posições e Velocidades das Articulações (Braço e Rodas) do Oponente
        opp_qpos = self.data.qpos[self.model.jnt_qposadr[self.opp_arm_joint_ids]]
        opp_qvel = self.data.qvel[self.model.jnt_dofadr[self.opp_arm_joint_ids]]
        opp_wheel_vel = self.data.qvel[self.model.jnt_dofadr[self.opp_wheel_actuator_ids]] # Assumindo que wheel_actuator ids são mapeados para joints
        
        qpos_norm = (opp_qpos - JOINT_CENTER) / JOINT_HALF_RANGE
        command_norm = (self.opp_commanded - JOINT_CENTER) / JOINT_HALF_RANGE
        wheel_velocity_norm = opp_wheel_vel / MAX_WHEEL_SPEED
        wheel_command_norm = self.opp_wheel_command / MAX_WHEEL_SPEED
        
        # 2. Dados Relativos ao Alvo (O Alvo do Oponente é o Herói)
        # O Herói está na posição do torso: self.torso_pos
        # O Oponente está em: self.data.xpos[self.opp_torso_body_id]
        hero_pos = self.torso_pos.copy()
        opp_pos = self.data.xpos[self.opp_torso_body_id].copy()
        
        # Sensor Relativo: Um vetor muito simples entre oponente e herói
        sensor_relative_pos = hero_pos - opp_pos
        
        # 1. CORRIGIR A MÃO DO OPONENTE: Usar a posição real
        if self.opp_end_effector_site_id != -1:
            opp_hand_pos = self.data.site_xpos[self.opp_end_effector_site_id].copy()
        else:
            opp_hand_pos = opp_pos + np.array([-0.3, 0, 0]) 

        # 2. OBTER A MÃO DO HERÓI (O perigo real)
        hero_hand_pos = self.end_effector_pos.copy()

        end_velocity = np.zeros(3) 
        dist_to_hero = _norm(sensor_relative_pos)
        
        obs = np.concatenate(
            [
                qpos_norm,
                0.15 * opp_qvel,
                command_norm,
                wheel_velocity_norm,
                wheel_command_norm,
                sensor_relative_pos / MAX_REACH, 
                opp_hand_pos / MAX_REACH,
                0.20 * end_velocity,
                # 3. ADICIONAR A MÃO DO HERÓI AO ARRAY DO OPONENTE
                hero_hand_pos / MAX_REACH,
                np.array(
                    [
                        dist_to_hero / MAX_REACH,
                        self.steps / self.episode_steps,
                        0.0, 
                        1.0,
                    ],
                    dtype=np.float64,
                ),
            ]
        ).astype(np.float32)
        
        return obs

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