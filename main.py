import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_punch.xml"

LINK_1_LENGTH = 0.3
LINK_2_LENGTH = 0.3
YAW_MIN = -0.9
YAW_MAX = 0.9
SHOULDER_MIN = -1.4
SHOULDER_MAX = 1.4
ELBOW_MIN = 0.05
ELBOW_MAX = 2.45
LOW_GUARD_POSE = (0.0, 0.75, 1.0)
TARGET_TOLERANCE = 0.035
MIN_PUNCH_SPEED = 1.0
TARGET_MOVE_STEP = 0.025
MAX_TARGET_DISTANCE = LINK_1_LENGTH + LINK_2_LENGTH - 0.01
MAX_JOINT_COMMAND_SPEED = 0.75

KEY_R = ord("R")
KEY_LOWER_R = ord("r")
KEY_Q = ord("Q")
KEY_W = ord("W")
KEY_E = ord("E")
KEY_A = ord("A")
KEY_S = ord("S")
KEY_D = ord("D")
KEY_LOWER_Q = ord("q")
KEY_LOWER_W = ord("w")
KEY_LOWER_E = ord("e")
KEY_LOWER_A = ord("a")
KEY_LOWER_S = ord("s")
KEY_LOWER_D = ord("d")
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_DOWN = 264
KEY_UP = 265


def named_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id == -1:
        raise RuntimeError(f"Could not find {object_type} named '{name}' in {MODEL_PATH}")
    return object_id


def clamp(value, lower, upper):
    return max(lower, min(value, upper))


def move_toward(current, target, max_step):
    error = target - current
    if abs(error) <= max_step:
        return target
    return current + math.copysign(max_step, error)


def solve_vertical_2r_ik(target_xz):
    """Return joint angles for a two-link arm reaching a target in the XZ plane."""
    x, z = target_xz
    distance_sq = x * x + z * z
    original_distance = math.sqrt(distance_sq)
    min_distance = 1e-6
    max_distance = LINK_1_LENGTH + LINK_2_LENGTH - 1e-6
    distance = clamp(original_distance, min_distance, max_distance)

    if distance != original_distance:
        scale = distance / max(original_distance, min_distance)
        x *= scale
        z *= scale
        distance_sq = x * x + z * z

    cos_joint2 = (
        distance_sq - LINK_1_LENGTH**2 - LINK_2_LENGTH**2
    ) / (2.0 * LINK_1_LENGTH * LINK_2_LENGTH)
    cos_joint2 = clamp(cos_joint2, -1.0, 1.0)

    elbow_bend = -math.acos(cos_joint2)
    shoulder_angle = math.atan2(z, x) - math.atan2(
        LINK_2_LENGTH * math.sin(elbow_bend),
        LINK_1_LENGTH + LINK_2_LENGTH * math.cos(elbow_bend),
    )

    return (
        clamp(-shoulder_angle, SHOULDER_MIN, SHOULDER_MAX),
        clamp(-elbow_bend, ELBOW_MIN, ELBOW_MAX),
    )


def solve_arm_ik(target_xyz):
    x, y, z = target_xyz
    yaw = clamp(math.atan2(y, x), YAW_MIN, YAW_MAX)
    forward_distance = math.sqrt(x * x + y * y)
    shoulder_pitch, elbow = solve_vertical_2r_ik((forward_distance, z))
    return yaw, shoulder_pitch, elbow


def distance_between_sites(data, first_site_id, second_site_id):
    delta = data.site_xpos[first_site_id] - data.site_xpos[second_site_id]
    return float(math.sqrt(delta.dot(delta)))


def norm(vector):
    return float(math.sqrt(vector.dot(vector)))


def set_guard_pose(data, arm_qpos_adr, arm_actuator_ids):
    data.qpos[arm_qpos_adr] = LOW_GUARD_POSE
    data.qvel[:] = 0.0
    data.ctrl[arm_actuator_ids] = LOW_GUARD_POSE


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    shoulder_yaw_actuator_id = named_id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "shoulder_yaw_position"
    )
    shoulder_pitch_actuator_id = named_id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint1_position"
    )
    elbow_actuator_id = named_id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint2_position"
    )
    shoulder_yaw_joint_id = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_yaw")
    shoulder_pitch_joint_id = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1")
    elbow_joint_id = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint2")
    end_effector_site_id = named_id(
        model, mujoco.mjtObj.mjOBJ_SITE, "end_effector"
    )
    target_site_id = named_id(model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
    target_body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "target")

    arm_qpos_adr = [
        model.jnt_qposadr[shoulder_yaw_joint_id],
        model.jnt_qposadr[shoulder_pitch_joint_id],
        model.jnt_qposadr[elbow_joint_id],
    ]
    arm_actuator_ids = [
        shoulder_yaw_actuator_id,
        shoulder_pitch_actuator_id,
        elbow_actuator_id,
    ]

    reached_target = False
    previous_end_effector_pos = None
    commanded_joint_targets = list(LOW_GUARD_POSE)

    def move_target(dx, dy, dz):
        nonlocal reached_target

        model.body_pos[target_body_id, 0] += dx
        model.body_pos[target_body_id, 1] += dy
        model.body_pos[target_body_id, 2] += dz

        target_xyz = model.body_pos[target_body_id, :3]
        distance = math.sqrt(float(target_xyz.dot(target_xyz)))
        if distance > MAX_TARGET_DISTANCE:
            target_xyz *= MAX_TARGET_DISTANCE / distance

        reached_target = False
        mujoco.mj_forward(model, data)
        print(
            "Target moved to "
            f"x={model.body_pos[target_body_id, 0]:.3f}, "
            f"y={model.body_pos[target_body_id, 1]:.3f}, "
            f"z={model.body_pos[target_body_id, 2]:.3f}"
        )

    def reset():
        nonlocal reached_target, previous_end_effector_pos, commanded_joint_targets
        mujoco.mj_resetData(model, data)
        set_guard_pose(data, arm_qpos_adr, arm_actuator_ids)
        commanded_joint_targets = list(LOW_GUARD_POSE)
        mujoco.mj_forward(model, data)
        reached_target = False
        previous_end_effector_pos = data.site_xpos[end_effector_site_id].copy()
        print("Simulation reset. Moving arm toward target...")

    def key_callback(keycode):
        if keycode in (KEY_R, KEY_LOWER_R):
            reset()
        elif keycode in (KEY_UP, KEY_W, KEY_LOWER_W):
            move_target(0.0, 0.0, TARGET_MOVE_STEP)
        elif keycode in (KEY_DOWN, KEY_S, KEY_LOWER_S):
            move_target(0.0, 0.0, -TARGET_MOVE_STEP)
        elif keycode in (KEY_LEFT, KEY_A, KEY_LOWER_A):
            move_target(0.0, TARGET_MOVE_STEP, 0.0)
        elif keycode in (KEY_RIGHT, KEY_D, KEY_LOWER_D):
            move_target(0.0, -TARGET_MOVE_STEP, 0.0)
        elif keycode in (KEY_Q, KEY_LOWER_Q):
            move_target(-TARGET_MOVE_STEP, 0.0, 0.0)
        elif keycode in (KEY_E, KEY_LOWER_E):
            move_target(TARGET_MOVE_STEP, 0.0, 0.0)

    print(
        "Arm target demo\n"
        "  The controller moves the arm tip toward the yellow punch target.\n"
        "  W/S or Up/Down: move target height\n"
        "  A/D or Left/Right: move target sideways\n"
        "  Q/E: move target backward/forward\n"
        "  R: reset simulation\n"
    )

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        set_guard_pose(data, arm_qpos_adr, arm_actuator_ids)
        mujoco.mj_forward(model, data)
        previous_end_effector_pos = data.site_xpos[end_effector_site_id].copy()

        while viewer.is_running():
            step_start = time.time()
            start_end_effector_pos = previous_end_effector_pos.copy()
            target_position = data.site_xpos[target_site_id].copy()
            joint_targets = solve_arm_ik(target_position)
            target_direction = target_position - start_end_effector_pos
            direction_norm = norm(target_direction)
            if direction_norm > 1e-6:
                target_direction /= direction_norm

            max_joint_step = MAX_JOINT_COMMAND_SPEED * model.opt.timestep
            for joint_index, joint_target in enumerate(joint_targets):
                commanded_joint_targets[joint_index] = move_toward(
                    commanded_joint_targets[joint_index],
                    joint_target,
                    max_joint_step,
                )

            data.ctrl[shoulder_yaw_actuator_id] = commanded_joint_targets[0]
            data.ctrl[shoulder_pitch_actuator_id] = commanded_joint_targets[1]
            data.ctrl[elbow_actuator_id] = commanded_joint_targets[2]

            mujoco.mj_step(model, data)
            viewer.sync()

            end_effector_pos = data.site_xpos[end_effector_site_id].copy()
            end_effector_velocity = (
                end_effector_pos - previous_end_effector_pos
            ) / model.opt.timestep
            previous_end_effector_pos = end_effector_pos

            distance_to_target = distance_between_sites(
                data, end_effector_site_id, target_site_id
            )
            if not reached_target and distance_to_target <= TARGET_TOLERANCE:
                reached_target = True
                punch_speed = max(float(end_effector_velocity.dot(target_direction)), 0.0)
                result = "PUNCH HIT" if punch_speed >= MIN_PUNCH_SPEED else "Touch, but too slow"
                print(
                    f"{result} at {data.time:.2f}s "
                    f"(distance {distance_to_target:.3f} m, "
                    f"impact speed {punch_speed:.2f} m/s)."
                )

            elapsed = time.time() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
