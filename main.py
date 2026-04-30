import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_punch.xml"

LOW_GUARD_POSE = (0.109, -0.067, -0.7)
WHEEL_STOP = (0.0, 0.0)
PUNCH_RANGE_IDEAL = 0.52
PUNCH_RANGE_TOLERANCE = 0.08
FACE_TARGET_RADIUS = 0.085
GEOMETRY_PRINT_INTERVAL = 0.25
DISTANCE_PRINT_DELTA = 0.01
FACING_PRINT_DELTA = 0.03

KEY_R = ord("R")
KEY_LOWER_R = ord("r")
KEY_SPACE = 32


def named_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id == -1:
        raise RuntimeError(f"Could not find {object_type} named '{name}' in {MODEL_PATH}")
    return object_id


def norm(vector):
    return float(np.linalg.norm(vector))


def unit(vector):
    length = norm(vector)
    if length < 1e-8:
        return np.zeros_like(vector)
    return vector / length


def distance_to_sphere(point, center, radius):
    return max(0.0, norm(np.asarray(point) - np.asarray(center)) - radius)


def deadband_error(value, target, tolerance):
    return max(0.0, abs(float(value) - float(target)) - float(tolerance))


def reward_geometry(
    data,
    end_effector_site_id,
    target_site_id,
    punch_shoulder_body_id,
    torso_body_id,
):
    hand_pos = data.site_xpos[end_effector_site_id]
    target_pos = data.site_xpos[target_site_id]
    shoulder_pos = data.xpos[punch_shoulder_body_id]
    torso_pos = data.xpos[torso_body_id]
    torso_forward = data.xmat[torso_body_id].reshape(3, 3)[:, 0].copy()
    target_direction = target_pos - torso_pos
    torso_forward[2] = 0.0
    target_direction[2] = 0.0
    punch_range = norm(target_pos - shoulder_pos)
    return {
        "punch_range": punch_range,
        "range_error": deadband_error(
            punch_range,
            PUNCH_RANGE_IDEAL,
            PUNCH_RANGE_TOLERANCE,
        ),
        "hand_face_distance": distance_to_sphere(
            hand_pos,
            target_pos,
            FACE_TARGET_RADIUS,
        ),
        "facing_alignment": float(
            np.clip(np.dot(unit(torso_forward), unit(target_direction)), -1.0, 1.0)
        ),
    }


def format_reward_geometry(geometry):
    return (
        "Reward geometry | "
        f"punch_range={geometry['punch_range']:.3f} m, "
        f"ideal={PUNCH_RANGE_IDEAL:.3f} m +/- {PUNCH_RANGE_TOLERANCE:.3f} m, "
        f"range_error={geometry['range_error']:.3f} m, "
        f"hand_face_distance={geometry['hand_face_distance']:.3f} m, "
        f"facing_alignment={geometry['facing_alignment']:.3f}"
    )


def geometry_changed(previous, current):
    if previous is None:
        return True
    return (
        abs(current["punch_range"] - previous["punch_range"]) >= DISTANCE_PRINT_DELTA
        or abs(current["range_error"] - previous["range_error"]) >= DISTANCE_PRINT_DELTA
        or abs(current["hand_face_distance"] - previous["hand_face_distance"])
        >= DISTANCE_PRINT_DELTA
        or abs(current["facing_alignment"] - previous["facing_alignment"])
        >= FACING_PRINT_DELTA
    )


def print_pose(
    data,
    arm_qpos_adr,
    wheel_qvel_adr,
    end_effector_site_id,
    target_site_id,
    punch_shoulder_body_id,
    torso_body_id,
):
    pose = data.qpos[arm_qpos_adr]
    wheel_velocity = data.qvel[wheel_qvel_adr]
    geometry = reward_geometry(
        data,
        end_effector_site_id,
        target_site_id,
        punch_shoulder_body_id,
        torso_body_id,
    )
    print(
        "Pose | "
        f"yaw={pose[0]: .3f} rad, "
        f"shoulder={pose[1]: .3f} rad, "
        f"elbow={pose[2]: .3f} rad, "
        f"left_wheel={wheel_velocity[0]: .3f} rad/s, "
        f"right_wheel={wheel_velocity[1]: .3f} rad/s\n"
        f"{format_reward_geometry(geometry)}"
    )


def apply_guard_pose(data, arm_qpos_adr, arm_actuator_ids, wheel_actuator_ids):
    data.qpos[arm_qpos_adr] = LOW_GUARD_POSE
    data.qvel[:] = 0.0
    data.ctrl[arm_actuator_ids] = LOW_GUARD_POSE
    data.ctrl[wheel_actuator_ids] = WHEEL_STOP


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    arm_actuator_ids = [
        named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "shoulder_yaw_position"),
        named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint1_position"),
        named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint2_position"),
    ]
    wheel_actuator_ids = [
        named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_left_vel"),
        named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "wheel_right_vel"),
    ]
    arm_joint_ids = [
        named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_yaw"),
        named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1"),
        named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint2"),
    ]
    wheel_joint_ids = [
        named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_left_joint"),
        named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_right_joint"),
    ]
    end_effector_site_id = named_id(model, mujoco.mjtObj.mjOBJ_SITE, "end_effector")
    target_site_id = named_id(model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
    punch_shoulder_body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "punch_arm_right")
    torso_body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    arm_qpos_adr = [model.jnt_qposadr[joint_id] for joint_id in arm_joint_ids]
    wheel_qvel_adr = [model.jnt_dofadr[joint_id] for joint_id in wheel_joint_ids]
    last_auto_geometry = None
    last_auto_print_time = 0.0

    def print_current_pose():
        print_pose(
            data,
            arm_qpos_adr,
            wheel_qvel_adr,
            end_effector_site_id,
            target_site_id,
            punch_shoulder_body_id,
            torso_body_id,
        )

    def print_geometry_if_changed(force=False):
        nonlocal last_auto_geometry, last_auto_print_time
        now = time.time()
        geometry = reward_geometry(
            data,
            end_effector_site_id,
            target_site_id,
            punch_shoulder_body_id,
            torso_body_id,
        )
        if not force and now - last_auto_print_time < GEOMETRY_PRINT_INTERVAL:
            return
        if force or geometry_changed(last_auto_geometry, geometry):
            print(format_reward_geometry(geometry))
            last_auto_geometry = geometry
            last_auto_print_time = now

    def reset():
        nonlocal last_auto_geometry, last_auto_print_time
        mujoco.mj_resetData(model, data)
        apply_guard_pose(data, arm_qpos_adr, arm_actuator_ids, wheel_actuator_ids)
        mujoco.mj_forward(model, data)
        last_auto_geometry = None
        last_auto_print_time = 0.0
        print("Reset to guard pose with stopped wheels.")
        print_current_pose()
        last_auto_geometry = reward_geometry(
            data,
            end_effector_site_id,
            target_site_id,
            punch_shoulder_body_id,
            torso_body_id,
        )
        last_auto_print_time = time.time()

    def key_callback(keycode):
        if keycode in (KEY_R, KEY_LOWER_R):
            reset()
        elif keycode == KEY_SPACE:
            print_current_pose()

    print(
        "MuJoCo arm inspection mode\n"
        "  The model is not driven by main.py.\n"
        "  Use the MuJoCo control panel sliders to move the arm and wheel actuators.\n"
        "  R: reset to guard pose and stop wheels\n"
        "  Space: print current arm pose, wheel speeds, reward distance, and facing\n"
        "  Reward geometry also prints automatically when it changes.\n"
        "\n"
        "Visual guide:\n"
        "  Red rails = inside/medial side of the right arm\n"
        "  Cyan rails = outside/lateral side of the right arm\n"
    )

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        reset()

        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            print_geometry_if_changed()

            elapsed = time.time() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
