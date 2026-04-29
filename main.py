import time
from pathlib import Path

import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "humanoid_punch.xml"

LOW_GUARD_POSE = (0.109, -0.067, -0.7)
WHEEL_STOP = (0.0, 0.0)

KEY_R = ord("R")
KEY_LOWER_R = ord("r")
KEY_SPACE = 32


def named_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id == -1:
        raise RuntimeError(f"Could not find {object_type} named '{name}' in {MODEL_PATH}")
    return object_id


def print_pose(data, arm_qpos_adr, wheel_qvel_adr):
    pose = data.qpos[arm_qpos_adr]
    wheel_velocity = data.qvel[wheel_qvel_adr]
    print(
        "Pose | "
        f"yaw={pose[0]: .3f} rad, "
        f"shoulder={pose[1]: .3f} rad, "
        f"elbow={pose[2]: .3f} rad, "
        f"left_wheel={wheel_velocity[0]: .3f} rad/s, "
        f"right_wheel={wheel_velocity[1]: .3f} rad/s"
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
    arm_qpos_adr = [model.jnt_qposadr[joint_id] for joint_id in arm_joint_ids]
    wheel_qvel_adr = [model.jnt_dofadr[joint_id] for joint_id in wheel_joint_ids]

    def reset():
        mujoco.mj_resetData(model, data)
        apply_guard_pose(data, arm_qpos_adr, arm_actuator_ids, wheel_actuator_ids)
        mujoco.mj_forward(model, data)
        print("Reset to guard pose with stopped wheels.")
        print_pose(data, arm_qpos_adr, wheel_qvel_adr)

    def key_callback(keycode):
        if keycode in (KEY_R, KEY_LOWER_R):
            reset()
        elif keycode == KEY_SPACE:
            print_pose(data, arm_qpos_adr, wheel_qvel_adr)

    print(
        "MuJoCo arm inspection mode\n"
        "  The model is not driven by main.py.\n"
        "  Use the MuJoCo control panel sliders to move the arm and wheel actuators.\n"
        "  R: reset to guard pose and stop wheels\n"
        "  Space: print current arm pose and wheel speeds\n"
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

            elapsed = time.time() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
