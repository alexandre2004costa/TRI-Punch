"""Shared helper to randomize each robot's starting spawn pose between episodes.

Without this, `env.reset()` always puts both robots back at the exact qpos
baked into the XML, so deterministic policies replay identically every time.
Call this right after `env.reset()` to nudge the starting position/yaw so
repeated episodes between the same two policies don't always play out the
same way.
"""

import mujoco
import numpy as np

SPAWN_JOINTS = ("root", "opponent_root")


def apply_spawn_jitter(env, rng, position_jitter, yaw_jitter_deg):
    """Nudge each robot's starting x/y position and yaw by a small random amount.

    Skips joints that don't exist in the loaded model (e.g. `opponent_root`
    when not in `multi_agent` mode), so it's safe to call regardless of mode.
    """
    if position_jitter <= 0 and yaw_jitter_deg <= 0:
        return
    for joint_name in SPAWN_JOINTS:
        joint_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id == -1:
            continue
        qpos_adr = env.model.jnt_qposadr[joint_id]

        if position_jitter > 0:
            env.data.qpos[qpos_adr] += rng.uniform(-position_jitter, position_jitter)
            env.data.qpos[qpos_adr + 1] += rng.uniform(-position_jitter, position_jitter)

        if yaw_jitter_deg > 0:
            yaw = np.deg2rad(rng.uniform(-yaw_jitter_deg, yaw_jitter_deg))
            delta_quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(delta_quat, np.array([0.0, 0.0, 1.0]), yaw)
            current_quat = env.data.qpos[qpos_adr + 3 : qpos_adr + 7].copy()
            new_quat = np.zeros(4)
            mujoco.mju_mulQuat(new_quat, delta_quat, current_quat)
            env.data.qpos[qpos_adr + 3 : qpos_adr + 7] = new_quat

    mujoco.mj_forward(env.model, env.data)
