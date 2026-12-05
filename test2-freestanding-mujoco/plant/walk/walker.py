"""Leg controller for a simulated Unitree H2 Plus in plain CPU MuJoCo.

Dependencies: mujoco, onnxruntime, numpy.

    from walker import Walker
    walker = Walker(model, data)               # policy.onnx + policy_spec.json next to this file
    # every 1/50 s (control tick), before stepping physics for 0.02 s:
    walker.step(vx, vy, wz)                    # writes the 12 leg actuator targets into data.ctrl

Everything is looked up by NAME in whatever model you pass in (extra joints such as
finger joints, free bodies and objects in the scene are fine):
  - joints: the 31 body joint names of H2_Plus.urdf (e.g. "left_hip_pitch_joint")
  - floating base: the free joint of the body named "pelvis"
  - leg actuators: by default "<joint name without _joint>" (e.g. "left_hip_pitch"), falling
    back to the joint name itself. Pass `actuator_names={joint_name: actuator_name}` (or a
    callable joint_name -> actuator_name) to override.
The leg actuators must be MuJoCo <position> actuators with the PD gains listed in
policy_spec.json (kp/kv/forcerange); the walker writes position targets (rad) into ctrl.
The upper body (waist, head, arms, fingers) is not touched: your code sets those targets.

Command frame: vx forward, vy left (m/s), wz yaw rate counter-clockwise (rad/s), all in
the pelvis heading frame. Commands with |(vx, vy, wz)| < 0.1 are treated as "stand still"
(as in training); commands are clipped to the trained ranges.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Mapping

import mujoco
import numpy as np
import onnxruntime as ort

_HERE = Path(__file__).resolve().parent


class Walker:
  def __init__(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy_path: str | Path | None = None,
    spec_path: str | Path | None = None,
    actuator_names: Mapping[str, str] | Callable[[str], str] | None = None,
    base_body: str = "pelvis",
  ):
    self.model, self.data = model, data
    if spec_path is None:  # WALKER_SPEC lets test harnesses swap policies without code changes
      spec_path = os.environ.get("WALKER_SPEC") or (_HERE / "policy_spec.json")
    spec_path = Path(spec_path)
    self.spec = spec = json.loads(spec_path.read_text())
    policy_path = Path(policy_path) if policy_path else spec_path.parent / spec["policy_file"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    self.session = ort.InferenceSession(str(policy_path), opts,
                                        providers=["CPUExecutionProvider"])
    self.input_name = self.session.get_inputs()[0].name
    self.output_name = self.session.get_outputs()[0].name

    # Body joints in policy order.
    self.joint_names: list[str] = spec["observation"]["joint_order"]
    self.default_pos = np.array([spec["default_joint_pos"][j] for j in self.joint_names])
    self.qadr = np.array([self._joint(j).qposadr[0] for j in self.joint_names])
    self.vadr = np.array([self._joint(j).dofadr[0] for j in self.joint_names])

    # Floating base.
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, base_body)
    if bid < 0:
      raise KeyError(f"body '{base_body}' not found")
    free = [j for j in range(model.body_jntadr[bid], model.body_jntadr[bid] + model.body_jntnum[bid])
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free:
      raise KeyError(f"body '{base_body}' has no free joint")
    self.base_qadr = model.jnt_qposadr[free[0]]
    self.base_vadr = model.jnt_dofadr[free[0]]

    # Leg actions.
    act = spec["action"]
    self.action_joints: list[str] = act["joint_order"]
    self.action_scale = np.asarray(act["scale"], dtype=np.float64) * np.ones(len(self.action_joints))
    self.action_offset = np.array([spec["default_joint_pos"][j] for j in self.action_joints])
    self.ctrl_ids = np.array([self._actuator(j, actuator_names) for j in self.action_joints])

    cmd = spec["command"]
    self.cmd_lo = np.array([cmd["ranges"]["lin_vel_x"][0], cmd["ranges"]["lin_vel_y"][0],
                            cmd["ranges"]["ang_vel_z"][0]])
    self.cmd_hi = np.array([cmd["ranges"]["lin_vel_x"][1], cmd["ranges"]["lin_vel_y"][1],
                            cmd["ranges"]["ang_vel_z"][1]])
    self.stand_threshold = cmd["stand_threshold"]
    self.control_dt = spec["timing"]["control_dt"]
    self.phase_period = spec["observation"]["phase_period_s"]
    self.obs_dim = spec["observation"]["dim"]
    self.reset()

  # ------------------------------------------------------------------ lookup helpers
  def _joint(self, name: str):
    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
      raise KeyError(f"joint '{name}' not found in model")
    return self.model.joint(jid)

  def _actuator(self, joint: str, names) -> int:
    if callable(names):
      cands = [names(joint)]
    elif names is not None and joint in names:
      cands = [names[joint]]
    else:
      cands = [joint.removesuffix("_joint"), joint]
    for c in cands:
      aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, c)
      if aid >= 0:
        jid = self.model.actuator_trnid[aid, 0]
        if self.model.actuator_trntype[aid] != mujoco.mjtTrn.mjTRN_JOINT or \
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) != joint:
          raise ValueError(f"actuator '{c}' does not drive joint '{joint}'")
        return aid
    raise KeyError(f"no actuator for joint '{joint}' (tried {cands})")

  # ------------------------------------------------------------------ API
  def reset(self) -> None:
    """Call after teleporting/resetting the robot."""
    self.last_action = np.zeros(len(self.action_joints))
    self.counter = 0
    self.last_obs = None

  def standing_targets(self) -> np.ndarray:
    """Leg position targets of the default pose (useful before the first step)."""
    return self.action_offset.copy()

  def observation(self, cmd: np.ndarray) -> np.ndarray:
    d = self.data
    quat = d.qpos[self.base_qadr + 3:self.base_qadr + 7]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    rot = rot.reshape(3, 3)
    gravity_b = rot.T @ np.array([0.0, 0.0, -1.0])
    ang_vel_b = d.qvel[self.base_vadr + 3:self.base_vadr + 6]  # free joint: local frame
    standing = np.linalg.norm(cmd) < self.stand_threshold
    if standing:
      phase = np.zeros(2)
    else:
      g = (self.counter * self.control_dt) % self.phase_period / self.phase_period
      phase = np.array([np.sin(2 * np.pi * g), np.cos(2 * np.pi * g)])
    q = d.qpos[self.qadr] - self.default_pos
    qd = d.qvel[self.vadr]
    obs = np.concatenate([ang_vel_b, gravity_b, cmd, phase, q, qd, self.last_action])
    assert obs.shape[0] == self.obs_dim
    return obs.astype(np.float32)

  def step(self, cmd_vx: float, cmd_vy: float, cmd_wz: float) -> np.ndarray:
    """Run the policy once and write the leg targets to data.ctrl. Returns the targets."""
    cmd = np.clip(np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float64), self.cmd_lo, self.cmd_hi)
    if np.linalg.norm(cmd) < self.stand_threshold:
      cmd[:] = 0.0
    obs = self.observation(cmd)
    self.last_obs = obs
    action = self.session.run([self.output_name], {self.input_name: obs[None]})[0][0]
    action = action.astype(np.float64)
    self.last_action = action
    self.counter += 1
    target = self.action_offset + self.action_scale * action
    self.data.ctrl[self.ctrl_ids] = target
    return target
