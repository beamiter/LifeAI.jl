#!/usr/bin/env python3
"""Run the Episode 11 gantry simulator over JSON lines.

Install the worker dependency with `python3 -m pip install mujoco==3.11.0`.
Run `python3 -u scripts/mujoco_visual_worker.py --task lower_left`.
For a headless Mesa host, set MUJOCO_GL=egl and LIBGL_ALWAYS_SOFTWARE=1.
If NVIDIA EGL is installed alongside Mesa, select Mesa's vendor JSON with
__EGL_VENDOR_LIBRARY_FILENAMES. OSMesa hosts may use MUJOCO_GL=osmesa.

RGB is an uncompressed, row-major height × width × 3 UInt8 image. The
overhead camera points along -Z with world +X to the right and +Y up.
The top of each colored marker is at MARKER_Z + MARKER_HALF_HEIGHT.
Vertical field of view determines world metres per pixel at that height.
Both controls are absolute servo targets in units of WORKSPACE_RADIUS.
The push01, push02 and push03 tasks move the passive magenta puck into the
yellow goal through contact with the teal pusher.
"""

import argparse
import base64
import hashlib
import json
import math
import struct
import sys

import mujoco
import numpy as np


TASKS = {
    "lower_left": (-0.64, -0.54),
    "upper_right": (0.63, 0.52),
    "upper_left": (-0.42, 0.69),
    # Frozen evaluation layouts. Opaque IDs carry no target location.
    "reach01": (0.58, -0.62),
    "reach02": (0.18, 0.76),
    "reach03": (-0.76, 0.12),
    "reach04": (-0.28, -0.73),
    "reach05": (0.73, 0.27),
    "reach06": (-0.57, 0.48),
}
# Each push layout specifies initial pusher, initial puck and goal XY in metres.
PUSH_TASKS = {
    "push01": ((-.150, .110), (-.015, -.075), (.140, -.075)),
    "push02": ((.160, -.110), (.025, .075), (-.130, .075)),
    "push03": ((-.145, -.160), (.065, -.035), (.065, .125)),
}
WORKSPACE_RADIUS = 0.20
GOAL_RADIUS = 0.025
PUSH_GOAL_RADIUS = 0.040
PUSHER_RADIUS = 0.042
PUCK_RADIUS = 0.046
PUCK_RGBA = ".94 .045 .73 1"
CAMERA_Z = 1.0
CAMERA_FOVY = 45
MARKER_Z = 0.060
MARKER_HALF_HEIGHT = 0.002
GOAL_RGBA = "1 .83 .035 1"
END_EFFECTOR_RGBA = ".04 .92 .84 1"
TIMESTEP = 0.005
SUBSTEPS = 48
MAX_STEPS = 20
VERSION = 1


def scene_xml(task, width, height):
    if task in PUSH_TASKS:
        return push_scene_xml(task, width, height)
    goal_x, goal_y = (WORKSPACE_RADIUS * target for target in TASKS[task])
    return gantry_xml(goal_x, goal_y, width, height)


def gantry_xml(goal_x, goal_y, width, height, *, marker_radius=".031",
               puck_asset="", pusher_geom="", puck_body="", keyframe=""):
    return f"""
<mujoco model="episode11_visual_gantry">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast"/>
  <visual>
    <global offwidth="{width}" offheight="{height}"/>
    <headlight ambient=".55 .55 .55" diffuse=".65 .65 .65" specular="0 0 0"/>
  </visual>
  <asset>
    <material name="goal_color" rgba="{GOAL_RGBA}" emission=".3"/>
    <material name="end_effector_color" rgba="{END_EFFECTOR_RGBA}" emission=".3"/>{puck_asset}
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
    <joint type="slide" limited="true" range="{-WORKSPACE_RADIUS} {WORKSPACE_RADIUS}"
           damping="5"/>
    <position kp="85" kv="3" ctrllimited="true"
              ctrlrange="{-WORKSPACE_RADIUS} {WORKSPACE_RADIUS}"
              forcelimited="true" forcerange="-30 30"/>
  </default>
  <worldbody>
    <camera name="overhead" mode="fixed" pos="0 0 {CAMERA_Z}" quat="1 0 0 0"
            fovy="{CAMERA_FOVY}"/>
    <geom type="plane" pos="0 0 -.035" size="1 1 .01" rgba=".10 .13 .19 1"/>
    <geom type="box" pos="0 0 -.023" size=".25 .25 .016" rgba=".23 .29 .37 1"/>
    <geom type="box" pos="0 -.23 .006" size=".25 .012 .010" rgba=".42 .48 .56 1"/>
    <geom type="box" pos="0 .23 .006" size=".25 .012 .010" rgba=".42 .48 .56 1"/>
    <site name="goal" type="cylinder" pos="{goal_x} {goal_y} {MARKER_Z}"
          size=".029 {MARKER_HALF_HEIGHT}" material="goal_color"/>
    <body name="bridge" pos="0 0 .014">
      <joint name="x" axis="1 0 0"/>
      <geom type="box" size=".012 .23 .008" mass=".18" rgba=".48 .54 .61 1"/>
      <body name="carriage" pos="0 0 .012">
        <joint name="y" axis="0 1 0"/>
        <geom type="box" size=".035 .034 .010" mass=".12" rgba=".28 .33 .41 1"/>
        <site name="end_effector" type="cylinder" pos="0 0 {MARKER_Z - .026}"
              size="{marker_radius} {MARKER_HALF_HEIGHT}" material="end_effector_color"/>{pusher_geom}
      </body>
    </body>{puck_body}
  </worldbody>
  <actuator>
    <position name="servo_x" joint="x"/>
    <position name="servo_y" joint="y"/>
  </actuator>{keyframe}
</mujoco>
"""


def push_scene_xml(task, width, height):
    (start_x, start_y), (puck_x, puck_y), (goal_x, goal_y) = PUSH_TASKS[task]
    puck_asset = f"""
    <material name="puck_color" rgba="{PUCK_RGBA}" emission=".3"/>"""
    pusher_geom = f"""
        <geom name="pusher_contact" type="cylinder" pos="0 0 .010"
              size="{PUSHER_RADIUS} .020" mass="0" rgba="0 0 0 0"
              contype="1" conaffinity="2" condim="3" friction=".7 .005 .0001"/>"""
    puck_body = f"""
    <body name="puck" pos="{puck_x} {puck_y} .036">
      <joint name="puck_x" axis="1 0 0" limited="false" damping="5"/>
      <joint name="puck_y" axis="0 1 0" limited="false" damping="5"/>
      <geom name="puck_contact" type="cylinder"
            size="{PUCK_RADIUS} .020" mass=".12" rgba="0 0 0 0"
            contype="2" conaffinity="1" condim="3" friction=".7 .005 .0001"/>
      <site name="puck_center" type="cylinder" pos="0 0 {MARKER_Z - .036}"
            size="{PUCK_RADIUS} {MARKER_HALF_HEIGHT}" material="puck_color"/>
    </body>"""
    keyframe = f"""
  <keyframe>
    <key name="push_start" qpos="{start_x} {start_y} 0 0" ctrl="{start_x} {start_y}"/>
  </keyframe>"""
    return gantry_xml(goal_x, goal_y, width, height, marker_radius=PUSHER_RADIUS,
                      puck_asset=puck_asset, pusher_geom=pusher_geom,
                      puck_body=puck_body, keyframe=keyframe)


class VisualGantry:
    def __init__(self, task, width, height):
        self.task = task
        self.width = width
        self.height = height
        xml = scene_xml(task, width, height)
        self.scene_digest = hashlib.sha256(xml.encode("utf-8")).digest()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.goal = self.model.site("goal").id
        self.end_effector = self.model.site("end_effector").id
        self.puck = self.model.site("puck_center").id if task in PUSH_TASKS else None
        self.contacted = False
        if self.puck is not None:
            self.start_key = self.model.key("push_start").id
            self.contact_geoms = {self.model.geom("pusher_contact").id, self.model.geom("puck_contact").id}
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(self.model, self.state_spec), dtype=np.float64)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.step = 0
        self.started = False
        self.terminal = False
        self.success = False

    def reset(self):
        if self.puck is None:
            mujoco.mj_resetData(self.model, self.data)
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.start_key)
        self.contacted = False
        mujoco.mj_forward(self.model, self.data)
        self.step = 0
        self.started = True
        self.terminal = False
        self.success = False

    def move(self, controls):
        if not self.started or self.terminal:
            raise ValueError("Reset the gantry before sending a step")
        self.data.ctrl[:] = np.asarray(controls) * WORKSPACE_RADIUS
        start_time = self.data.time
        if self.puck is None:
            mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        else:
            self.push_steps()
        if not math.isclose(self.data.time - start_time, TIMESTEP * SUBSTEPS):
            raise RuntimeError("MuJoCo discarded an unstable step")
        mujoco.mj_forward(self.model, self.data)
        self.step += 1
        site = self.end_effector if self.puck is None else self.puck
        xy_error = self.data.site_xpos[site, :2] - self.data.site_xpos[self.goal, :2]
        distance = float(np.linalg.norm(xy_error))
        if self.puck is None:
            self.success = distance <= GOAL_RADIUS
        else:
            self.success = self.contacted and distance <= PUSH_GOAL_RADIUS
        self.terminal = self.success or self.step == MAX_STEPS

    def push_steps(self):
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            if not self.contacted:
                self.contacted = any(
                    contact.efc_address >= 0 and contact.dist <= 0 and
                    {contact.geom1, contact.geom2} == self.contact_geoms
                    for contact in self.data.contact
                )

    def state_sha256(self):
        mujoco.mj_getState(self.model, self.data, self.state, self.state_spec)
        if not np.isfinite(self.state).all():
            raise RuntimeError("Nonfinite MuJoCo state")
        digest = hashlib.sha256(self.scene_digest)
        digest.update(self.task.encode("ascii"))
        digest.update(struct.pack("<II??", VERSION, self.step, self.terminal, self.success))
        if self.puck is not None:
            digest.update(struct.pack("<?", self.contacted))
        digest.update(self.state.astype("<f8", copy=False).tobytes())
        return digest.hexdigest()

    def observe(self, seq):
        state_sha256 = self.state_sha256()
        self.renderer.update_scene(self.data, camera="overhead")
        frame = self.renderer.render()
        if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
            raise RuntimeError("MuJoCo returned an invalid RGB frame")
        return {
            "seq": seq,
            "version": VERSION,
            "task": self.task,
            "step": self.step,
            "terminal": self.terminal,
            "success": self.success,
            "state_sha256": state_sha256,
            "width": self.width,
            "height": self.height,
            "frame_base64": base64.b64encode(frame.tobytes(order="C")).decode("ascii"),
        }


def process(worker, request):
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    seq = request.get("seq")
    if type(seq) is not int or seq < 0:
        raise ValueError("Expected a nonnegative integer seq")
    operation = request.get("op")
    if operation == "reset":
        worker.reset()
    elif operation == "step":
        controls = request.get("controls")
        if not isinstance(controls, list) or len(controls) != 2 or not all(
            type(value) in (int, float) and math.isfinite(value) and -1 <= value <= 1
            for value in controls
        ):
            raise ValueError("Expected two finite controls in [-1, 1]")
        worker.move(controls)
    else:
        raise ValueError("Expected reset or step")
    return worker.observe(seq)


def dimension(text):
    value = int(text)
    if not 32 <= value <= 512:
        raise argparse.ArgumentTypeError("Frame dimensions must be in [32, 512]")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*TASKS, *PUSH_TASKS), required=True)
    parser.add_argument("--width", type=dimension, default=96)
    parser.add_argument("--height", type=dimension, default=96)
    args = parser.parse_args()
    worker = VisualGantry(args.task, args.width, args.height)
    try:
        for line in sys.stdin:
            response = process(worker, json.loads(line))
            print(json.dumps(response, separators=(",", ":"), allow_nan=False), flush=True)
    finally:
        worker.renderer.close()


if __name__ == "__main__":
    main()
