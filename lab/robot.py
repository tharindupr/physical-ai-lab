"""The robot interface used in every activity.

Coordinate frame (used by every function here):
    Robot base frame = world frame. Origin at the centre of the robot base on
    the table surface. +x forward (away from the robot), +y to the robot's
    left, +z up. Units are metres. The table surface is at z = 0, and spans
    x from -0.3 to 0.9 and y from -0.6 to 0.6.

The "gripper position" is the point midway between the fingertips. The
gripper always points straight down.

Every function returns a short plain-text string: exactly what an LLM will
see when these functions become MCP tools in activity 2. Every call also
records video frames into `robot.clip`, so a notebook can show what happened.

Joint limits and workspace limits are NOT enforced in this version.
"""

from __future__ import annotations

import copy
import functools
import threading

import mujoco
import numpy as np

from .sim import ROBOT_PREFIX, Sim, save_png, save_video

ARM_JOINTS = [f"{ROBOT_PREFIX}joint{i}" for i in range(1, 8)]
ARM_ACTUATORS = [f"{ROBOT_PREFIX}actuator{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR = f"{ROBOT_PREFIX}actuator8"
FINGER_JOINTS = [f"{ROBOT_PREFIX}finger_joint1", f"{ROBOT_PREFIX}finger_joint2"]
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
OBJECTS = ("red_cube", "green_cube", "blue_cube")

CTRL_STEPS = 10          # physics steps per control update (10 x 2 ms = 20 ms)
FRAME_EVERY = 2          # record a clip frame every 2 control updates (25 fps)
CLIP_FPS = 25
CLIP_CAMERA = "front"
CLIP_SIZE = (480, 360)   # width, height

# Randomised cube placement region (reachable, clear of the tray).
RANDOM_X = (0.35, 0.65)
RANDOM_Y = (-0.25, 0.20)


def _action(method):
    """Run a robot command while holding the robot's lock, so it never overlaps with
    the live viewer's idle stepping (or with another command from another thread)."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class Robot:
    """A Franka Panda on a table with three cubes and a tray."""

    def __init__(self, sim: Sim | None = None, record: bool = True, seed: int | None = None):
        self.sim = sim if sim is not None else Sim()
        self.record = record
        self.rng = np.random.default_rng(seed)
        self.clip: list[np.ndarray] = []
        self.calls = 0
        self.viewer = None               # a lab.viewer.LiveView while the browser view is on
        self._lock = threading.RLock()
        m = self.sim.model

        jids = [m.joint(n).id for n in ARM_JOINTS]
        self._qadr = m.jnt_qposadr[jids]
        self._dadr = m.jnt_dofadr[jids]
        self._qrange = m.jnt_range[jids].copy()
        self._act = [m.actuator(n).id for n in ARM_ACTUATORS]
        self._grip_act = m.actuator(GRIPPER_ACTUATOR).id
        self._finger_qadr = [m.jnt_qposadr[m.joint(n).id] for n in FINGER_JOINTS]
        self._tcp = m.site(f"{ROBOT_PREFIX}tcp").id

        robot_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(ROBOT_PREFIX)}
        self._robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_bodies}
        base = {m.body(f"{ROBOT_PREFIX}link0").id}
        self._base_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in base}
        self._left = {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"{ROBOT_PREFIX}left_finger").id}
        self._right = {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"{ROBOT_PREFIX}right_finger").id}

        self._obj_qadr = {o: m.jnt_qposadr[m.joint(o).id] for o in OBJECTS}
        self._obj_default = {o: self.sim.data.qpos[a:a + 3].copy() for o, a in self._obj_qadr.items()}

        self._ik_data = mujoco.MjData(m)
        self._target_rot = None
        self.holding = "nothing"
        self.reset()

    # =====================================================================
    # The interface (these become MCP tools in activity 2)
    # =====================================================================

    @_action
    def get_state(self) -> str:
        """Gripper position and state, plus the position of every object.

        Positions are in metres in the robot base frame (x forward, y left,
        z up, table surface at z = 0). Cube positions are cube centres; the
        cubes are 4 cm wide, so a cube resting on the table has z = 0.02.
        """
        self.calls += 1
        x, y, z = self.gripper_position()
        grip = "closed" if self.sim.data.ctrl[self._grip_act] < 128 else "open"
        lines = [f"gripper: x={x:.3f} y={y:.3f} z={z:.3f} ({grip}, holding: {self.holding})",
                 "objects (centre positions, metres):"]
        for name, (ox, oy, oz) in self.object_positions().items():
            lines.append(f"  {name:<11} x={ox:.3f} y={oy:.3f} z={oz:.3f}")
        lines.append("  tray (16x16 cm inside, 3 cm walls) x={:.3f} y={:.3f} z=0.000".format(*self.tray_position()[:2]))
        return "\n".join(lines)

    @_action
    def render(self, camera: str = "front", width: int = 640, height: int = 480) -> np.ndarray:
        """Image of the scene from a named camera ("front" or "side").

        Returns an RGB array; the image is also saved to runs/ and its path
        stored in `robot.last_render_path`.
        """
        self.calls += 1
        img = self.sim.render(camera, width, height)
        self.last_render_path = save_png(img, f"render_{camera}")
        return img

    @_action
    def move_to(self, x: float, y: float, z: float, speed: float = 0.5) -> str:
        """Move the gripper in a straight line to (x, y, z), gripper pointing down.

        x, y, z: target in metres, robot base frame (table surface z = 0).
        speed: metres per second (default 0.5).
        Returns "moved", or "moved, contact: <names>" if the robot touched
        something along the way, plus how far from the target it stopped if
        it could not get there.
        """
        self.calls += 1
        target = np.array([x, y, z], dtype=float)
        start = self.gripper_position()
        dist = float(np.linalg.norm(target - start))
        duration = max(dist / max(speed, 1e-3), 0.3)
        n = int(np.ceil(duration / (CTRL_STEPS * self.sim.model.opt.timestep)))

        contacts: set[str] = set()
        q = self._arm_q()
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)  # smooth start and stop
            q = self._ik(start + (target - start) * s, q)
            self._set_arm_ctrl(q)
            contacts |= self._run(1, k)
        # Let the arm settle on the final target.
        for k in range(50):
            contacts |= self._run(1, n + k + 1)
            if np.linalg.norm(self.gripper_position() - target) < 0.003 and \
                    np.abs(self.sim.data.qvel[self._dadr]).max() < 0.02:
                break

        self._update_holding()
        msg = "moved"
        if contacts:
            msg += ", contact: " + ", ".join(sorted(contacts))
        err = float(np.linalg.norm(self.gripper_position() - target))
        if err > 0.01:
            msg += f", stopped {err * 100:.1f} cm from target"
        return msg

    @_action
    def grasp(self) -> str:
        """Close the gripper. Returns "holding: <object>" or "holding: nothing"."""
        self.calls += 1
        self.sim.data.ctrl[self._grip_act] = GRIPPER_CLOSED
        self._run(40)
        self._update_holding()
        return f"holding: {self.holding}"

    @_action
    def release(self) -> str:
        """Open the gripper. Returns "holding: nothing" once open."""
        self.calls += 1
        self.sim.data.ctrl[self._grip_act] = GRIPPER_OPEN
        self._run(30)
        self._update_holding()
        return f"holding: {self.holding}"

    @_action
    def home(self) -> str:
        """Return the arm to its start pose (gripper above the table, pointing down)."""
        self.calls += 1
        q0 = self._arm_q()
        n = 60
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self._set_arm_ctrl(q0 + (HOME_Q - q0) * s)
            self._run(1, k)
        self._run(15)
        self._update_holding()
        return "at home"

    @_action
    def reset(self, randomise: bool = False) -> str:
        """Reset the scene: arm at home, gripper open.

        randomise=False puts the cubes back at their default positions;
        randomise=True places them at random (non-overlapping) spots.
        """
        m, d = self.sim.model, self.sim.data
        mujoco.mj_resetData(m, d)
        d.qpos[self._qadr] = HOME_Q
        d.qpos[self._finger_qadr] = 0.04
        self._set_arm_ctrl(HOME_Q)
        d.ctrl[self._grip_act] = GRIPPER_OPEN

        positions = self._random_positions() if randomise else self._obj_default
        for o, a in self._obj_qadr.items():
            d.qpos[a:a + 3] = positions[o]
            d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        if self._target_rot is None:
            self._target_rot = d.site_xmat[self._tcp].reshape(3, 3).copy()

        self.clip = []
        self.calls = 0
        self.holding = "nothing"
        self._run(25)  # let everything settle
        return "reset"

    # =====================================================================
    # Helpers for notebooks (not exposed to the LLM)
    # =====================================================================

    def gripper_position(self) -> np.ndarray:
        return self.sim.data.site_xpos[self._tcp].copy()

    def object_positions(self) -> dict[str, np.ndarray]:
        """Ground-truth cube centres from the simulator."""
        d = self.sim.data
        return {o: d.qpos[a:a + 3].copy() for o, a in self._obj_qadr.items()}

    def tray_position(self) -> np.ndarray:
        return self.sim.data.xpos[self.sim.model.body("tray").id].copy()

    def in_tray(self, obj: str) -> bool:
        p = self.object_positions()[obj] - self.tray_position()
        return abs(p[0]) < 0.08 and abs(p[1]) < 0.08 and p[2] < 0.06

    def show_clip(self, clear: bool = True, fps: int = CLIP_FPS) -> None:
        """Show the frames recorded since the last show_clip() (in a notebook).
        Does nothing while the live browser view is on (you watched it there)."""
        import mediapy

        if self.clip and self.viewer is None:
            mediapy.show_video(self.clip, fps=fps)
        if clear:
            self.clip = []

    def save_clip(self, name: str = "clip", clear: bool = True):
        path = save_video(self.clip, name, fps=CLIP_FPS)
        if clear:
            self.clip = []
        return path

    @_action
    def push(self, x: float, y: float, direction_deg: float, distance: float) -> str:
        """Push whatever is at (x, y) along the table: approach from behind, close the gripper, slide.

        (x, y): where the robot believes the object is (metres, robot frame).
        direction_deg: direction to push in, degrees in the table plane (0 = +x, 90 = +y).
        distance: how far the object should move (metres).
        Not an LLM tool; used by the world-model activity.
        """
        p = np.array([x, y, 0.02])
        d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg)), 0.0])
        start = p - 0.07 * d
        end = p + (distance - 0.025) * d
        self.move_to(start[0], start[1], 0.10)
        self.grasp()
        self.move_to(start[0], start[1], 0.025)
        self.move_to(end[0], end[1], 0.025, speed=0.15)
        self.move_to(end[0], end[1], 0.10)
        self.release()
        self._run(25)
        return "pushed"

    @property
    def unstable(self) -> bool:
        """True if the physics blew up (MuJoCo then silently resets the state)."""
        w = self.sim.data.warning
        return any(w[k].number > 0 for k in (mujoco.mjtWarning.mjWARN_BADQACC,
                                              mujoco.mjtWarning.mjWARN_BADQVEL,
                                              mujoco.mjtWarning.mjWARN_BADQPOS))

    @_action
    def render_rgbd(self, camera: str = "front", width: int = 640, height: int = 480):
        """(RGB image, depth image in metres) taken at the same instant. Not an LLM tool."""
        return self.sim.render(camera, width, height), self.sim.render_depth(camera, width, height)

    @_action
    def clone(self, record: bool = False, model: mujoco.MjModel | None = None) -> "Robot":
        """A hidden copy of the robot and scene (copied MjData).

        model: optionally a different (e.g. deliberately wrong) MjModel with the same
        structure. Build it by editing the spec and recompiling, e.g.
            spec = lab.sim.build_spec(); spec.geom("red_cube").density *= 10; model = spec.compile()
        (Editing masses or sizes on a compiled MjModel leaves derived constants stale and
        the simulation can blow up.)
        """
        model = model if model is not None else self.sim.model
        other = copy.copy(self)
        other.sim = Sim(model)
        mujoco.mj_copyData(other.sim.data, model, self.sim.data)
        mujoco.mj_forward(model, other.sim.data)
        other._ik_data = mujoco.MjData(model)
        other.clip = []
        other.record = record
        other.viewer = None              # the copy is hidden: not shown, not paced
        other._lock = threading.RLock()
        return other

    def live_view(self, port: int | None = None, open_browser: bool = True):
        """Watch this robot live in the browser. Returns the LiveView (call .close() to stop).
        If the viewer is not available, prints why and returns None (clips still work)."""
        if self.viewer is not None:
            print("Live view is already on.")
            return self.viewer
        try:
            from .viewer import LiveView

            return LiveView(self, port=port, open_browser=open_browser)
        except Exception as e:  # e.g. mujoco < 4.2, or Python < 3.11
            print(f"Live view not available ({type(e).__name__}: {e}). Using recorded clips instead.")
            return None

    # =====================================================================
    # Internals
    # =====================================================================

    def _arm_q(self) -> np.ndarray:
        return self.sim.data.qpos[self._qadr].copy()

    def _set_arm_ctrl(self, q: np.ndarray) -> None:
        self.sim.data.ctrl[self._act] = q

    def _run(self, updates: int, frame_counter: int | None = None) -> set[str]:
        """Advance `updates` control periods; record frames; return touched object names."""
        touched: set[str] = set()
        for i in range(updates):
            self.sim.step(CTRL_STEPS)
            if self.viewer is not None:
                self.viewer.on_step()
            touched |= self._contacts()
            k = frame_counter if frame_counter is not None else i
            if self.record and k % FRAME_EVERY == 0:
                self.clip.append(self.sim.render(CLIP_CAMERA, *CLIP_SIZE))
        if self.holding != "nothing":
            touched.discard(self.holding)
        return touched

    def _name_of(self, g: int) -> str:
        m = self.sim.model
        b = m.geom_bodyid[g]
        return m.geom(g).name if b == 0 else m.body(b).name

    def _contacts(self) -> set[str]:
        d = self.sim.data
        out = set()
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            r1, r2 = g1 in self._robot_geoms, g2 in self._robot_geoms
            if r1 == r2:
                continue
            robot_g, other = (g1, g2) if r1 else (g2, g1)
            if robot_g in self._base_geoms:
                continue  # the base always rests on the table
            out.add(self._name_of(other))
        return out

    def _update_holding(self) -> None:
        d = self.sim.data
        left, right = set(), set()
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if a in self._left:
                    left.add(self._name_of(b))
                elif a in self._right:
                    right.add(self._name_of(b))
        closed = d.ctrl[self._grip_act] < 128
        both = (left & right) & set(OBJECTS)
        self.holding = sorted(both)[0] if (closed and both) else "nothing"

    def _ik(self, target: np.ndarray, q_seed: np.ndarray, iters: int = 30) -> np.ndarray:
        """Damped least-squares IK for TCP position + fixed downward orientation."""
        m, d = self.sim.model, self._ik_data
        d.qpos[:] = self.sim.data.qpos
        q = q_seed.copy()
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        lam = 0.05
        for _ in range(iters):
            d.qpos[self._qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[self._tcp]
            R = d.site_xmat[self._tcp].reshape(3, 3)
            e_pos = target - p
            e_rot = 0.5 * sum(np.cross(R[:, i], self._target_rot[:, i]) for i in range(3))
            e = np.concatenate([e_pos, 0.5 * e_rot])
            if np.linalg.norm(e_pos) < 1e-4 and np.linalg.norm(e_rot) < 1e-3:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self._tcp)
            J = np.vstack([jacp[:, self._dadr], 0.5 * jacr[:, self._dadr]])
            JJt = J @ J.T + lam ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            # Nullspace pull towards the home posture keeps the elbow tidy.
            Jpinv = J.T @ np.linalg.inv(JJt)
            dq += (np.eye(7) - Jpinv @ J) @ (0.05 * (HOME_Q - q))
            q = np.clip(q + dq, self._qrange[:, 0], self._qrange[:, 1])
        return q

    def _random_positions(self) -> dict[str, np.ndarray]:
        placed: dict[str, np.ndarray] = {}
        for o in OBJECTS:
            for _ in range(1000):
                p = np.array([self.rng.uniform(*RANDOM_X), self.rng.uniform(*RANDOM_Y), 0.02])
                if all(np.linalg.norm(p[:2] - q[:2]) > 0.08 for q in placed.values()):
                    placed[o] = p
                    break
        return placed

    def __repr__(self) -> str:
        return f"Robot(holding={self.holding!r}, calls={self.calls})"
