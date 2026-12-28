"""Scene loading, stepping and offscreen rendering.

The scene is lab/scenes/tabletop.xml (table, tray, cubes, cameras) with the
Franka Panda from MuJoCo Menagerie attached at the origin. The world frame is
the robot base frame: x forward, y left, z up, metres, table surface at z = 0.

Rendering is offscreen (mujoco.Renderer), so it works inside Jupyter on
Windows, macOS and Linux. On a headless Linux machine set MUJOCO_GL=egl (GPU)
or MUJOCO_GL=osmesa (CPU) before importing mujoco.
"""

from __future__ import annotations

import queue
import threading
import weakref
from pathlib import Path

import mujoco
import numpy as np

SCENE_DIR = Path(__file__).parent / "scenes"
TABLETOP_XML = SCENE_DIR / "tabletop.xml"
PANDA_DIR = SCENE_DIR / "franka_emika_panda"
PANDA_XML = PANDA_DIR / "panda.xml"

ROBOT_PREFIX = "panda/"
# Distance from the Panda hand frame to the point between the fingertips.
TCP_OFFSET = 0.1034

CAMERAS = ("front", "side")
RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def _use_bundled_ffmpeg() -> None:
    """mediapy needs ffmpeg for video; use the binary shipped with imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
        import mediapy

        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass  # fall back to an ffmpeg on PATH, if any


_use_bundled_ffmpeg()


def build_spec() -> mujoco.MjSpec:
    """Return the editable scene spec (tabletop + Panda), before compiling."""
    world = mujoco.MjSpec.from_file(str(TABLETOP_XML))
    panda = mujoco.MjSpec.from_file(str(PANDA_XML))
    panda.meshdir = str(PANDA_DIR / "assets")

    # Keyframes from the Panda file would not match the combined scene.
    for key in list(panda.keys):
        panda.delete(key)

    # Tool centre point: between the fingertips, used as the "gripper position".
    panda.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005, 0.005, 0.005],
                                rgba=[1, 0, 0, 0], group=4)

    # Gravity compensation so the position-controlled joints track accurately.
    for body in panda.bodies:
        if body.name != "world":
            body.gravcomp = 1

    world.site("robot_mount").attach_body(panda.body("link0"), ROBOT_PREFIX, "")
    return world


def build_model(spec: mujoco.MjSpec | None = None) -> mujoco.MjModel:
    return (spec or build_spec()).compile()


class _GLThread:
    """Runs every OpenGL call on one thread.

    An OpenGL context can only be current in one thread at a time, and MCP servers call
    tools from worker threads, so all rendering in the process goes through this thread.
    """

    def __init__(self):
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _loop(self):
        while True:
            fn, args, box, done = self._jobs.get()
            try:
                box["value"] = fn(*args)
            except BaseException as e:  # hand the error back to the caller
                box["error"] = e
            done.set()

    def call(self, fn, *args):
        if threading.current_thread() is self._thread:
            return fn(*args)
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="mujoco-gl", daemon=True)
                self._thread.start()
        box, done = {}, threading.Event()
        self._jobs.put((fn, args, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("value")


_GL = _GLThread()


def _close_renderers(renderers: dict) -> None:
    for r in renderers.values():
        r.close()
    renderers.clear()


class Sim:
    """Owns the MjModel / MjData pair and the offscreen renderers."""

    def __init__(self, model: mujoco.MjModel | None = None):
        self.model = model if model is not None else build_model()
        self.data = mujoco.MjData(self.model)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        mujoco.mj_forward(self.model, self.data)
        # Free the GL contexts on the GL thread when this Sim goes away (or at exit).
        self._finalizer = weakref.finalize(self, _GL.call, _close_renderers, self._renderers)

    # ----------------------------------------------------------------- stepping
    def step(self, n: int = 1) -> None:
        mujoco.mj_step(self.model, self.data, nstep=n)

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ---------------------------------------------------------------- rendering
    def _renderer(self, width: int, height: int) -> mujoco.Renderer:
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderers[key]

    def _render(self, camera: str, width: int, height: int, depth: bool) -> np.ndarray:
        r = self._renderer(width, height)
        if depth:
            r.enable_depth_rendering()
        else:
            r.disable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        out = r.render().copy()
        r.disable_depth_rendering()
        return out

    def render(self, camera: str = "front", width: int = 640, height: int = 480) -> np.ndarray:
        """RGB image (H, W, 3) uint8 from a named camera."""
        return _GL.call(self._render, camera, width, height, False)

    def render_depth(self, camera: str = "front", width: int = 640, height: int = 480) -> np.ndarray:
        """Depth image (H, W) float32 in metres, measured along the camera's viewing axis."""
        return _GL.call(self._render, camera, width, height, True)

    def close(self) -> None:
        self._finalizer()


def save_png(image: np.ndarray, name: str) -> Path:
    """Save an RGB array to runs/<name>.png and return the path."""
    from PIL import Image

    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{name}.png"
    Image.fromarray(image).save(path)
    return path


def save_video(frames: list[np.ndarray], name: str, fps: int = 25) -> Path:
    """Save frames to runs/<name>.mp4 and return the path."""
    import mediapy

    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{name}.mp4"
    mediapy.write_video(path, frames, fps=fps)
    return path
