"""Live 3D view of the robot in the browser (MuJoCo Studio web viewer, mujoco >= 4.2).

    live = robot.live_view()      # opens http://localhost:8765/ in your browser
    live.close()                  # stop showing this robot (the server stops with the kernel)

While the view is on:
  * the robot moves in real time (instead of as fast as the computer can simulate),
  * physics keeps running while the robot is idle, so you can drag objects in the viewer
    (double-click an object, then Ctrl + right mouse button and drag),
  * robot.show_clip() does nothing; clips are still recorded in robot.clip.

The viewer server runs on this laptop only (private=True): nobody else on the network can see it.
"""

from __future__ import annotations

import socket
import threading
import time

PREFERRED_PORT = 8765


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


# ONE viewer server per Python process. The viewer's built-in UI (ImGui) keeps global state,
# so starting a second viewer in the same process (e.g. close() then live_view() again, as when
# a notebook cell is re-run) crashes the process once a browser is connected. Instead the one
# server is kept alive and re-pointed at whichever robot is being shown.
_server_lock = threading.Lock()
_handle = None              # the running viewer (mujoco.studio ViewerHandle)
_active: "LiveView | None" = None
_url = ""                   # where this kernel's viewer is


def _get_handle(port: int | None, open_browser: bool):
    global _handle
    if _handle is not None and _handle.is_running():
        return _handle, False
    from mujoco.studio import launch_web, viewer_protocol

    if port is None:
        port = next(p for p in range(PREFERRED_PORT, PREFERRED_PORT + 50) if _port_free(p))
        if port != PREFERRED_PORT:
            print(f"NOTE: port {PREFERRED_PORT} is used by another notebook's live view (another kernel is still running).\n"
                  f"      This notebook's robot is on port {port}. A tab on localhost:{PREFERRED_PORT} shows the OTHER robot.\n"
                  f"      Tip: shut down the other notebook's kernel (or close VS Code tabs you no longer need).")
    _handle = launch_web.launch(viewer_protocol.ViewerConfig(
        gfx="web", http_port=port, private=True, open_browser=open_browser, title="Physical AI lab"))
    global _url
    _url = f"http://localhost:{port}/"
    return _handle, True


class LiveView:
    """Streams a Robot's simulation to a browser tab, paced to real time."""

    def __init__(self, robot, port: int | None = None, realtime: float = 1.0, open_browser: bool = True):
        global _active
        with _server_lock:
            if _active is not None:
                _active.close()            # detach the robot shown before (the server stays up)
            self.handle, started = _get_handle(port, open_browser)
            self.handle.set_model(robot.sim.model, data=robot.sim.data)
            _active = self
        if started:
            print(f"Live view of THIS notebook's robot: {_url}")
        else:
            print(f"Live view now shows this robot: {_url} (same browser tab; it reloads by itself).")
        self.robot = robot
        self.realtime = realtime
        self._anchor: tuple[float, float] | None = None
        self._stop = False
        robot.viewer = self
        self._idle = threading.Thread(target=self._idle_loop, name="live-view-idle", daemon=True)
        self._idle.start()

    @property
    def running(self) -> bool:
        return not self._stop

    def on_step(self) -> None:
        """Called by the robot after every control step: sync the browser, then keep to real time."""
        d = self.robot.sim.data
        self.handle.sync(self.robot.sim.model, d)
        now = time.perf_counter()
        if self._anchor is None or (now - self._anchor[0]) - (d.time - self._anchor[1]) / self.realtime > 0.1:
            self._anchor = (now, d.time)          # first call, or fell behind: re-anchor
        ahead = (d.time - self._anchor[1]) / self.realtime - (now - self._anchor[0])
        if ahead > 0:
            time.sleep(ahead)

    def _idle_loop(self) -> None:
        from .robot import CTRL_STEPS

        while not self._stop:
            if self.robot._lock.acquire(blocking=False):
                try:
                    if not self._stop:
                        self.robot.sim.step(CTRL_STEPS)
                        self.on_step()
                finally:
                    self.robot._lock.release()
            time.sleep(0.001)   # let a robot command take the lock

    def close(self) -> None:
        """Stop showing this robot. The viewer server keeps running (see the note above), so the
        browser tab simply stops updating until a robot is shown again."""
        global _active
        self._stop = True
        if threading.current_thread() is not self._idle:
            self._idle.join(timeout=2)
        if self.robot.viewer is self:
            self.robot.viewer = None
        if _active is self:
            _active = None

    def __repr__(self) -> str:
        return f"LiveView(running={self.running})"


def stdio_lifespan(robot):
    """MCPServer lifespan that opens the live view once the stdio transport is running.

    Over stdio, stdout carries the MCP protocol. The SDK diverts other stdout writes to stderr
    once the transport has started, so the viewer must start after that, not before.
    Set LAB_LIVE_VIEW=0 in the environment to turn it off.
    """
    import os
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_server):
        if os.getenv("LAB_LIVE_VIEW", "1") != "0" and robot.viewer is None:
            robot.live_view(open_browser=os.getenv("LAB_OPEN_BROWSER", "1") != "0")
        yield None

    return lifespan
