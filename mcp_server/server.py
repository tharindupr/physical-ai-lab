"""Activity 2: the robot interface as MCP tools.

Complete the TODOs. One tool per robot function: get_state, render, move_to,
grasp, release, home, reset.

The tool descriptions you write here (the docstrings, plus the parameter
descriptions in Field(...)) are the ONLY documentation the LLM gets in
activity 3. It cannot see this file, the scene or the robot's docstrings.
Say what each tool does, the units, the coordinate frame, valid ranges, and
what the return string means.

The simulation lives here, inside the server. Clients (your notebook, an LLM,
your coding agent) can only reach it through these tools.

Run over stdio for an external client (e.g. your coding agent):
    python -m mcp_server.server
"""

from __future__ import annotations

import io
from typing import Annotated, Literal

from mcp.server.mcpserver import Image, MCPServer
from PIL import Image as PILImage
from pydantic import Field

from lab.robot import Robot
from lab.viewer import stdio_lifespan

# Record video frames only when used from a notebook (not when run over stdio).
robot = Robot(record=__name__ != "__main__")

mcp = MCPServer(
    "robot-arm",
    # TODO: describe the robot and the coordinate frame for any client that connects.
    instructions="Controls a simulated robot arm.",
    # Over stdio (e.g. from your coding agent), open the live 3D view in the browser.
    lifespan=stdio_lifespan(robot) if __name__ == "__main__" else None,
)


# --- Example: a finished tool -------------------------------------------------

@mcp.tool()
def get_state() -> str:
    """Report the gripper position, whether it is open or closed and what it holds, and the
    centre position of every object on the table. Positions are in metres in the robot base
    frame (see the server instructions). Cubes are 4 cm wide; a cube resting on the table has
    z = 0.02. Also gives the tray centre."""
    return robot.get_state()


@mcp.tool()
def render(camera: Annotated[Literal["front", "side"], Field(
        description='"front" looks at the robot from in front of the table; "side" from its right')] = "front"
           ) -> list:
    """Take a 640x480 photo of the scene from a fixed camera. Returns the image and the path of
    the saved PNG."""
    img = robot.render(camera)
    buf = io.BytesIO()
    PILImage.fromarray(img).save(buf, format="PNG")
    return [Image(data=buf.getvalue(), format="png"), f"saved: {robot.last_render_path}"]


# --- Your turn ----------------------------------------------------------------

@mcp.tool()
def move_to(x: float, y: float, z: float, speed: float = 0.5) -> str:
    """TODO: write the description.

    Things the LLM needs to know: units, frame, what (x, y, z) refers to on the gripper,
    the gripper's orientation, how far the arm can reach, and what the return string can say.
    Hint: give each parameter a description with Annotated[float, Field(description=...)],
    as render() does above.
    """
    # TODO: call the robot and return its result string.
    raise NotImplementedError


# TODO: grasp() -> closes the gripper. See lab/robot.py for what it returns.


# TODO: release() -> opens the gripper.


# TODO: home() -> moves the arm back to its start pose.


# TODO: reset(randomise: bool = False) -> resets the scene; optionally shuffles the cubes.


if __name__ == "__main__":
    mcp.run()  # stdio transport
