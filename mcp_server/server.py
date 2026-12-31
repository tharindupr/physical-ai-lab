"""Activity 2: the robot interface as MCP tools. (SOLUTION)

One tool per robot function: get_state, render, move_to, grasp, release, home, reset.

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
    instructions=(
        "Controls a simulated Franka Panda arm with a parallel gripper over a table. "
        "Coordinates are metres in the robot base frame: origin at the robot base on the table "
        "surface, +x forward (away from the robot), +y to the robot's left, +z up. "
        "The table surface is z = 0 and spans x -0.3..0.9, y -0.6..0.6."
    ),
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


# --- The remaining tools --------------------------------------------------------

Metres = Annotated[float, Field(description="metres, robot base frame")]


@mcp.tool()
def move_to(x: Metres, y: Metres,
            z: Annotated[float, Field(description="metres above the table surface (gripper fingertip centre)")],
            speed: Annotated[float, Field(description="metres per second", gt=0, le=1.0)] = 0.5) -> str:
    """Move the gripper in a straight line to (x, y, z), pointing straight down. The position is
    the point midway between the fingertips. Coordinates are metres in the robot base frame
    (+x forward, +y left, +z up, table surface z = 0). The arm reaches about 0.85 m from its base.
    To pick up a cube, move to the cube's centre with the gripper open, then grasp().
    Returns "moved"; adds "contact: <names>" if the robot touched anything on the way (for
    example "contact: table"), and "stopped N cm from target" if it could not get there."""
    return robot.move_to(x, y, z, speed)


@mcp.tool()
def grasp() -> str:
    """Close the gripper. The gripper starts open; call grasp() only once the fingertips are at the
    object's centre (closing earlier leaves the fingers shut, so they land on top of the object).
    The gripper stays closed until release(). Returns "holding: <object>" (for example
    "holding: red_cube") if an object is between the fingers, otherwise "holding: nothing"."""
    return robot.grasp()


@mcp.tool()
def release() -> str:
    """Open the gripper, dropping anything it holds. Also use it to reopen the gripper after a
    grasp() that caught nothing. Returns "holding: nothing"."""
    return robot.release()


@mcp.tool()
def home() -> str:
    """Move the arm back to its start pose, with the gripper about 0.5 m above the table.
    Returns "at home"."""
    return robot.home()


@mcp.tool()
def reset(randomise: Annotated[bool, Field(
        description="false: cubes go back to their default positions; true: cubes are placed at random")] = False
          ) -> str:
    """Reset the whole scene: arm at home, gripper open, cubes placed again. Returns "reset"."""
    return robot.reset(randomise)


if __name__ == "__main__":
    mcp.run()  # stdio transport
