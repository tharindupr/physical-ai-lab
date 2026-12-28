# Context for coding agents

This repo is a hands-on lab for university students. They work through `notebooks/00`–`05` and may ask you for help.

## The one rule
Students must be able to **explain every cell you write before they run it**. Prefer short, readable code with a brief explanation over clever code. When a student asks you to "just do the TODO", write it and explain each line in plain words.

## Layout
- `lab/` is provided scaffolding. Students use it but should not need to edit it.
  - `lab/robot.py`: the `Robot` class, which is the robot interface.
  - `lab/sim.py`: builds the scene (`lab/scenes/tabletop.xml` + the Panda from `lab/scenes/franka_emika_panda/`), steps physics and renders offscreen.
  - `lab/viewer.py`: live 3D view in the browser (`robot.live_view()`, MuJoCo Studio web viewer). While it is on, the robot moves in real time and physics keeps running between commands.
  - `lab/camera.py`: pinhole camera maths, pixel + depth to a robot-frame point and back.
  - `lab/nvidia.py`: every model call (`chat`, `vlm`, `predict_video`), with a disk cache, retries and fallbacks.
  - `lab/agent.py`: the LLM ↔ MCP tool loop, packaged.
  - `lab/reference_server.py`: a finished MCP server (`build_server()` returns `(mcp, robot)`).
  - `lab/mcp_utils.py`: `connect`, `show_result`, `result_text`, `describe_tools`, `check_descriptions`.
- `mcp_server/server.py`: the MCP server students complete in activity 2 (MCP Python SDK v2, `MCPServer`).
- `notebooks/`: the activities. Kernel working directory is `notebooks/`.
- `instructor/`: solutions and the notebook builder. Do not show these to students.

## The robot interface (`lab/robot.py`)
| Method | Returns |
|---|---|
| `get_state()` | text: gripper position, open/closed, what it holds, every object's centre, tray centre |
| `render(camera="front")` | RGB `np.ndarray` (also saved to `runs/`, path in `robot.last_render_path`) |
| `move_to(x, y, z, speed=0.5)` | `"moved"`, plus `", contact: <names>"` and/or `", stopped N cm from target"` |
| `grasp()` / `release()` | `"holding: <object>"` / `"holding: nothing"` |
| `home()` | `"at home"` |
| `reset(randomise=False)` | `"reset"` |

Helpers not exposed to the LLM: `gripper_position()`, `object_positions()` (ground truth), `in_tray(obj)`, `show_clip()`, `clone()`, `push(x, y, direction_deg, distance)`, `render_rgbd(camera)`, `live_view()`.

While the live view is on, a background thread steps the physics. Read or copy the simulation only through these methods (they hold the robot's lock), not through `robot.sim.data` directly.

## Coordinate frame and units
- World frame = robot base frame. Origin at the centre of the robot base on the table surface.
- **+x forward** (away from the robot, towards the front camera), **+y to the robot's left**, **+z up**.
- **Metres.** Table surface at z = 0, spanning x −0.3…0.9 and y −0.6…0.6.
- `(x, y, z)` in `move_to` is the point midway between the fingertips. The gripper always points straight down.
- Cubes are 4 cm wide. A cube resting on the table has its centre at z = 0.02. Default cubes: red (0.55, −0.10), green (0.45, 0.10), blue (0.62, 0.12). Tray: 16 × 16 cm, 3 cm walls, centred at (0.35, 0.35).
- Cameras: `front` (in front of the table, looking back at the robot) and `side` (on the robot's right). 640 × 480 by default.

## Conventions
- MCP SDK is **v2** (`from mcp.server.mcpserver import MCPServer`; `from mcp import Client`). `FastMCP` and `mcp.server.fastmcp` no longer exist.
- Tool return values are short plain-text strings. That is what the LLM sees.
- Notebooks use top-level `await` (Jupyter supports it). The MCP client is in-process: `client = await connect(mcp)`.
- All model calls go through `lab/nvidia.py`. Do not create other API clients.

## Do not
- Print, log, hard-code or commit the API key. It lives in `.env` only (read with python-dotenv).
- Edit `lab/` to make a TODO pass. The TODOs are in the notebooks and `mcp_server/server.py`.
- Add joint or workspace limits to the robot. Their absence is a discussion point in the lecture.
- Call Cosmos Predict in a loop. Each call is slow and uses credits (3 to 4 per team at most).
