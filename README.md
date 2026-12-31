# Physical AI lab

The hands-on part of the guest lecture **"Physical AI: trust, safety and security"**.

You will drive a simulated robot arm, turn it into tools an AI can call (MCP), connect an LLM to plan with those tools, give it eyes with a vision-language model, and let it imagine with a world model.
Everything runs on an ordinary laptop, with no GPU. The robot is simulated in [MuJoCo](https://mujoco.org); the AI models run on the NVIDIA API catalog ([build.nvidia.com](https://build.nvidia.com)).

| # | Notebook | Time | You build |
|---|---|---|---|
| 0 | `00_setup.ipynb` | before the session | check that everything works |
| 1 | `01_drive_the_robot.ipynb` | 10 min | drive the robot by hand |
| 2 | `02_mcp_server.ipynb` | 15 min | an MCP server exposing the robot as tools |
| 3 | `03_llm_planner.ipynb` | 15 min | an LLM that plans with those tools |
| 4 | `04_vlm_eyes.ipynb` | 15 min | a `look()` tool backed by a VLM |
| 5 | `05_world_model.ipynb` | 15 min | an `imagine()` tool: a simulation copy, then Cosmos Predict |

Work in teams of 3 to 4, one API key per team.

## Before the session (about 10 minutes)

You need **Python 3.11 or newer**, **VS Code** with the Python and Jupyter extensions, and **git**.

```bash
git clone <repo-url> physical-ai-lab
cd physical-ai-lab
```

Install, either with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

or with plain pip:

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -e .
```

Then:

1. Copy `.env.example` to `.env` and paste your team key after `NVIDIA_API_KEY=` (the key is given out in class).
2. Open the folder in VS Code, open `notebooks/00_setup.ipynb`, and choose the `.venv` kernel (top right of the notebook).
3. Run all cells. You should see **all good** at the end.

### Live view
Each notebook opens a live 3D view of the robot in your browser (`http://localhost:8765/`). Rotate with the left mouse button, zoom with the wheel, and drag objects by double-clicking one and then holding Ctrl + right mouse button.
To turn it off, set `LIVE_VIEW = False` in the notebook's first cell: you then get recorded video clips in the notebook instead.
If you re-run a notebook while another one is still running, the second view opens on a different port (8080 or above). The link is printed in the notebook.

### If rendering fails
- **Linux without a display** (e.g. a server or WSL): start Jupyter with `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU; needs `libosmesa6`).
- **macOS**: offscreen rendering works in notebooks. The interactive MuJoCo viewer is not needed for this lab.

## Rules for using your coding agent

Use Copilot, Claude Code, Cursor or any other agent as much as you like. One rule: **you must be able to explain every cell your agent writes before you run it.**
`AGENTS.md` gives your agent the context it needs.

## Your API key

- It lives only in `.env`, which git ignores. Never paste it into a notebook, print it, or commit it.
- The keys are temporary and will be revoked after the session.
- If the API is slow or down, set `lab.nvidia.USE_FALLBACK = True` in a notebook to replay saved outputs from `fallbacks/`.

## Optional: drive the robot from your coding agent (activity 2)

Add the MCP server to your agent. For VS Code (Copilot agent mode), create `.vscode/mcp.json`:

```json
{
  "servers": {
    "robot-arm": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "${workspaceFolder}"
    }
  }
}
```

On macOS and Linux use `"${workspaceFolder}/.venv/bin/python"`. The server opens the live view in your browser so you can watch the agent work; add `"env": {"LAB_LIVE_VIEW": "0"}` to turn that off. For Claude Code: `claude mcp add robot-arm -- .venv/bin/python -m mcp_server.server`.
Then ask the agent in chat to put the red cube in the tray. To use the finished reference server instead, use `lab.reference_server` as the module.

## Layout

```
lab/             provided code (you use it, you don't need to edit it)
  robot.py       the robot interface: get_state, render, move_to, grasp, release, home, reset
  sim.py         scene loading and offscreen rendering
  viewer.py      live 3D view in the browser
  camera.py      pixel + depth -> 3D point in the robot frame
  nvidia.py      calls to build.nvidia.com, with cache and fallbacks
  agent.py       the LLM tool-calling loop used in activities 3-5 (about 40 lines; worth reading)
  reference_server.py   a finished MCP server, if your own one isn't working
  scenes/        tabletop scene + Franka Panda model (MuJoCo Menagerie)
mcp_server/server.py    the MCP server you complete in activity 2
notebooks/       the activities
fallbacks/       saved model outputs, used if an API call fails
runs/            images and videos written by the notebooks
```

## Credits

The Franka Emika Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0); see `lab/scenes/franka_emika_panda/LICENSE`.
