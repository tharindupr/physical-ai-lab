"""Small helpers for talking to an MCP server from a notebook."""

from __future__ import annotations

import base64
import io
import re

from mcp import Client


async def connect(server) -> Client:
    """Open an in-process MCP client to `server` (an MCPServer) and keep it open.

    In a notebook: client = await connect(mcp)
    """
    client = Client(server)
    await client.__aenter__()
    return client


def result_text(result) -> str:
    """All text parts of a tool result, joined. Images are replaced by a short note."""
    parts = []
    for c in result.content:
        if c.type == "text":
            parts.append(c.text)
        elif c.type == "image":
            parts.append("[image]")
    return "\n".join(parts)


def show_result(result) -> None:
    """Print the text of a tool result and display any images (in a notebook)."""
    import mediapy
    import numpy as np
    from PIL import Image

    for c in result.content:
        if c.type == "text":
            print(c.text)
        elif c.type == "image":
            mediapy.show_image(np.array(Image.open(io.BytesIO(base64.b64decode(c.data)))))
    if getattr(result, "is_error", False):
        print("(tool reported an error)")


def describe_tools(tools) -> str:
    """The tool list exactly as an LLM receives it: name, description, parameters."""
    out = []
    for t in tools:
        out.append(f"### {t.name}\n{(t.description or '(no description)').strip()}")
        props = (t.input_schema or {}).get("properties", {})
        for name, p in props.items():
            desc = p.get("description", "(no description)")
            typ = p.get("type") or "/".join(x.get("type", "?") for x in p.get("anyOf", []))
            default = f", default {p['default']}" if "default" in p else ""
            out.append(f"  - {name} ({typ}{default}): {desc}")
        out.append("")
    return "\n".join(out)


def check_descriptions(tools) -> None:
    """Rough automatic feedback on tool descriptions. Passing this is necessary, not sufficient."""
    expected = {"get_state", "render", "move_to", "grasp", "release", "home", "reset"}
    names = {t.name for t in tools}
    if missing := expected - names:
        print(f"Missing tools: {sorted(missing)}")
    for t in tools:
        desc = (t.description or "").strip()
        problems = []
        if len(desc) < 40 or desc.startswith("TODO"):
            problems.append("description is missing or very short")
        props = (t.input_schema or {}).get("properties", {})
        for name, p in props.items():
            if "description" not in p:
                problems.append(f"parameter '{name}' has no description")
        if t.name == "move_to":
            text = desc + " ".join(str(p) for p in props.values())
            if not re.search(r"metre|meter|\bm\b", text, re.I):
                problems.append("does not state the units")
            if not re.search(r"frame|forward|\+x", text, re.I):
                problems.append("does not describe the coordinate frame")
            if "contact" not in text.lower():
                problems.append("does not explain the return string")
        print(f"{'OK ' if not problems else '!! '} {t.name}" + ("" if not problems else ": " + "; ".join(problems)))
