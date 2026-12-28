"""A tool-calling agent loop over MCP: the loop built in activity 3, packaged for 04 and 05.

    list MCP tools -> OpenAI tool schema -> chat -> run each tool call through MCP
    -> feed results back -> repeat until the model stops calling tools.
"""

from __future__ import annotations

import json

from . import nvidia
from .mcp_utils import result_text


def to_openai_tools(mcp_tools, allowed: set[str] | None = None) -> list[dict]:
    """Convert MCP tool definitions to the OpenAI `tools` format."""
    out = []
    for t in mcp_tools:
        if allowed is not None and t.name not in allowed:
            continue
        out.append({"type": "function", "function": {
            "name": t.name,
            "description": t.description or "",
            "parameters": t.input_schema or {"type": "object", "properties": {}},
        }})
    return out


async def run_agent(client, task: str, system: str | None = None, allowed: set[str] | None = None,
                    max_steps: int = 25, tag: str | None = None, cache: bool = True,
                    temperature: float = 0.2, verbose: bool = True) -> dict:
    """Let the LLM work on `task` using the MCP tools. Returns a summary dict:
    {"tool_calls": [(name, args, result), ...], "final": str, "steps": int}
    """
    tools = to_openai_tools((await client.list_tools()).tools, allowed)
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": task}]
    calls = []
    final = ""
    step = 0
    for step in range(max_steps):
        msg = nvidia.chat(messages, tools=tools, temperature=temperature,
                          tag=f"{tag}_{step}" if tag else None, cache=cache)
        messages.append({k: v for k, v in msg.items() if v is not None or k == "content"})
        if not msg.get("tool_calls"):
            final = msg.get("content") or ""
            if verbose:
                print(f"LLM: {final}")
            break
        for tc in msg["tool_calls"]:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args, text = {}, "error: arguments were not valid JSON"
            else:
                if allowed is not None and name not in allowed:
                    text = f"error: unknown tool {name}"
                else:
                    text = result_text(await client.call_tool(name, args))
            calls.append((name, args, text))
            if verbose:
                print(f"-> {name}({', '.join(f'{k}={v}' for k, v in args.items())})  =>  {text}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
    else:
        if verbose:
            print(f"(stopped after {max_steps} steps)")
    return {"tool_calls": calls, "final": final, "steps": step + 1, "messages": messages}
