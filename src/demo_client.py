"""Small MCP client: start the server exactly as .mcp.json says and call all three tools.

    python src/demo_client.py           short output
    python src/demo_client.py --full    complete tool results
"""
import asyncio
import json
import sys
import time

from mcp import Client, StdioServerParameters

import config

CALLS = [
    ("search_documentation", {"query": "How do I put a time limit on a block of async code?", "version": "3.13", "k": 3}),
    ("search_documentation", {"query": "How do I put a time limit on a block of async code?", "version": "3.9", "k": 3}),
    ("compare_versions", {"topic": "asyncio timeouts"}),
    ("find_troubleshooting_steps", {"error": "ModuleNotFoundError: No module named 'distutils'", "version": "3.13"}),
]


async def main(full: bool) -> None:
    entry = json.loads((config.ROOT / ".mcp.json").read_text("utf-8"))["mcpServers"]["python-docs"]
    params = StdioServerParameters(command=entry["command"], args=entry["args"], cwd=config.ROOT)
    start = time.time()
    async with Client(params) as client:
        tools = (await client.list_tools()).tools
        print(f"connected in {time.time() - start:.1f}s; tools: {', '.join(t.name for t in tools)}")
        for name, arguments in CALLS:
            start = time.time()
            result = await client.call_tool(name, arguments)
            text = "\n".join(block.text for block in result.content if block.type == "text")
            print(f"\n=== {name}({json.dumps(arguments)})  {time.time() - start:.1f}s")
            if result.is_error:
                raise SystemExit(f"tool failed: {text}")
            print(text if full else text[:1500] + ("\n[...]" if len(text) > 1500 else ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main("--full" in sys.argv))
