"""Task-scoped MCP tools. Only the evaluator's task bridge can reach a server."""
import asyncio
import json
import re

if __package__:
    from . import taskbridge
else:
    import taskbridge


def function(name, description, parameters):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}


CATALOG = [
    function("mcp_find", "Find task tools by keyword. Empty query browses; use next_offset for more.", {
        "type": "object", "properties": {"query": {"type": "string"},
                                         "offset": {"type": "integer", "minimum": 0}},
        "required": ["query"]}),
    function("mcp_call", "Call a name from mcp_find. Pass arguments as a JSON object encoded as text.", {
        "type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
        "required": ["name", "arguments"]}),
]


def render(reply):
    parts = []
    for item in reply.get("content", []):
        if item["type"] == "text":
            parts.append(item["text"])
        elif item["type"] == "resource_link":
            parts.append(item["uri"])
        elif item["type"] == "resource" and "text" in item["resource"]:
            parts.append(item["resource"]["text"])
        else:
            parts.append(f"[{item['type']} content not shown]")
    if reply.get("structuredContent") is not None:
        parts.append(json.dumps(reply["structuredContent"], ensure_ascii=False))
    text = "\n".join(parts) or "(no content)"
    return "error: " + text if reply.get("isError") else text


class Registry:
    def __init__(self, entries):
        self.entries = entries
        self.prompt, self.tools = "", []
        if not entries:
            return
        if len(entries) <= 12:
            for name, (_, tool) in entries.items():
                schema = {k: v for k, v in tool["inputSchema"].items() if k != "$schema"}
                self.tools.append(function(name, tool["description"][:1024],
                                           schema or {"type": "object", "properties": {}}))
            if len(json.dumps(self.tools)) <= 12000:
                self.prompt = "Use the mcp_ functions to interact with the task's applications."
                return
        self.tools = CATALOG
        self.prompt = (f"The task has {len(entries)} MCP tools. Use mcp_find to locate their "
                       "names and input schemas, then mcp_call to run them.")

    def find(self, query, offset):
        if not isinstance(query, str) or type(offset) is not int or offset < 0:
            return "error: mcp_find expects text query and a nonnegative integer offset"
        words = re.findall(r"[^\W_]+", query.casefold())

        def score(name):
            tool = self.entries[name][1]
            title = (name + " " + tool["name"]).casefold()
            description = tool["description"].casefold()
            return sum(3 * (w in title) + (w in description) for w in words)

        matches = [n for n in sorted(self.entries, key=score, reverse=True) if not words or score(n)]
        if offset >= len(matches):
            return "No matches. Try fewer keywords or browse with an empty query at offset 0."
        page = {}
        size = 0
        for name in matches[offset:offset+5]:
            tool = self.entries[name][1]
            spec = {"description": tool["description"][:400], "parameters": tool["inputSchema"]}
            size += len(json.dumps(spec))
            if page and size > 12000:
                break
            page[name] = spec
        end = offset + len(page)
        return json.dumps({"tools": page, "next_offset": end if end < len(matches) else None},
                          ensure_ascii=False)

    async def execute(self, name, args):
        if self.tools is CATALOG:
            if name == "mcp_find":
                return self.find(args.get("query"), args.get("offset", 0))
            if name != "mcp_call":
                return "error: use mcp_find to look up a tool, then mcp_call"
            name = args.get("name")
            try:
                args = json.loads(args.get("arguments"))
            except (TypeError, ValueError):
                return "error: arguments must be a JSON-encoded object"
        if not isinstance(name, str) or name not in self.entries:
            return "error: unknown MCP tool; check the advertised names"
        if not isinstance(args, dict):
            return "error: MCP tool arguments must be an object"
        client, tool = self.entries[name]
        try:
            return render(await client.call_tool(tool["name"], args))
        except (taskbridge.MCPError, taskbridge.TaskError) as exc:
            return f"error: {name}: {exc}. Check the arguments and state before retrying."


async def discover(session):
    entries = {}
    for server in getattr(session, "mcp_servers", []):
        left = session.time_left()
        if left is not None and left <= 15:
            break
        client = taskbridge.MCPClient(session, server["url"])
        try:
            async with asyncio.timeout(30 if left is None else min(30, left - 15)):
                await client.initialize()
                tools = await client.list_tools()
        except (taskbridge.MCPError, taskbridge.TaskError, TimeoutError) as exc:
            await session.log(f"MCP {server['name']} unavailable: {type(exc).__name__}: {exc}")
            continue
        for tool in tools:
            # A per-task ID keeps routed names distinct even after sanitization and truncation.
            label = re.sub(r"[^a-zA-Z0-9_-]", "_", server["name"] + "__" + tool["name"])
            entries[f"mcp_{len(entries)}_{label}"[:64]] = (client, tool)
    return Registry(entries)
