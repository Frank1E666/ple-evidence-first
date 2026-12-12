"""Task-local observation memory and delivery milestones, independent of the benchmark."""
import re


class Progress:
    """Reserve a real construction turn for explicit files; allow subsequent repairs."""
    def __init__(self):
        self.last = None
        self.same = 0
        self.next_check = 16

    def observe(self, name, content):
        # Repeated empty success messages alone do not indicate stalled work.
        if name != "bash" or len(content.partition("\n")[2].strip()) < 8:
            self.last, self.same = None, 0
            return
        self.same = self.same + 1 if self.last == content else 1
        self.last = content

    def trigger(self, rounds):
        if self.same >= 3:
            reason = "repeated_output"
        elif rounds >= self.next_check:
            reason = "milestone"
        else:
            return None
        self.last, self.same = None, 0
        self.next_check = rounds + 12
        return reason


class Observations:
    """Keep recent tool messages intact and allow exact recall of older displayed text."""
    def __init__(self):
        self.items = {}
        self.compacted = set()

    def compact(self, messages, recent=6):
        tools = [m for m in messages if m["role"] == "tool"]
        for index, msg in enumerate(tools[:-recent], 1):
            text = msg["content"]
            if index in self.compacted or len(text) <= 1600:
                continue
            key = f"obs-{index}"
            self.items[key] = text
            self.compacted.add(index)
            msg["content"] = (
                text[:460] + f"\n[Stored observation {key}, {len(text)} characters. "
                f"recall_observation('{key}') restores this historical output, not the current file.]\n"
                + text[-340:]
            )

    def recall(self, key):
        if not isinstance(key, str) or not re.fullmatch(r"obs-[1-9][0-9]*", key):
            return "error: expected an observation id such as obs-12"
        if key not in self.items:
            return "error: unknown observation; copy an id from a stored tool result"
        return "Historical tool output. Re-read changed files for their current state.\n" + self.items[key]


def model_tools(tools, model):
    if model != "glm-5.2":
        return tools
    return [t for t in tools if t["function"]["name"] != "view_image"]


def prompt(model):
    common = (
        " Treat the first complete, evidence-backed draft as a milestone, not the final step."
        " Work in a reusable script outside the output directory so one run builds every required file."
        " Keep a compact working ledger of input paths, units, unresolved assumptions, and checks."
        " Make a first pass across all required items before optimizing any single one."
        " Retain the original schemas and file names. A table header or an empty layout is not a result."
        " For tabular work, check data-row counts and reconcile detail against totals. If no rows apply,"
        " justify that from the source rather than inventing records. For spreadsheets inspect formulas"
        " and their source cells, not just cached values. Rebuild after a calculation changes."
        " Do not substitute placeholders for evidence. Reopen your actual outputs."
        " Large old tool results may be folded; use recall_observation to retrieve exactly what was shown."
    )
    if model == "glm-5.2":
        return common + (
            " This is a text-only model. Use scripts for PDF text, vector geometry, tables and numerical"
            " image analysis. Never assume you have seen an image or invent missing readings."
        )
    return common + " When drawings matter, inspect targeted PNG crops with view_image."
