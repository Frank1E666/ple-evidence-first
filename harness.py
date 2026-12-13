"""Task-local observation memory and delivery milestones, independent of the benchmark."""
import json
import re


class Effort:
    """Soft GLM milestones based on reported usage, independent of the host's hard money cap."""
    def __init__(self, *, file_budget=False, publisher=False):
        self.units = 0
        # An explicit file can be read back without another inference. Keep room for
        # construction, one repair and a summary even on a short run.
        self.delivery_at, self.summary_at, self.stop_at = (
            (360_000, 520_000, 600_000) if file_budget else (1_460_000, 2_000_000, 2_350_000)
        )
        if publisher:
            # The publisher verifies files locally and needs no model summary.
            self.delivery_at, self.summary_at, self.stop_at = 135_000, 250_000, 250_000

    def record(self, inputs, outputs):
        self.units += inputs + 4 * outputs

    @property
    def deliver(self):
        return self.units >= self.delivery_at

    @property
    def summarize(self):
        return self.units >= self.summary_at

    @property
    def exhausted(self):
        return self.units >= self.stop_at


class Progress:
    """Reserve a real construction turn for explicit files; allow subsequent repairs."""
    def __init__(self, *, file_budget=False):
        self.last = None
        self.same = 0
        self.next_check = 8 if file_budget else 16
        self.interval = 6 if file_budget else 12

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
        self.next_check = rounds + self.interval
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

    def compact_scripts(self, messages):
        """Keep command IDs paired with results; do not replay huge old shell programs."""
        calls = [c for m in messages if m["role"] == "assistant" for c in m.get("tool_calls", [])
                 if c["function"]["name"] in {"bash", "build_delivery"}]
        for index, call in enumerate(calls[:-2], 1):
            fn = call["function"]
            key = f"cmd-{index}"
            if key in self.items or len(fn["arguments"]) < 4000:
                continue
            self.items[key] = fn["arguments"]
            fn["arguments"] = json.dumps({"command": (
                f"# Historical script folded as {key}; recall_observation('{key}') restores "
                "the original arguments. Read live files before editing.")})

    def recall(self, key):
        if not isinstance(key, str) or not re.fullmatch(r"(?:obs|cmd)-[1-9][0-9]*", key):
            return "error: expected an observation id such as obs-12"
        if key not in self.items:
            return "error: unknown observation; copy an id from a stored tool result"
        kind = "command arguments" if key.startswith("cmd-") else "tool output"
        return f"Historical {kind}. Re-read changed files for their current state.\n" + self.items[key]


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
        " Read templates before coding. Load and populate their exact nested keys, including units;"
        " adding alternative top-level names does not populate a template. Reconcile the same values"
        " across drawings, tables and structured data. A header or an empty layout is not a result."
        " Split large generators into small runnable sections. Save them to disk as you go, then"
        " assemble from those sections. Avoid writing one giant command that could be truncated."
        " For tabular work, check data-row counts and reconcile detail against totals. If no rows apply,"
        " justify that from the source rather than inventing records. For spreadsheets inspect formulas"
        " and their source cells, not just cached values. Rebuild after a calculation changes."
        " Do not substitute placeholders for evidence. Reopen your actual outputs."
        " Large old tool results may be folded; use recall_observation to retrieve exactly what was shown."
    )
    if model == "glm-5.2":
        return common + (
            " Batch related source reads. Print compact summaries and schema shapes rather than whole books."
            " For archives, reserve the first few turns for the brief and essential inputs, then create a"
            " runnable end-to-end generator immediately. Aim to have it on disk by response 8. Publish a"
            " supported draft before optimizing. Use a temporary archive and os.replace after validation;"
            " do not destroy an earlier usable deliverable on a failed rebuild."
            " This is a text-only model. Use scripts for PDF text, vector geometry, tables and numerical"
            " image analysis. Never assume you have seen an image or invent missing readings."
        )
    return common + " When drawings matter, inspect targeted PNG crops with view_image."
