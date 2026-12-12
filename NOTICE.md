# Attribution and modifications

`candidate/serve.py`, `candidate/taskbridge.py`, `candidate/requirements.txt`
and `candidate/submission.yaml` originate from Google Research PLE's minimal
sample at commit `5cf736f8b6e6f28eea71cae52de0c3bedaa88fa2`.
Google's copyright notices and Apache-2.0 license are retained.

Local modifications on 2026-12-11: introduce request deadline admission,
bound summary requests and retry backoff, select one retry owner, and rename
the entry. `request_budget.py`, CPU tests and offline comparison tooling are
new pilot code produced with AI assistance. No upstream acceptance is claimed.

The unmodified upstream checkout is the control for the original offline
deadline tests. Its source hash and the candidate hashes appear in those results.

The later `pilot/serve.py` derives from the same minimal starter and local
candidate. `pilot/taskbridge.py` and requirements retain the upstream versions.
Additional modifications: shared image transport, Qwen request format, monetary
reservation/settlement, fail-stop on unknown usage, and a shortened task budget.
The real-pilot control is explicitly an ADAPTED minimal, not an unmodified
official submission. Both arms share these additions; only their request timing
policy differs. New scripts/modules/tests were produced with AI assistance.

The competition candidate dated 2026-12-12 extends the minimal starter with
runtime MCP discovery, PNG observations, task-side output inspection, a
delivery window and a distinct personal-API development profile. Adapted
files retain Google's copyright notices. The local simulation and deployment
tools are not part of the entry; they do not generate competition artifacts.
