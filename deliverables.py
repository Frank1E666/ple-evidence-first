"""Read-only structural feedback for a requested output, not a correctness judge."""
import csv
import io
import json
import posixpath
import re
from pathlib import Path
import shlex
import stat
import sys
import zipfile
import zlib


TOOL = {"type": "function", "function": {
    "name": "verify_delivery",
    "description": "Check a deliverable file, ZIP or output directory in the task container. "
                   "Returns a short inventory. Checks structure, not correctness or completeness.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"], "additionalProperties": False},
}}

FILE_LIMIT = 95 << 20
TOTAL_LIMIT = 256 << 20
MAX_ENTRIES = 2000
RESERVED = {"tests", "grader", "graders", "verifier", "reference", "artifacts", ".apps_data", ".git"}


def requested_paths(instruction, workdir):
    """Only unambiguous backtick-quoted output directives; never guess from input filenames."""
    # The project identified by the task can be a subfolder of the shell's cwd.
    project = re.match(r"(?i)\s*you are working in\s+\x60(/[^\x60\n]+)\x60", instruction)
    if project and ".." not in project[1].split("/"):
        workdir = project[1]
    paths = re.findall(
        r"(?i)\b(?:write (?:your |the )?(?:deliverable|output|result) to|"
        r"hand back|save (?:the )?(?:output|result) (?:to|as))\s+\x60([^\x60\n]+)\x60",
        instruction)
    resolved = {posixpath.normpath(posixpath.join(workdir, p)) for p in paths
                if p and ".." not in p.split("/")}
    return {p for p in resolved if not RESERVED.intersection(p.split("/"))}


def sparse_table(data, suffix):
    """A header is not evidence of a populated table. Never infer expected row counts."""
    try:
        text = data.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(text, newline=""), delimiter="\t" if suffix == ".tsv" else ",",
                          strict=True)
        return sum(1 for row in rows if any(cell.strip() for cell in row)) < 2
    except (UnicodeDecodeError, csv.Error):
        return False  # Unknown encoding or dialect: don't claim the table is empty.


def archive_files(path, review=None):
    """Check paths and declared sizes before streaming any payload; never extract."""
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRIES or sum(e.file_size for e in entries) > TOTAL_LIMIT:
            raise ValueError("ZIP exceeds inspection budget")
        seen, files = set(), []
        for e in entries:
            name = e.orig_filename.rstrip("/")
            mode = stat.S_IFMT(e.external_attr >> 16)
            if (not name or ":" in name or "\\" in name or "\0" in name
                    or any(part in ("", ".", "..") for part in name.split("/"))
                    or mode not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError("Unsafe ZIP member")
            if name.casefold() in seen:
                raise ValueError("Duplicate ZIP member: " + name[:120])
            seen.add(name.casefold())
            if not e.is_dir():
                if not e.file_size or e.flag_bits & 1:
                    raise ValueError("Empty or encrypted ZIP member: " + name[:120])
                if e.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError("Use standard stored or deflated ZIP members")
                files.append(e)
        for e in files:
            with archive.open(e) as stream:
                suffix = Path(e.filename).suffix.lower()
                if (review is not None and suffix in {".csv", ".tsv"} and e.file_size <= 65536
                        and sparse_table(stream.read(), suffix)):
                    review.append(e.filename[:160])
                while stream.read(65536):
                    pass  # Force CRC validation without materializing the file in memory.
        return [e.filename for e in files]


def inspect_output(path):
    if not path.name or ".." in path.parts or RESERVED.intersection(path.parts):
        raise ValueError("Choose a specific deliverable, not an input or system directory")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlink paths are not deliverables")
    if not path.exists():
        raise ValueError("Deliverable not found")
    directory = path.is_dir()
    kind = "directory" if directory else "file"
    files, review, total = [], [], 0
    for i, item in enumerate(path.rglob("*") if directory else [path]):
        if i >= MAX_ENTRIES:
            raise ValueError("Too many entries to inspect")
        if item.name in RESERVED or item.is_symlink():
            raise ValueError("Reserved path or symlink in output")
        if item.is_dir():
            continue
        size = item.stat().st_size
        total += size
        if not item.is_file() or not size:
            raise ValueError("Not a nonempty regular file: " + item.name[:120])
        if size > FILE_LIMIT or total > TOTAL_LIMIT:
            raise ValueError("Output exceeds artifact size limit")
        if not directory and item.suffix.lower() == ".zip":
            kind, files = "zip", archive_files(item, review)
        else:
            files.append(item.relative_to(path).as_posix() if directory else item.name)
    if not files:
        raise ValueError("No files in deliverable")
    return dict(kind=kind, bytes=total, count=len(files), files=[name[:160] for name in sorted(files)[:20]],
                tables_with_at_most_one_record=review[:20])


async def verify(session, path):
    """Run this module in the task's Python, never open task paths on the host."""
    if not isinstance(path, str) or not path.strip() or "\0" in path:
        return json.dumps(dict(ok=False, path=path, error="Expected a nonempty path"))
    command = shlex.join(["python3", "-I", "-B", "-c", Path(__file__).read_text(encoding="utf-8"), path])
    result = await session.exec(command, timeout_sec=15)
    if result.get("timed_out") or result.get("truncated") or result["exit_code"]:
        return json.dumps(dict(ok=False, path=path, error="Inspection failed or timed out"))
    try:
        return json.dumps(json.loads(result["output"]))
    except json.JSONDecodeError:
        return json.dumps(dict(ok=False, path=path, error="Invalid inspection output"))


if __name__ == "__main__":
    target = sys.argv[1]
    try:
        report = dict(ok=True, path=target, scope="structure_only", **inspect_output(Path(target)))
    except (OSError, ValueError, zipfile.BadZipFile, NotImplementedError, zlib.error, EOFError) as exc:
        report = dict(ok=False, path=target, error=str(exc)[:200])
    print(json.dumps(report))
