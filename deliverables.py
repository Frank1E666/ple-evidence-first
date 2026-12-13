"""Read-only structural feedback for a requested output, not a correctness judge."""
from contextlib import chdir, redirect_stdout
import csv
import filecmp
from hashlib import sha256
import io
import json
import posixpath
import re
from pathlib import Path
import shlex
import stat
import runpy
import sys
import tempfile
import uuid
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
    """Read explicit output directives, not source examples or optional side files."""
    # The project identified by the task can be a subfolder of the shell's cwd.
    project = re.match(r"(?i)\s*you are working in\s+\x60(/[^\x60\n]+)\x60", instruction)
    if project and ".." not in project[1].split("/"):
        workdir = project[1]
    paths = re.findall(
        r"(?i)\b(?:write (?:your |the |the final )?(?:deliverable|output|result) to|"
        r"submit(?=\s+\x60(?:submission|outputs?|deliverables?)/)|"
        r"hand back|save (?:the )?(?:output|result) (?:to|as))\s+\x60([^\x60\n]+)\x60",
        instruction)
    # A program's default output is not a second submission. Limit plain
    # paths to the required script immediately following an output heading.
    program = re.search(
        r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?expected outputs?:?[ \t]*\r?\n"
        r"(?:[ \t]*[-=]{3,}[ \t]*\r?\n)?\s*(?:one|a) (?:self-contained )?python script at "
        r"(\x60?)((?:outputs?|deliverables?|submission)/[\w./-]+\.py)\1(?=\s|[.,;](?:\s|$)|$)",
        instruction)
    if program and not re.match(r"(?i)\s*(?:is\s+)?\(?optional\b", instruction[program.end():]):
        paths.append(program[2])
    resolved = {posixpath.normpath(posixpath.join(workdir, p)) for p in paths
                if p and ".." not in p.split("/")}
    return {p for p in resolved if not RESERVED.intersection(p.split("/"))}


def listed_members(instruction):
    """Advisory root files and directories from an explicit delivery list."""
    anchor = re.search(r"(?i)(?:\.zip\x60\*{0,2},?\s+containing\b|"
                       r"write these \w+ files\b|what you must deliver\b)", instruction)
    if not anchor:
        return []
    names = []
    for row in instruction[anchor.end():].splitlines():
        if re.match(r"^#{1,3}\s+[A-Za-z]", row):
            break
        match = re.match(r"^\s*(?:#{1,4}\s+)?(?:\*\*)?(?:\d+[.)]|[-|*])\s+"
                         r"\x60([\w.-]{1,100}\.[a-zA-Z0-9]{2,6}|[\w-][\w.-]{0,99}/)\x60", row)
        if not match or re.search(r"(?i)\b(?:optional|example|alternative)\b", row[match.end():]):
            continue
        name = match[1]
        if not re.search(r"_[A-Z]\.", name) and name not in names:
            names.append(name)
    return names if len(names) <= 20 else []


def sparse_table(data, suffix):
    """A header is not evidence of a populated table. Never infer expected row counts."""
    try:
        text = data.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(text, newline=""), delimiter="\t" if suffix == ".tsv" else ",",
                          strict=True)
        return sum(1 for row in rows if any(cell.strip() for cell in row)) < 2
    except (UnicodeDecodeError, csv.Error):
        return False  # Unknown encoding or dialect: don't claim the table is empty.


def has_slot(value):
    if isinstance(value, dict):
        return any(has_slot(v) for v in value.values())
    if isinstance(value, list):
        return any(has_slot(v) for v in value)
    return value is None or isinstance(value, str) and value.startswith("<") and value.endswith(">")


MISSING = object()


def slots(sample, output=MISSING, prefix=""):
    """Walk matching containers; a flat key cannot substitute for a nested slot."""
    if isinstance(sample, dict):
        actual = output if isinstance(output, dict) else {}
        # A lone placeholder key denotes a map indexed by real project IDs.
        if len(sample) == 1 and has_slot(next(iter(sample))):
            shape, = sample.values()
            sample = {key:shape for key in actual if key.strip() and not has_slot(key)} or sample
        for key, item in sample.items():
            escaped = key.replace("~", "~0").replace("/", "~1")
            yield from slots(item, actual.get(key, MISSING), f"{prefix}/{escaped}")
    elif isinstance(sample, list):
        actual = output if isinstance(output, list) else []
        for i, item in enumerate(sample):
            yield from slots(item, actual[i] if i < len(actual) else MISSING, f"{prefix}/{i}")
    elif has_slot(sample):
        yield prefix, output


def slot_review(sample, output):
    """Unknown values are questions to review, not proof of an invalid design."""
    count = 0
    missing, pending = [], []
    for pointer, value in slots(sample, output):
        count += 1
        if value is MISSING:
            missing.append(pointer)
        elif (value is None or (isinstance(value, (list, dict)) and not value)
              or (isinstance(value, str) and (not value.strip() or has_slot(value.strip())))):
            pending.append(pointer)
    return count, missing, pending


def template_hint(sample, output):
    """Report possible unfilled branches, not correctness. Extra keys alone are legal."""
    if not isinstance(sample, dict):
        return ""
    if not isinstance(output, dict):
        return "Expected a JSON object like the template; review the root type."
    absent = [key for key in sample if key not in output]
    stale = [key for key, v in sample.items() if key in output and output[key] == v and has_slot(v)]
    total, missing, pending = slot_review(sample, output)
    if not (absent or missing or pending):
        return ""
    return (f"missing keys ({len(absent)}): {repr(absent[:5])[:100]}; "
            f"unchanged branches with template slots ({len(stale)}): {repr(stale[:8])[:160]}; "
            f"additional top-level keys: {len(output.keys() - sample.keys())}; "
            f"of {total} template slots: missing {len(missing)}, still blank {len(pending)}. "
            f"Review JSON paths: {repr((missing + pending)[:8])[:330]}")


def templates_for(path, *, output_names=True):
    # A sibling directory, not a recursive search through unrelated project files.
    if path.parent.name.lower() not in {"output", "outputs", "deliverables"}:
        return {}
    folder = path.parent.parent / "templates"
    if folder.is_symlink() or not folder.is_dir():
        return {}
    sources = {p.name: p for p in sorted(folder.iterdir())
               if not p.name.startswith(".") and not p.is_symlink() and p.is_file()}
    if not output_names:
        return sources
    # Match report_TEMPLATE.xlsx to report.xlsx. Do not guess between aliases
    # on case-sensitive filesystems, or advertise an alias as a real path.
    aliases = {}
    for name, p in sources.items():
        output = re.sub(r"(?i)_template(?=\.[^.]+$)", "", name)
        if output != name and output not in sources:
            aliases[output] = p if output not in aliases else None
    return {**sources, **{k: v for k, v in aliases.items() if v is not None}}


def template_map(path):
    result = {}
    for name, p in list(templates_for(path, output_names=False).items())[:24]:
        if p.suffix.lower() != ".json" or p.stat().st_size > 524288:
            result[name[:128]] = "file"
            continue
        try:
            sample = json.loads(p.read_bytes())
            counts = {k[:72]: sum(1 for _ in slots(v)) for k, v in sample.items()} if isinstance(sample, dict) else {}
            result[name[:128]] = {"slots_by_branch": dict(list(counts.items())[:32])}
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            result[name[:128]] = "check JSON syntax or nesting"
    return result


def inspect_template(sample, stream):
    if sample is None:
        return ""
    if sample.stat().st_size > 524288:
        return ""
    try:
        return template_hint(json.loads(sample.read_bytes()), json.load(stream))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return "Check JSON syntax and nesting in the output and its matching template."


def archive_files(path, review=None, template_review=None):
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
        samples = templates_for(path) if template_review is not None else {}
        for e in files:
            with archive.open(e) as stream:
                suffix = Path(e.filename).suffix.lower()
                if template_review is not None and suffix == ".json" and e.file_size <= 524288:
                    hint = inspect_template(samples.get(e.filename), stream)
                    if hint:
                        template_review.append(f"{e.filename[:120]}: {hint}")
                if (review is not None and suffix in {".csv", ".tsv"} and e.file_size <= 65536
                        and sparse_table(stream.read(), suffix)):
                    review.append(e.filename[:160])
                while stream.read(65536):
                    pass  # Force CRC validation without materializing the file in memory.
        return [e.filename for e in files]


def check_path(path):
    if not path.name or ".." in path.parts or RESERVED.intersection(path.parts):
        raise ValueError("Choose a specific deliverable, not an input or system directory")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlink paths are not deliverables")


def inspect_output(path):
    check_path(path)
    if not path.exists():
        raise ValueError("Deliverable not found")
    directory = path.is_dir()
    kind = "directory" if directory else "file"
    files, review, templates, total = [], [], [], 0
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
            kind, files = "zip", archive_files(item, review, templates)
        else:
            files.append(item.relative_to(path).as_posix() if directory else item.name)
    if not files:
        raise ValueError("No files in deliverable")
    if not directory and path.suffix.lower() == ".py":
        kind = "python"
        try:
            # Compile only. Never run a proposed program or import its dependencies.
            compile(path.read_bytes(), path.name, "exec", dont_inherit=True)
        except SyntaxError as exc:
            raise ValueError(f"Syntax error at line {exc.lineno}: {exc.msg}") from exc
    if not directory and path.suffix.lower() == ".json" and total <= 524288:
        with path.open("rb") as stream:
            hint = inspect_template(templates_for(path).get(path.name), stream)
        if hint:
            templates.append(hint)
    result = dict(kind=kind, bytes=total, count=len(files), files=[name[:160] for name in sorted(files)[:20]],
                  tables_with_at_most_one_record=review[:20], template_review=templates[:4])
    if kind == "zip":
        # Empty directory entries are not delivered documents. Don't infer
        # missing members from the truncated file preview.
        roots = {name.split("/", 1)[0] + "/" if "/" in name else name for name in files}
        if len(roots) <= 100 and all(len(name) <= 160 for name in roots):
            result["zip_roots"] = sorted(roots)
    return result


def primary_template(target, members):
    """Consider only a unique, bounded, nested JSON form explicitly requested by the task."""
    check_path(target)
    forms = [n for n in members if n.lower().endswith(".json")]
    if len(forms) != 1:
        return None
    name, = forms
    path = templates_for(target).get(name)
    if not path or path.stat().st_size > 12000:
        return None
    sample = json.loads(path.read_bytes())
    if isinstance(sample,dict) and any(
            isinstance(v,(dict,list)) and has_slot(v) for v in sample.values()):
        return dict(name=name, sample=sample)


def is_register(layout):
    if len(layout)!=1:
        return False
    header,=layout.values()
    return {"document","clause","value"} <= {col.strip().casefold() for col in header}


def sheet_headers(template):
    from openpyxl import load_workbook
    book=load_workbook(template,read_only=True,keep_links=False)
    try:
        return {s.title:[str(v) if v is not None else "" for v in next(s.values,())]
                for s in book}
    finally:
        book.close()


def publish_in_task(target, members, script, *, primary=None, seed=None, rendering=False):
    """The task bridge launches this in a dedicated task-side Python process."""
    check_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    project = target.parent.parent if target.parent.name in {"output", "outputs", "deliverables"} else target.parent
    samples = templates_for(target)

    def save(*, final=False):
        files = {}
        ignored = []
        for name in members:
            if Path(name).name != name or name in (".", "..") or name in RESERVED:
                raise ValueError("Expected a named file at ZIP root")
            path = stage/name
            if path.is_symlink():
                raise ValueError("Cannot package symlinks")
            if not path.is_file():
                continue
            if not path.stat().st_size:
                ignored.append(f"empty_required: {name}")
                continue
            if name in samples and filecmp.cmp(path, samples[name], shallow=False):
                ignored.append(f"unchanged_template: {name}")
                continue
            files[name] = path
        if not files:
            if not final:
                return
            detail = "; ".join(ignored) or ("other_names" if any(stage.iterdir()) else "nothing_written")
            raise ValueError(f"No new files in OUT ({detail}). Save the named results directly under OUT.")
        if sum(p.stat().st_size for p in files.values()) > TOTAL_LIMIT:
            raise ValueError("Draft exceeds the archive budget")
        if seed and (seed["name"] not in files
                     or sha256(files[seed["name"]].read_bytes()).hexdigest() != seed["sha256"]):
            raise ValueError("Generator changed the verified primary record")
        if target.exists() and set(archive_files(target)) - files.keys():
            if not final:
                # The next revision starts with an empty OUT. Let it catch up.
                return
            raise ValueError("Rebuild dropped existing files; prior ZIP retained")
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            candidate = Path(tmp)/target.name
            with zipfile.ZipFile(candidate, "x", compression=zipfile.ZIP_DEFLATED) as z:
                for name, item in files.items():
                    z.write(item, name)
            inspect_output(candidate)
            candidate.replace(target)
        return sorted(files)

    with tempfile.TemporaryDirectory() as scratch, chdir(project), redirect_stdout(None):
        stage = Path(scratch)
        if primary:
            # A JSON answer is data. It is never loaded as Python source.
            if primary not in members or Path(primary).name != primary:
                raise ValueError("Not a requested primary file")
            (stage/primary).write_bytes(Path(script).read_bytes())
            return save(final=True)
        if seed:
            name = seed["name"]
            if name not in members or Path(name).name != name or name not in archive_files(target):
                raise ValueError("No matching primary record")
            with zipfile.ZipFile(target) as z:
                data = z.read(name)
            if sha256(data).hexdigest() != seed["sha256"]:
                raise ValueError("Seed differs from the first delivery")
            (stage/name).write_bytes(data)
        if rendering:
            data=json.loads(Path(script).read_bytes())
            prior=set(archive_files(target)) if target.exists() else set()
            if (not isinstance(data,dict) or set(data) & prior or not (set(data)|prior)<=set(members)
                    or any(Path(n).name!=n or n in RESERVED for n in members)):
                raise ValueError("Only new, explicitly requested root files may be rendered")
            if prior:
                with zipfile.ZipFile(target) as z:
                    for name in prior:
                        (stage/name).write_bytes(z.read(name))
            written,rejected=render(stage,samples,data,save)
            return dict(ok=bool(written),published=sorted(prior|set(written)),rejected=rejected)
        runpy.run_path(script, init_globals={"OUT": stage, "checkpoint": save}, run_name="__main__")
        return save(final=True)


async def publish(session, target, members, program, timeout, *, seed=None):
    if not isinstance(program, str) or not program.strip():
        return dict(ok=False, error="Expected a complete Python program")
    script = f"/tmp/ple-{uuid.uuid4().hex}.py"
    await session.write_file(script, program)
    return await task_check(session, [target, "publish", script, json.dumps(members), json.dumps(seed)], timeout)


async def publish_record(session, target, name, value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    data = f"/tmp/ple-{uuid.uuid4().hex}.json"
    await session.write_file(data, text)
    result = await task_check(session, [target, "record", data, name], 20)
    if result["ok"] and result["sha256"] != sha256(text.encode()).hexdigest():
        raise ValueError("Primary readback differs from the requested bytes")
    return result


async def publish_documents(session,target,members,values,seed):
    data=f"/tmp/ple-{uuid.uuid4().hex}.json"
    await session.write_file(data,json.dumps(values,ensure_ascii=False,allow_nan=False))
    return await task_check(session,[target,"render",data,json.dumps(members),json.dumps(seed)],60)


async def verify(session, path, *, plan=False):
    """Run this module in the task's Python, never open task paths on the host."""
    if not isinstance(path, str) or not path.strip() or "\0" in path:
        return json.dumps(dict(ok=False, path=path, error="Expected a nonempty path"))
    args = [path, "plan"] if plan else [path]
    return json.dumps(await task_check(session, args, 15))


async def task_check(session, args, timeout):
    program = Path(__file__).read_text(encoding="utf-8")
    if args[1:2]==["render"]:
        program = Path(__file__).with_name("office.py").read_text(encoding="utf-8")+"\n"+program
    command = shlex.join(["python3", "-I", "-B", "-c", program, *args])
    result = await session.exec(command, timeout_sec=timeout)
    if result.get("timed_out") or result.get("truncated"):
        return dict(ok=False, path=args[0], error="Inspection failed or timed out")
    if result["exit_code"]:
        return dict(ok=False, path=args[0], error=result["output"][-1200:])
    try:
        return json.loads(result["output"])
    except json.JSONDecodeError:
        return dict(ok=False, path=args[0], error="Invalid inspection output")


if __name__ == "__main__":
    target = sys.argv[1]
    try:
        if sys.argv[2:] == ["plan"]:
            check_path(Path(target))
            report = dict(ok=True, path=target, templates=template_map(Path(target)))
        elif sys.argv[2:3] == ["primary"]:
            names = json.loads(sys.argv[3])
            books = [n for n in names if n.lower().endswith(".xlsx")]
            templates = templates_for(Path(target))
            report = dict(ok=True,form=primary_template(Path(target),names),
                          books={n:sheet_headers(templates[n]) for n in books}
                                if all(n in templates for n in books) else {})
        elif sys.argv[2:3] == ["render"]:
            report = publish_in_task(Path(target),json.loads(sys.argv[4]),sys.argv[3],
                                     seed=json.loads(sys.argv[5]),rendering=True)
        elif sys.argv[2:3] == ["record"]:
            name = sys.argv[4]
            publish_in_task(Path(target),[name],sys.argv[3],primary=name)
            with zipfile.ZipFile(target) as z:
                report = dict(ok=True,name=name,sha256=sha256(z.read(name)).hexdigest())
        elif sys.argv[2:3] == ["publish"]:
            names = publish_in_task(Path(target), json.loads(sys.argv[4]), sys.argv[3],seed=json.loads(sys.argv[5]))
            report = dict(ok=True, path=target, published=names)
        else:
            report = dict(ok=True, path=target, scope="structure_only", **inspect_output(Path(target)))
    except (OSError, ValueError, zipfile.BadZipFile, NotImplementedError, zlib.error, EOFError) as exc:
        report = dict(ok=False, path=target, error=str(exc)[-1200:])
    print(json.dumps(report))
