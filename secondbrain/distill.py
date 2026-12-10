"""Distillation layer — turn raw transcripts into clean structured knowledge.

Runs the `claude` CLI in headless mode (`claude -p`), which uses your Claude
subscription rather than the metered API. For each conversation that hasn't been
distilled yet it produces:
  - a clean structured summary (TL;DR / decisions / open questions / entities),
    inserted at the top of the conversation file,
  - the conversation's topic slugs and any speakers it could identify, recorded in the
    frontmatter (confidently identified SPEAKER_xx labels are replaced by the name), and
  - durable knowledge appended to living per-topic notes in topics/.

Fail-hard: if the CLI errors or returns an unparseable response, we raise rather
than silently writing a bad note.
"""
import fcntl
import os
import re
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path

import yaml

from secondbrain import config, util
from secondbrain.store import parse_conversation, list_conversations

SUMMARY_MARK = "<!-- DISTILLED SUMMARY (auto-generated) -->"
RAW_MARK = "<!-- RAW TRANSCRIPT -->"

PROMPT_TEMPLATE = """You are the distillation engine for a personal "second brain". \
You are given the RAW, error-prone speech-to-text transcript of a spoken conversation. \
The audio was far-field, so expect transcription errors: names, acronyms and domain terms \
often come out as similar-sounding ordinary words. Use context to silently correct obvious \
errors. Do NOT invent facts that are not in the transcript.

{glossary_block}

{roster_block}

Participants in this conversation: {participants}

Existing topic notes you may append to (slug | title). Reuse an existing slug when the \
conversation touches that topic; otherwise create a new concise kebab-case slug:
{topic_index}

Output EXACTLY in the following format and NOTHING else (no preamble, no code fences):

===TITLE===
<a concise 4-8 word title naming what this conversation was actually about; no date, no quotes>
===SPEAKERS===
<Only if the transcript uses SPEAKER_xx labels AND the text clearly identifies who a speaker \
is (addressed by name, introduces themselves, unmistakable role), output one line per \
identified speaker:>
SPEAKER_00 | <name, spelled as in the roster or participants list when the person is on either> | <high|medium> | <brief evidence>
<Use high only when the transcript leaves no real doubt: high-confidence names replace the \
SPEAKER_xx labels in the stored transcript. Omit speakers you are not sure about. Write \
"- none" if you identified nobody or the speakers are already named.>
===SUMMARY===
## TL;DR
<2-4 sentence plain-language summary of what this conversation was about>

## Decisions
<bullet list of decisions/conclusions reached; "- none" if truly none>

## Open questions
<bullet list of unresolved questions raised; "- none" if none>

## Entities
- People: <names mentioned>
- Projects/Systems: <projects, systems, components, tools mentioned>

===TOPICS===
<For each durable topic this conversation contributes knowledge to, output a block:>
### <slug> | <Human Title>
<1-5 standalone bullets of durable knowledge to remember about this topic — written so \
they make sense months later without the transcript, naming people rather than SPEAKER_xx \
labels. "- none" blocks are not allowed; only include topics that genuinely gained knowledge.>
===END===

RAW TRANSCRIPT:
{transcript}
"""

_MARKER_RE = re.compile(r"===(TITLE|SPEAKERS|SUMMARY|TOPICS|END)===")
_SPEAKER_LABEL_RE = re.compile(r"SPEAKER_\d+")
_SPEAKER_PREFIX_RE = re.compile(r"(?m)^(SPEAKER_\d+):")

_thread_lock = threading.RLock()
_lock_held = False


@contextmanager
def _one_at_a_time():
    """Serialize everything that rewrites conversation and topic notes, across processes:
    the launchd poll, a manual `bin/distill` and `bin/consolidate-topics` all edit the same
    files, and two at once drop each other's changes. Reentrant within a process, so
    distill_all can hold it while calling distill_file. The kernel drops the lock when the
    holder exits, so a crash can't leave it stuck."""
    global _lock_held
    with _thread_lock:
        if _lock_held:  # only the holding thread gets here: this is a nested call
            yield
            return
        with open(config.ROOT / ".distill.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("[distill] another distill/consolidate run holds the lock; waiting for it...",
                      flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            _lock_held = True
            try:
                yield
            finally:
                _lock_held = False


def _atomic_write(path: Path, text: str) -> None:
    """Replace `path` in one step. These notes are not under version control, and a transcript
    is the only copy of a conversation once its audio is pruned, so never leave one half-written."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _as_list(value) -> list[str]:
    """A YAML list field as a list of strings; a bare string counts as a one-item list."""
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value if v]


def find_undistilled() -> list[Path]:
    out = []
    for p in list_conversations():
        fm = parse_conversation(p)["frontmatter"]
        if not fm.get("distilled"):
            out.append(p)
    return out


def _topic_index() -> str:
    lines = []
    for p in sorted(config.TOPICS_DIR.glob("*.md")):
        title = p.stem
        first = p.read_text().splitlines()
        if first and first[0].startswith("# "):
            title = first[0][2:].strip()
        lines.append(f"- {p.stem} | {title}")
    return "\n".join(lines) if lines else "(none yet)"


def _glossary_block() -> str:
    """Prompt paragraph listing the user's domain terms and how speech-to-text mishears them."""
    lines = []
    for entry in config.load_glossary():
        if isinstance(entry, str):
            entry = {"term": entry}
        term = str(entry.get("term") or "").strip()
        if not term:
            continue
        line = f"- {term}"
        heard = _as_list(entry.get("mishearings"))
        if heard:
            line += " <- " + ", ".join(f'"{h}"' for h in heard)
        note = str(entry.get("note") or "").strip()
        if note:
            line += f" ({note})"
        lines.append(line)
    if not lines:
        return ("No domain glossary is configured: infer the intended spelling of project names, "
                "acronyms and technical terms from context.")
    return ("Domain glossary (canonical spelling <- how speech-to-text tends to mishear it). "
            "Wherever the transcript has one of these mishearings, or anything that sounds like "
            "a glossary term in context, write the canonical spelling:\n" + "\n".join(lines))


def _roster_block() -> str:
    """Prompt paragraph listing the people the user talks to, so names come out spelled right
    and SPEAKER_xx labels can be matched to them."""
    lines = []
    for person in config.load_people():
        name = str(person.get("name") or "").strip()
        if not name:
            continue
        line = f"- {name}"
        role = str(person.get("role") or "").strip()
        if role:
            line += f" | {role}"
        aliases = _as_list(person.get("aliases"))
        if aliases:
            line += " | also heard as: " + ", ".join(aliases)
        lines.append(line)
    if not lines:
        return ("No roster of known people is configured: spell names as the transcript best "
                "supports.")
    return ("Known people (canonical name | role | aliases). Spell these names exactly as "
            "written here even when the transcript garbles them, and use the roles and aliases "
            "to work out who is speaking or being discussed:\n" + "\n".join(lines))


def _roster_names() -> dict[str, str]:
    """Casefolded roster name or alias -> canonical roster name."""
    lookup: dict[str, str] = {}
    for person in config.load_people():
        name = str(person.get("name") or "").strip()
        if not name:
            continue
        for key in (name, *_as_list(person.get("aliases"))):
            lookup.setdefault(key.strip().casefold(), name)
    return lookup


def _run_claude(prompt: str) -> str:
    claude = config.resolve_claude_bin()
    proc = subprocess.run(
        [claude, "-p", prompt],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"`claude -p` failed (exit {proc.returncode}): {proc.stderr.strip()[:500]}"
        )
    return proc.stdout


def _clean_name(name: str) -> str:
    """`name` if it can serve as a `Name:` transcript label, else ''."""
    name = " ".join(name.split()).strip("\"'`*")
    if not name or len(name) > 40 or re.search(r"[:<>|\[\]]", name):
        return ""
    if name.casefold() in ("unknown", "none", "n/a") or name.upper().startswith("SPEAKER_"):
        return ""
    return name


def _parse_speakers(block: str) -> list[dict]:
    """Parse `SPEAKER_xx | Name | high|medium | evidence` lines into dicts with keys
    label, name, confidence, evidence. Anything else ("- none", prose, a low-confidence or
    malformed line, a second line for the same label) is dropped."""
    speakers: list[dict] = []
    seen: set[str] = set()
    for line in block.splitlines():
        cells = [c.strip() for c in line.lstrip("-* \t").split("|", 3)]
        if len(cells) < 3:
            continue
        label, name, confidence = cells[0].strip("`*"), _clean_name(cells[1]), cells[2].lower()
        if not _SPEAKER_LABEL_RE.fullmatch(label) or label in seen:
            continue
        if not name or confidence not in ("high", "medium"):
            continue
        seen.add(label)
        speakers.append({
            "label": label,
            "name": name,
            "confidence": confidence,
            "evidence": cells[3] if len(cells) > 3 else "",
        })
    return speakers


def _parse_output(out: str) -> tuple[str, str, list[tuple[str, str, str]], list[dict]]:
    """Return (title, summary_markdown, [(slug, title, body), ...], speakers).

    `speakers` is a list of dicts with keys label, name, confidence, evidence — empty when
    the output has no ===SPEAKERS=== section (it is optional, and older outputs lack it) or
    names nobody. Sections are located by their markers, so their order doesn't matter.
    """
    parts = _MARKER_RE.split(out)
    sections: dict[str, str] = {}
    for name, content in zip(parts[1::2], parts[2::2]):
        sections.setdefault(name, content)
    summary = sections.get("SUMMARY", "").strip()
    if not summary or "TOPICS" not in sections:
        raise RuntimeError(
            "Distillation output missing required markers; refusing to write a bad note.\n"
            f"Got: {out[:400]!r}"
        )

    title_lines = [ln.strip() for ln in sections.get("TITLE", "").splitlines() if ln.strip()]
    conv_title = title_lines[0].strip('"').strip("#").strip() if title_lines else ""

    # One entry per slug: a slug repeated across blocks would otherwise become two entries
    # for the same conversation in one topic note.
    topics: dict[str, tuple[str, str]] = {}
    for block in re.split(r"(?m)^###\s+", sections["TOPICS"]):
        block = block.strip()
        if not block:
            continue
        head, _, body = block.partition("\n")
        if "|" not in head:
            continue
        slug, title = (s.strip() for s in head.split("|", 1))
        slug = util.slugify(slug)
        body = body.strip()
        if not slug or not body or body.lower() == "- none":
            continue
        if slug in topics:
            title, body = topics[slug][0], f"{topics[slug][1]}\n{body}"
        topics[slug] = (title, body)

    return (
        conv_title,
        summary,
        [(slug, title, body) for slug, (title, body) in topics.items()],
        _parse_speakers(sections.get("SPEAKERS", "")),
    )


def _write_summary_into_file(
    md_path: Path,
    summary: str,
    title: str = "",
    topics: list[tuple[str, str, str]] | None = None,
    speakers: list[dict] | None = None,
    stale_topics: list[str] | None = None,
) -> dict[str, str]:
    """Rewrite the conversation file with its summary and distilled frontmatter.

    Frontmatter `topics` becomes whatever was there (minus `stale_topics`, the slugs a
    previous distillation filed this conversation under) plus the new topic slugs.
    Identified speakers join `participants`; with config.DISTILL_AUTO_RELABEL, the
    high-confidence ones also replace their SPEAKER_xx labels in the transcript and are
    recorded in frontmatter `speakers`. Returns the label -> name relabels applied.
    """
    parsed = parse_conversation(md_path)
    fm = dict(parsed["frontmatter"])
    fm["distilled"] = True
    if title:
        fm["title"] = title  # auto-name the conversation from its content

    kept = [t for t in _as_list(fm.get("topics")) if t not in (stale_topics or [])]
    fm["topics"] = list(dict.fromkeys([*kept, *(slug for slug, _, _ in topics or [])]))

    roster = _roster_names()
    participants = _as_list(fm.get("participants"))
    known = {roster.get(p.casefold(), p).casefold() for p in participants}
    confident: dict[str, str] = {}
    for sp in speakers or []:
        name = roster.get(sp["name"].casefold(), sp["name"])
        if name.casefold() not in known:
            participants.append(name)
            known.add(name.casefold())
            fm["participants"] = participants
        if sp["confidence"] == "high":
            confident[sp["label"]] = name

    # Body may already contain a prior summary block (if force re-distilling) — strip it
    # back to just the raw transcript before re-inserting.
    body = parsed["body"]
    if RAW_MARK in body:
        body = body.split(RAW_MARK, 1)[1].lstrip("\n")

    # A label already in `speakers` was resolved by a person or an earlier pass; leave it.
    relabeled: dict[str, str] = {}
    already = fm.get("speakers") or {}
    if config.DISTILL_AUTO_RELABEL and isinstance(already, dict):
        todo = {label: name for label, name in confident.items() if label not in already}

        def _swap(m: re.Match) -> str:
            name = todo.get(m.group(1))
            if name is None:
                return m.group(0)
            relabeled[m.group(1)] = name
            return f"{name}:"

        body = _SPEAKER_PREFIX_RE.sub(_swap, body)
        if relabeled:
            fm["speakers"] = {**already, **relabeled}

    fm_yaml = yaml.safe_dump(fm, default_flow_style=None, sort_keys=False, allow_unicode=True).strip()
    new = (
        f"---\n{fm_yaml}\n---\n"
        f"{SUMMARY_MARK}\n{summary}\n\n"
        f"{RAW_MARK}\n{body.rstrip()}\n"
    )
    _atomic_write(md_path, new)
    return relabeled


def _remove_conv_from_topics(conv_id: str) -> list[str]:
    """Remove any existing entries for this conversation from all topic notes, so
    re-distilling replaces rather than duplicates them. Returns the slugs of the notes
    it changed (the caller re-indexes them)."""
    # The backlink must sit at the end of the `## From:` heading line itself. Letting the
    # match cross lines would delete earlier entries, and matching mid-line would drop a
    # different conversation whose title happens to quote [[conv_id]].
    pattern = re.compile(
        r"(?ms)^## From:[^\n]*\[\[" + re.escape(conv_id) + r"\]\][ \t]*(?:\n|\Z).*?(?=^## From:|\Z)"
    )
    touched = []
    for p in sorted(config.TOPICS_DIR.glob("*.md")):
        text = p.read_text()
        new = pattern.sub("", text)
        if new != text:
            _atomic_write(p, new.rstrip() + "\n")
            touched.append(p.stem)
    return touched


def _append_topic(slug: str, title: str, body: str, conv_id: str, conv_title: str, date: str) -> None:
    path = config.TOPICS_DIR / f"{slug}.md"
    if not path.exists():
        path.write_text(
            f"# {title}\n\n_Living note — knowledge accumulated across conversations. "
            f"Auto-maintained by the second brain._\n"
        )
    entry = (
        f"\n## From: {conv_title} ({date}) — [[{conv_id}]]\n{body.rstrip()}\n"
    )
    with path.open("a") as f:
        f.write(entry)


@_one_at_a_time()
def distill_file(md_path: Path) -> dict:
    """Distill one conversation. Returns its title, summary, topic slugs and the
    SPEAKER_xx -> name relabels applied to its transcript."""
    md_path = Path(md_path)
    parsed = parse_conversation(md_path)
    fm = parsed["frontmatter"]

    # Distill from the RAW transcript only (strip any existing summary block).
    raw = parsed["body"]
    if RAW_MARK in raw:
        raw = raw.split(RAW_MARK, 1)[1].lstrip("\n")

    participants = ", ".join(_as_list(fm.get("participants"))) or "unknown"
    prompt = PROMPT_TEMPLATE.format(
        glossary_block=_glossary_block(),
        roster_block=_roster_block(),
        participants=participants,
        topic_index=_topic_index(),
        transcript=raw,
    )

    print(f"[distill] {md_path.name}: calling claude...")
    out = _run_claude(prompt)
    title, summary, topics, speakers = _parse_output(out)

    conv_id = parsed["id"]
    conv_title = title or fm.get("title", conv_id)
    date = str(fm.get("date", ""))

    # Topic notes first, the conversation file last: `distilled: true` is what marks the job
    # done, so a failure part-way leaves the conversation undistilled and the next run
    # redoes it, replacing whatever entries this one managed to write.
    stale = _remove_conv_from_topics(conv_id)  # idempotent: drop prior entries before re-adding
    for slug, topic_title, body in topics:
        _append_topic(slug, topic_title, body, conv_id, conv_title, date)
    relabeled = _write_summary_into_file(md_path, summary, title, topics, speakers, stale)

    # Re-index every topic note that changed and the conversation, so the clean summary
    # and the new knowledge are searchable right away.
    from secondbrain import index
    for slug in sorted({*stale, *(slug for slug, _, _ in topics)}):
        index.index_topic(config.TOPICS_DIR / f"{slug}.md")
    index.index_file(md_path)

    named = "".join(f", {label} -> {name}" for label, name in relabeled.items())
    print(f"[distill] {md_path.name}: done ({len(topics)} topic note(s) updated{named}).")
    return {
        "title": conv_title,
        "summary": summary,
        "topics": [t[0] for t in topics],
        "speakers": relabeled,
    }


@_one_at_a_time()
def distill_all(force: bool = False) -> int:
    # Looked up under the lock, so a run that had to wait doesn't redo what the first one did.
    targets = list_conversations() if force else find_undistilled()
    if not targets:
        print("[distill] nothing to distill.")
        return 0
    for p in targets:
        distill_file(p)
    return len(targets)
