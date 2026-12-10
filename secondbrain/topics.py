"""Topic-note consolidation — keep the living notes in topics/ coherent as they grow.

The distiller only ever appends: each conversation adds a `## From:` entry to every topic
note it contributed to. Over time that leaves near-duplicate slugs, long notes whose newer
entries overrule older ones, and conversations whose frontmatter doesn't list the topics
that cite them. This module puts that right:

  - sync_frontmatter_topics()  copy topic backlinks into conversation frontmatter (no LLM)
  - audit_topics()             sizes, synthesis status and merge candidates (read-only)
  - merge_topics()             fold one topic note into another
  - synthesize_topic()         write a current-state summary above a note's log (`claude -p`)

Everything that writes takes the distiller's lock, since both rewrite the same files.
Fail-hard: a missing topic, a malformed note or an unusable synthesis raises.
"""
import hashlib
import itertools
import re
from pathlib import Path

import yaml

from secondbrain import config, distill, store

SYNTH_START = "<!-- SYNTHESIS (auto-generated) -->"
SYNTH_END = "<!-- /SYNTHESIS -->"

LARGE_MIN_ENTRIES = 5      # a note this long is worth a synthesis
SIMILAR_MIN_JACCARD = 0.5  # slug-token overlap that makes two notes merge candidates
SIMILAR_MAX_PAIRS = 25

SYNTH_PROMPT = """You maintain a living topic note in a personal "second brain". Below is the \
note's log: each "## From:" entry is what one conversation, dated in its heading, contributed \
to the topic "{title}". Entries are ordered oldest to newest; where they conflict, the newer \
one reflects current reality.

Write a concise synthesis of where this topic stands NOW. Use only what the log says: do NOT \
invent facts, and keep names, numbers and component/tool names exactly as written.

Output EXACTLY in the following format and NOTHING else (no preamble, no code fences):

## Current State
<3-6 standalone bullets on the latest decisions, designs and facts. Where a newer discussion \
superseded an older one, say so explicitly, with the date of the change.>

## Open Threads
<bullets for unresolved questions and work still pending; "- none" if there are none>

TOPIC LOG:
{log}
"""

_ENTRY_HEAD_RE = re.compile(r"(?m)^## From:[^\n]*$")
_BACKLINK_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")
_DATE_RE = re.compile(r"\((\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)\)")
_SYNTH_RE = re.compile(
    r"\n*" + re.escape(SYNTH_START) + r".*?" + re.escape(SYNTH_END) + r"\n*", re.DOTALL
)
_SYNTH_ENTRIES_RE = re.compile(r"<!-- synth_entries: (\d+) -->")
_SYNTH_DIGEST_RE = re.compile(r"<!-- synth_digest: ([0-9a-f]+) -->")


def _topic_path(slug: str) -> Path:
    """Path of an existing topic note; raises if `slug` isn't one."""
    slug = slug.strip().removesuffix(".md")
    path = config.TOPICS_DIR / f"{slug}.md"
    if not slug or Path(slug).name != slug or not path.is_file():
        raise ValueError(f"no topic note {slug!r} in {config.TOPICS_DIR}")
    return path


def _split_note(text: str) -> tuple[str, list[str]]:
    """Split a topic note into (head, entries): `head` is everything above the first
    `## From:` line (title, intro, synthesis), each entry runs to the next `## From:` line."""
    starts = [m.start() for m in _ENTRY_HEAD_RE.finditer(text)]
    if not starts:
        return text, []
    return text[:starts[0]], [text[a:b] for a, b in zip(starts, [*starts[1:], len(text)])]


def _join_note(head: str, entries: list[str]) -> str:
    """Inverse of _split_note, with exactly one blank line between the parts."""
    return "\n\n".join(part.strip("\n") for part in (head, *entries)) + "\n"


def _entry_conv_id(entry: str) -> str:
    """The conversation an entry came from: the last [[backlink]] on its heading line."""
    links = _BACKLINK_RE.findall(entry.split("\n", 1)[0])
    return links[-1] if links else ""


def _entry_date(entry: str) -> str:
    dates = _DATE_RE.findall(entry.split("\n", 1)[0])
    return dates[-1] if dates else ""


def _strip_synthesis(text: str) -> str:
    """The note without its synthesis block."""
    stripped = _SYNTH_RE.sub("\n\n", text)
    if SYNTH_START in stripped or SYNTH_END in stripped:
        raise ValueError("topic note has an unterminated synthesis block; fix it by hand")
    return stripped


def _digest(entries: list[str]) -> str:
    """Fingerprint of a note's log, so a synthesis knows whether the log changed under it."""
    joined = "\n".join(e.strip() for e in entries)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


def _status(path: Path) -> dict:
    """slug, entry count, and whether the note has a synthesis and it predates the log."""
    text = path.read_text(encoding="utf-8")
    _, entries = _split_note(_strip_synthesis(text))
    synthesized = SYNTH_START in text
    count = _SYNTH_ENTRIES_RE.search(text)
    digest = _SYNTH_DIGEST_RE.search(text)
    fresh = (
        count is not None and int(count.group(1)) == len(entries)
        and digest is not None and digest.group(1) == _digest(entries)
    )
    return {
        "slug": path.stem,
        "entries": len(entries),
        "synthesized": synthesized,
        "stale": synthesized and not fresh,
    }


def _write_frontmatter(md_path: Path, fm: dict, body: str) -> None:
    """Rewrite a conversation's frontmatter, leaving its body byte-for-byte as it was."""
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, default_flow_style=None, allow_unicode=True)
    distill._atomic_write(md_path, f"---\n{fm_yaml}---\n{body}")


def sync_frontmatter_topics() -> dict:
    """Backfill conversation frontmatter `topics` from the topic notes' backlinks.

    Every `## From: ... [[conv_id]]` entry means that conversation fed that topic. Any such
    slug missing from the conversation's `topics` is appended (existing entries keep their
    order, additions are sorted). Deterministic, no LLM, bodies untouched. The search index
    is not refreshed here; run bin/reindex afterwards.
    """
    with distill._one_at_a_time():
        links: dict[str, set[str]] = {}
        for path in sorted(config.TOPICS_DIR.glob("*.md")):
            for entry in _split_note(path.read_text(encoding="utf-8"))[1]:
                conv_id = _entry_conv_id(entry)
                if conv_id:
                    links.setdefault(conv_id, set()).add(path.stem)

        updated = 0
        for md_path in store.list_conversations():
            slugs = links.get(md_path.stem)
            if not slugs:
                continue
            parsed = store.parse_conversation(md_path)
            fm = dict(parsed["frontmatter"] or {})
            topics = distill._as_list(fm.get("topics"))
            missing = sorted(slugs - set(topics))
            if not missing:
                continue
            fm["topics"] = topics + missing
            _write_frontmatter(md_path, fm, parsed["body"])
            updated += 1
        return {
            "conversations_updated": updated,
            "total_links": sum(len(slugs) for slugs in links.values()),
        }


def audit_topics() -> dict:
    """Read-only health report on topics/.

    Returns total (int), singletons (slugs with <= 1 entry), large (status dicts for notes
    with >= LARGE_MIN_ENTRIES entries, biggest first: slug, entries, synthesized, stale),
    synthesized (how many notes carry a synthesis) and similar_pairs (the closest slug pairs
    by Jaccard similarity of their hyphen-split tokens, as dicts a, b, similarity).
    """
    notes = [_status(p) for p in sorted(config.TOPICS_DIR.glob("*.md"))]
    tokens = {n["slug"]: set(n["slug"].split("-")) for n in notes}
    pairs = []
    for a, b in itertools.combinations(sorted(tokens), 2):
        similarity = len(tokens[a] & tokens[b]) / len(tokens[a] | tokens[b])
        if similarity >= SIMILAR_MIN_JACCARD:
            pairs.append({"a": a, "b": b, "similarity": similarity})
    pairs.sort(key=lambda p: (-p["similarity"], p["a"], p["b"]))
    return {
        "total": len(notes),
        "singletons": [n["slug"] for n in notes if n["entries"] <= 1],
        "large": sorted(
            (n for n in notes if n["entries"] >= LARGE_MIN_ENTRIES),
            key=lambda n: (-n["entries"], n["slug"]),
        ),
        "synthesized": sum(n["synthesized"] for n in notes),
        "similar_pairs": pairs[:SIMILAR_MAX_PAIRS],
    }


def merge_topics(old_slug: str, target_slug: str) -> dict:
    """Fold the topic note `old_slug` into `target_slug` and delete it.

    Entries from conversations the target doesn't cite yet are appended to it. Where the
    target already has an entry for the same conversation, the old entry's lines that the
    target lacks are added to that entry, so nothing is lost and a conversation still has
    one entry per note. Conversations listing `old_slug` in their frontmatter `topics` are
    pointed at the target, and the index is updated. The old note's title and synthesis
    are dropped; the target's synthesis becomes stale.

    Returns moved_entries (appended), folded_entries (merged into an existing entry),
    conversations_updated and target.
    """
    with distill._one_at_a_time():
        old_path, target_path = _topic_path(old_slug), _topic_path(target_slug)
        old_slug, target_slug = old_path.stem, target_path.stem
        if old_slug == target_slug:
            raise ValueError(f"cannot merge topic {old_slug!r} into itself")

        _, old_entries = _split_note(_strip_synthesis(old_path.read_text(encoding="utf-8")))
        head, entries = _split_note(target_path.read_text(encoding="utf-8"))
        position = {_entry_conv_id(e): i for i, e in enumerate(entries)}
        moved = folded = 0
        for entry in old_entries:
            conv_id = _entry_conv_id(entry)
            if not conv_id or conv_id not in position:
                position[conv_id] = len(entries)
                entries.append(entry)
                moved += 1
                continue
            existing = entries[position[conv_id]]
            have = {line.strip() for line in existing.splitlines()}
            extra = [ln for ln in entry.splitlines()[1:] if ln.strip() and ln.strip() not in have]
            if extra:
                entries[position[conv_id]] = existing.rstrip("\n") + "\n" + "\n".join(extra) + "\n"
                folded += 1
        if moved or folded:
            distill._atomic_write(target_path, _join_note(head, entries))

        updated = []
        for md_path in store.list_conversations():
            parsed = store.parse_conversation(md_path)
            fm = dict(parsed["frontmatter"] or {})
            topics = distill._as_list(fm.get("topics"))
            if old_slug not in topics:
                continue
            fm["topics"] = list(dict.fromkeys(target_slug if t == old_slug else t for t in topics))
            _write_frontmatter(md_path, fm, parsed["body"])
            updated.append(md_path)

        old_path.unlink()

        from secondbrain import index
        index.delete_source(old_slug, kind="topic")
        index.index_topic(target_path)
        for md_path in updated:
            index.index_file(md_path)
        return {
            "moved_entries": moved,
            "folded_entries": folded,
            "conversations_updated": len(updated),
            "target": target_slug,
        }


def _parse_synthesis(out: str) -> str:
    """The `## Current State` / `## Open Threads` markdown from the model's reply."""
    start = out.find("## Current State")
    body = re.sub(r"\n```\s*$", "", out[start:].strip()).strip() if start != -1 else ""
    if "## Open Threads" not in body:
        raise RuntimeError(
            "Synthesis output missing required sections; refusing to write a bad note.\n"
            f"Got: {out[:400]!r}"
        )
    # Either of these inside the block would be read back as note structure.
    if SYNTH_START in body or SYNTH_END in body or _ENTRY_HEAD_RE.search(body):
        raise RuntimeError(
            "Synthesis output contains topic-note markup; refusing to write a bad note.\n"
            f"Got: {out[:400]!r}"
        )
    return body


def _with_synthesis(head: str, block: str) -> str:
    """`head` (the note above its first entry) with `block` right after the intro italic
    line, or at the end of the head if the note has no such line."""
    lines = head.strip("\n").split("\n")
    at = next(
        (i + 1 for i, line in enumerate(lines) if re.fullmatch(r"_.+_", line.strip())),
        len(lines),
    )
    parts = ("\n".join(lines[:at]).strip("\n"), block, "\n".join(lines[at:]).strip("\n"))
    return "\n\n".join(part for part in parts if part)


def synthesize_topic(slug: str) -> Path:
    """Write (or refresh) the current-state synthesis at the top of a topic note.

    The synthesis is derived from the `## From:` log alone, never from an earlier
    synthesis, and goes between the intro line and the first entry; the log itself is
    kept as is. The block records how many entries it was derived from and a fingerprint
    of them, which is how a later run knows it has gone stale.
    """
    with distill._one_at_a_time():
        path = _topic_path(slug)
        head, entries = _split_note(_strip_synthesis(path.read_text(encoding="utf-8")))
        if not entries:
            raise ValueError(f"topic note {path.stem!r} has no `## From:` entries to synthesize")
        first = head.lstrip().split("\n", 1)[0]
        title = first[2:].strip() if first.startswith("# ") else path.stem

        # The file is in the order entries were written, which a backlog or a merge can
        # leave out of date order; the model is told the log runs oldest to newest.
        log = "\n\n".join(e.strip("\n") for e in sorted(entries, key=_entry_date))
        body = _parse_synthesis(distill._run_claude(SYNTH_PROMPT.format(title=title, log=log)))
        block = "\n".join([
            SYNTH_START,
            f"<!-- synth_entries: {len(entries)} -->",
            f"<!-- synth_digest: {_digest(entries)} -->",
            body,
            SYNTH_END,
        ])

        # Read the note again: a thought filed while the model was working appends an entry
        # without taking the lock, and writing back the earlier copy would drop it. The
        # block still describes the entries it saw, so that note reads as stale next time.
        head, entries = _split_note(_strip_synthesis(path.read_text(encoding="utf-8")))
        distill._atomic_write(path, _join_note(_with_synthesis(head, block), entries))

        from secondbrain import index
        index.index_topic(path)
        return path


def synthesize_large_topics(min_entries: int = LARGE_MIN_ENTRIES, force: bool = False) -> list[str]:
    """Synthesize every topic note with at least `min_entries` entries whose synthesis is
    missing or stale (all of them with `force`), biggest first. Returns the slugs done."""
    notes = [_status(p) for p in sorted(config.TOPICS_DIR.glob("*.md"))]
    done = []
    for note in sorted(notes, key=lambda n: (-n["entries"], n["slug"])):
        if note["entries"] < min_entries:
            continue
        if note["synthesized"] and not note["stale"] and not force:
            continue
        print(f"[topics] synthesizing {note['slug']} ({note['entries']} entries)...", flush=True)
        synthesize_topic(note["slug"])
        done.append(note["slug"])
    return done
