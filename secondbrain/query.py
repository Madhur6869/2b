"""Higher-level knowledge queries over the brain: thoughts, topics, action items.

These back the MCP tools that let Claude both write to and reason over the brain.
Fail-hard: real errors raise.
"""
import difflib
import re
from datetime import datetime
from pathlib import Path

from secondbrain import config, store, util
from secondbrain.distill import RAW_MARK, _append_topic

# `## From: <conversation title> (YYYY-MM-DD HH:MM) — [[<id>]]` heads each topic entry.
_ENTRY_PREFIX = "## From:"
_ENTRY_DATE_RE = re.compile(r"\((\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2})?\)")
_BACKLINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_CHECKLIST_RE = re.compile(r"\s*[-*+] \[([ xX])\]\s*(.+)")
_ACTION_SECTION_RE = re.compile(r"(?ms)^## Action items\s*\n(.*?)(?=^## |\Z)")


def topic_slugs(topics: list[str] | None) -> list[str]:
    """The topic-note slugs that a list of topic names files under, in order, no repeats."""
    return list(dict.fromkeys(util.slugify(t) for t in topics or [] if t and t.strip()))


def add_thought(text: str, topics: list[str] | None = None) -> Path:
    """Capture a free-form thought: store it, index it, and file it under any topics."""
    path = store.write_thought(text, tags=topics or [], source="session")

    # Imported here, not at module top: the index pulls in fastembed + lancedb.
    from secondbrain import index
    index.index_file(path)

    if topics:
        parsed = store.parse_conversation(path)
        fm = parsed["frontmatter"]
        for slug in topic_slugs(topics):
            title = slug.replace("-", " ").title()
            _append_topic(slug, title, f"- {text.strip()}", parsed["id"], fm["title"], fm["date"])
            # Re-index the topic note so the new entry is searchable right away.
            index.index_topic(config.TOPICS_DIR / f"{slug}.md")
    return path


def _topic_updated(path: Path, lines: list[str]) -> str:
    """Date (YYYY-MM-DD) of the newest entry in a topic note, else the file's mtime."""
    dates = []
    for line in lines:
        if line.startswith(_ENTRY_PREFIX):
            found = _ENTRY_DATE_RE.findall(line)
            if found:
                dates.append(found[-1])  # the title itself may contain a "(date)"
    if dates:
        return max(dates)
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")


def list_topics(query: str = "") -> list[dict]:
    """Living topic notes, alphabetical by slug: slug, title, entries, updated.

    `entries` is how many conversations/thoughts fed the note and `updated` is the date
    of the newest one. A non-empty `query` keeps only topics whose slug or title contains
    every whitespace-separated term, case-insensitively ("odrive safety" matches the
    slug "odrive-safety").
    """
    terms = (query or "").casefold().split()
    out = []
    # Keyed on the stem: sorting whole filenames would put "a-b.md" before "a.md".
    for p in sorted(config.TOPICS_DIR.glob("*.md"), key=lambda p: p.stem):
        lines = p.read_text().splitlines()
        title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else p.stem
        if terms:
            haystack = f"{p.stem} {p.stem.replace('-', ' ')} {title}".casefold()
            if not all(term in haystack for term in terms):
                continue
        entries = sum(1 for line in lines if line.startswith(_ENTRY_PREFIX))
        out.append({
            "slug": p.stem,
            "title": title,
            "entries": entries,
            "updated": _topic_updated(p, lines),
        })
    return out


def slug_form(text: str) -> str:
    """Lowercase hyphen-joined form, so 'ODrive Safety' compares equal to 'odrive-safety'."""
    return re.sub(r"[\W_]+", "-", (text or "").casefold()).strip("-")


def suggest_topics(needle: str, limit: int = 8) -> list[str]:
    """Closest existing topic slugs to `needle`, best first.

    Order: slugs/titles that contain the needle; then near-spellings of the whole slug
    (difflib) together with slugs the needle contains, most similar first; then topics
    sharing individual words with it, where a misspelt word still counts.
    """
    wanted = slug_form(needle)
    if not wanted or limit <= 0:
        return []

    haystacks = {t["slug"]: f"{t['slug']} {slug_form(t['title'])}" for t in list_topics()}
    slugs = list(haystacks)

    containing = sorted(
        (s for s in slugs if wanted in haystacks[s]),
        key=lambda s: (abs(len(s) - len(wanted)), s),
    )
    # A slug inside the needle ("odrive" in "odrive-safety-lock") is a broader topic;
    # it competes with near-spellings on similarity, so a one-letter typo of a long
    # slug still ranks above a short slug that happens to be one of its words.
    similar = set(difflib.get_close_matches(wanted, slugs, n=limit, cutoff=0.6))
    similar.update(s for s in slugs if f"-{s}-" in f"-{wanted}-")
    fuzzy = sorted(
        similar,
        key=lambda s: (-difflib.SequenceMatcher(None, wanted, s).ratio(), s),
    )

    # Per word: the word itself, or a near-spelling of it among the words slugs use.
    vocab = sorted({w for s in slugs for w in s.split("-")})
    variants = [
        {w, *difflib.get_close_matches(w, vocab, n=3, cutoff=0.8)}
        for w in wanted.split("-") if len(w) >= 3
    ]
    shared = sorted(
        ((sum(any(v in haystacks[s] for v in alts) for alts in variants), s) for s in slugs),
        key=lambda pair: (-pair[0], pair[1]),
    )
    partial = [s for hits, s in shared if hits]

    ranked: list[str] = []
    for slug in (*containing, *fuzzy, *partial):
        if slug not in ranked:
            ranked.append(slug)
    return ranked[:limit]


def get_topic(slug: str) -> str | None:
    """Full living-note content for a topic slug, or None if absent."""
    p = config.TOPICS_DIR / f"{util.slugify(slug)}.md"
    return p.read_text() if p.exists() else None


def conversation_topics() -> dict[str, list[str]]:
    """Map each conversation/thought id to the slugs of the topic notes it fed.

    Read from the `[[id]]` backlink that ends every topic entry heading: that backlink,
    not the conversation's own frontmatter, is where distillation records the link.
    """
    out: dict[str, list[str]] = {}
    for p in sorted(config.TOPICS_DIR.glob("*.md")):
        for line in p.read_text().splitlines():
            if not line.startswith(_ENTRY_PREFIX):
                continue
            ids = _BACKLINK_RE.findall(line)
            if not ids:
                continue
            slugs = out.setdefault(ids[-1], [])  # the title itself may contain "[[...]]"
            if p.stem not in slugs:
                slugs.append(p.stem)
    return out


def list_action_items(open_only: bool = True) -> list[dict]:
    """Open (or all) TODOs across the brain, newest source first.

    Two sources: the `## Action items` section of a distilled conversation summary, and
    any markdown checklist line (`- [ ] ...` / `- [x] ...`) in a typed thought. Each item
    carries `kind` ("conversation" or "thought") alongside task/done/source/title/date.
    """
    items = []
    for p in store.list_conversations():
        parsed = store.parse_conversation(p)
        fm = parsed["frontmatter"] or {}
        body = parsed["body"]
        if fm.get("type") == "thought":
            kind, scan = "thought", body
        else:
            # Only the summary: an action list that ends the summary must not run on
            # into the raw transcript below it.
            m = _ACTION_SECTION_RE.search(body.split(RAW_MARK, 1)[0])
            if not m:
                continue
            kind, scan = "conversation", m.group(1)
        for line in scan.splitlines():
            mm = _CHECKLIST_RE.match(line)
            if not mm:
                continue
            done = mm.group(1).lower() == "x"
            if open_only and done:
                continue
            items.append({
                "task": mm.group(2).strip(),
                "done": done,
                "kind": kind,
                "source": parsed["id"],
                "title": fm.get("title", ""),
                "date": fm.get("date", ""),
            })
    return items
