"""MCP server exposing the local Second Brain to Claude Code.

Registers tools for hybrid (meaning + keyword) search across recorded desk
conversations, typed thoughts and living topic notes; reading a conversation
(paged, or just its distilled summary); listing recent conversations; topic
notes; action items; the colleague roster; capturing a thought; and naming the
speakers of a recording.

`--http` runs ONE shared server on http://127.0.0.1:MCP_HTTP_PORT/mcp (the
com.terran.secondbrain.mcp LaunchAgent). Claude Code connects to that URL.
Without `--http` it runs over stdio, which starts one copy per session. That
loads fastembed + lancedb (~160 MB) into every session: 51 copies held 8 GB
on 2026-10-27.

Fail-hard philosophy: no broad exception-swallowing. Real errors raise.
"""
import difflib
import re
import sys
import textwrap
from pathlib import Path

# Bootstrap sys.path so `secondbrain` is importable no matter what cwd
# Claude Code launches this server from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.fastmcp import FastMCP

# `query_mod`, not `query`: several tools take a parameter named `query`.
from secondbrain import config, index, store
from secondbrain import query as query_mod
from secondbrain.config import CONVERSATIONS_DIR, MCP_DEFAULT_K
from secondbrain.store import list_conversations, parse_conversation

mcp = FastMCP("second-brain")

SEARCH_KINDS = ("conversation", "thought", "topic")
_DATE_ARG_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2})?")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _fmt_participants(participants) -> str:
    """Render a participants field (list, joined string, or None) as a readable string."""
    if isinstance(participants, (list, tuple)):
        joined = ", ".join(str(p) for p in participants if p)
    else:
        joined = str(participants or "").strip()
    return joined or "unknown"


def _as_list(value) -> list[str]:
    """A frontmatter field as strings: a list, a {label: name} map, a scalar, or None."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [str(v) for v in value.values() if v]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v]
    return [str(value)]


def _date_arg(name: str, value: str) -> str:
    """A since/until argument, checked. Dates are compared as strings, so a malformed
    one would quietly match nothing (or everything) instead of failing."""
    value = (value or "").strip()
    if value and not _DATE_ARG_RE.fullmatch(value):
        raise ValueError(f"{name} must be YYYY-MM-DD (optionally followed by HH:MM), got {value!r}")
    return value


def _describe_filters(**filters) -> str:
    """' [key=value, ...]' naming the filters that are set, or '' when none are."""
    active = ", ".join(f"{key}={value}" for key, value in filters.items() if value)
    return f" [{active}]" if active else ""


def _conversation_path(conversation_id: str) -> Path | None:
    """Path of an existing conversation file, or None. The id must name a file
    directly inside CONVERSATIONS_DIR: no reaching other folders with '../'."""
    if not conversation_id:
        return None
    md_path = CONVERSATIONS_DIR / f"{conversation_id}.md"
    if md_path.is_file() and md_path.resolve().parent == CONVERSATIONS_DIR.resolve():
        return md_path
    return None


def _conversation_not_found(conversation_id: str) -> str:
    available = [p.stem for p in list_conversations()[:10]]
    listing = "\n".join(f"  - {a}" for a in available) or "  (none recorded yet)"
    return (
        f"Conversation not found: {conversation_id!r}\n"
        f"A few available conversation ids:\n{listing}"
    )


@mcp.tool()
def search_conversations(
    query: str,
    k: int = MCP_DEFAULT_K,
    mode: str = "hybrid",
    kind: str = "all",
    since: str = "",
    until: str = "",
    participant: str = "",
    topic: str = "",
) -> str:
    """Search the whole brain: recorded desk conversations (distilled summaries and raw
    transcripts), typed thoughts, and living topic notes. Returns the best-matching
    excerpts with title, kind, date, participants, topics and a source id.

    - mode: "hybrid" (default — meaning plus exact keywords), "vector" (meaning only),
      or "fts" (exact keywords; best for names, part numbers and acronyms).
    - kind: "all" (default), "conversation", "thought" or "topic".
    - since / until: inclusive date bounds, "YYYY-MM-DD".
    - participant: only hits involving this person (case-insensitive substring).
    - topic: only hits filed under this topic slug (case-insensitive substring).

    Read a hit in full with get_conversation(<source id>). For a kind=topic hit the
    source id is a topic slug: read it with get_topic(<source id>)."""
    if not query or not query.strip():
        return "search_conversations needs a non-empty query."
    mode = (mode or "hybrid").strip().lower()
    kind = (kind or "all").strip().lower()
    if kind.endswith("s"):  # "topics" / "thoughts" / "conversations"
        kind = kind[:-1]
    if kind != "all" and kind not in SEARCH_KINDS:
        raise ValueError(f"Unknown kind {kind!r} (expected all | {' | '.join(SEARCH_KINDS)})")
    since = _date_arg("since", since)
    until = _date_arg("until", until)
    participant = (participant or "").strip()
    topic = (topic or "").strip()

    results = index.search(
        query,
        k,
        mode=mode,
        kind=None if kind == "all" else kind,
        since=since or None,
        until=until or None,
        participant=participant or None,
        topic=topic or None,
    )
    filters = _describe_filters(
        mode=mode,
        kind="" if kind == "all" else kind,
        since=since,
        until=until,
        participant=participant,
        topic=topic,
    )
    if not results:
        return f"No results matched query: {query!r}{filters}"

    # Vector mode scores are distances; hybrid and fts scores are relevance.
    score_note = "  (L2 distance — lower is closer)" if mode == "vector" else ""
    blocks = []
    for rank, r in enumerate(results, start=1):
        kind_label = r["kind"] if r["section"] == r["kind"] else f"{r['kind']} / {r['section']}"
        lines = [
            f"#{rank}  {r['title'] or '(untitled)'}",
            f"    kind:         {kind_label}",
            f"    date:         {r['date'] or 'unknown'}",
        ]
        if r["participants"] or r["kind"] != "topic":  # a topic note has no participants
            lines.append(f"    participants: {_fmt_participants(r['participants'])}")
        if r["topics"]:
            lines.append(f"    topics:       {r['topics']}")
        source_note = "  (topic slug — read with get_topic)" if r["kind"] == "topic" else ""
        lines.append(f"    source id:    {r['source']}{source_note}")
        lines.append(f"    score:        {r['score']:.4f}{score_note}")
        lines.append("    excerpt:")
        lines.append(textwrap.indent(r["text"].strip(), "      "))
        blocks.append("\n".join(lines))
    header = f"Top {len(results)} result(s) for {query!r}{filters}:\n"
    return header + "\n\n".join(blocks)


# Claude Code rejects a tool result above ~25k tokens outright (it lands in a
# tool-results file instead of the context). A 71k-char transcript did that
# on 2026-10-17, so transcripts are paged: `max_chars` per call, `offset` to
# continue. 0 disables the cap.
MCP_TRANSCRIPT_PAGE_CHARS = 40_000

# How much raw transcript `summary_only` shows for a conversation with no summary yet.
MCP_UNDISTILLED_PREVIEW_CHARS = 2000


def _page(text: str, offset: int, max_chars: int, what: str, again: str = "") -> str:
    """One page of `text`: at most `max_chars` characters from `offset`, ending with a
    line that says how to get the next page. `again` names any extra argument the
    follow-up call needs."""
    total = len(text)
    offset = max(0, int(offset or 0))
    page = text[offset:]
    if max_chars and max_chars > 0 and len(page) > max_chars:
        nxt = offset + max_chars
        return (
            f"{page[:max_chars]}"
            f"\n--- truncated: {what} chars {offset}-{nxt} of {total}; "
            f"call get_conversation again with {again}offset={nxt} for the next page ---"
        )
    if offset:
        return f"{page}\n--- end of {what} (chars {offset}-{total} of {total}) ---"
    return page


def _summary_view(fm: dict, body: str, offset: int, max_chars: int) -> str:
    """What `summary_only` returns below the metadata: the distilled summary when there
    is one, the whole note for a typed thought, otherwise a short raw preview."""
    summary_part, marker, raw_part = body.partition(index.RAW_MARK)
    summary = _COMMENT_RE.sub("", summary_part).strip() if marker else ""
    if summary:
        page = _page(summary, offset, max_chars, "summary", again="summary_only=True, ")
        return f"--- distilled summary ({len(summary)} chars) ---\n{page}"
    if fm.get("type") == "thought":  # typed, already clean: the thought is its own summary
        page = _page(body, offset, max_chars, "thought", again="summary_only=True, ")
        return f"--- thought ({len(body)} chars) ---\n{page}"

    raw = raw_part.strip() if marker else body
    preview = raw[:MCP_UNDISTILLED_PREVIEW_CHARS]
    rest = ""
    if len(raw) > len(preview):
        rest = (
            f"\n--- preview: first {len(preview)} of {len(raw)} chars; "
            f"call get_conversation without summary_only for the full transcript ---"
        )
    return (
        f"--- not distilled yet: no summary; showing the start of the raw transcript ---\n"
        f"{preview}{rest}"
    )


@mcp.tool()
def get_conversation(
    conversation_id: str = "",
    source_id: str = "",
    max_chars: int = MCP_TRANSCRIPT_PAGE_CHARS,
    offset: int = 0,
    summary_only: bool = False,
) -> str:
    """Return the transcript and metadata for one conversation by its id
    (the markdown filename stem, e.g. 2026-07-16_1430_planner-latency — the
    'source id' shown by search_conversations). Use after search to read the whole
    conversation. `source_id` is accepted as an alias for `conversation_id`.

    `summary_only=True` returns just the metadata and the distilled summary, without
    the raw transcript — the cheap way to see what a conversation was about. If it has
    not been distilled yet, that is stated and the first 2000 characters of the raw
    transcript are returned instead.

    Long transcripts come in pages: at most `max_chars` characters of transcript
    per call (default 40000; 0 = no limit), starting at character `offset`. A
    truncated page ends with the offset to pass for the next page. The distilled
    summary sits at the top of the transcript, so the first page usually answers
    the question."""
    conversation_id = (conversation_id or source_id).strip()
    if not conversation_id:
        return "get_conversation needs conversation_id=<the 'source id' from search_conversations>."
    md_path = _conversation_path(conversation_id)
    if md_path is None:
        return _conversation_not_found(conversation_id)

    conv = parse_conversation(md_path)
    fm = conv["frontmatter"] or {}
    meta = "\n".join(f"{key}: {value}" for key, value in fm.items())
    body = conv["body"].strip()
    head = (
        f"id: {conv['id']}\n"
        f"path: {conv['path']}\n"
        f"--- metadata ---\n"
        f"{meta}\n"
    )
    if summary_only:
        return head + _summary_view(fm, body, offset, max_chars)
    return head + f"--- transcript ({len(body)} chars) ---\n" + _page(body, offset, max_chars, "transcript")


@mcp.tool()
def list_recent_conversations(
    n: int = 10,
    since: str = "",
    participant: str = "",
    topic: str = "",
) -> str:
    """List the n most recent conversations and thoughts, newest first (id, date,
    title, participants, topics), so you can pick one to read. Optional filters, all
    applied before taking n:

    - since: "YYYY-MM-DD" — only those dated on or after this day.
    - participant: only those with this person (case-insensitive substring).
    - topic: only those filed under this topic slug or tag (case-insensitive
      substring; "odrive safety" matches "odrive-safety")."""
    n = max(1, int(n))
    since = _date_arg("since", since)
    participant = (participant or "").strip()
    topic = (topic or "").strip()
    who = participant.casefold()
    about = query_mod.slug_form(topic)
    filed_under = query_mod.conversation_topics()

    rows = []
    for p in list_conversations():
        conv = parse_conversation(p)
        fm = conv["frontmatter"] or {}
        if since and str(fm.get("date", "")) < since:
            continue
        people = _as_list(fm.get("participants")) + _as_list(fm.get("speakers"))
        if who and not any(who in person.casefold() for person in people):
            continue
        # Frontmatter topics/tags, plus the topic notes this conversation fed.
        topics = list(dict.fromkeys(
            _as_list(fm.get("topics")) + _as_list(fm.get("tags")) + filed_under.get(conv["id"], [])
        ))
        if about and not any(about in query_mod.slug_form(t) for t in topics):
            continue
        rows.append((conv["id"], fm, topics))
        if len(rows) >= n:
            break

    filters = _describe_filters(since=since, participant=participant, topic=topic)
    if not rows:
        return f"No conversations matched{filters}." if filters else "No conversations recorded yet."

    lines = [f"{len(rows)} most recent conversation(s){filters}:"]
    for conv_id, fm, topics in rows:
        entry = (
            f"  - {conv_id}\n"
            f"      date:         {fm.get('date', 'unknown')}\n"
            f"      title:        {fm.get('title', '(untitled)')}\n"
            f"      participants: {_fmt_participants(fm.get('participants'))}"
        )
        if topics:
            entry += f"\n      topics:       {', '.join(topics)}"
        lines.append(entry)
    return "\n".join(lines)


def _person_names(person: dict) -> list[str]:
    """Every name a roster entry answers to: the name itself, then its aliases."""
    names = [str(person.get("name", ""))]
    names.extend(str(a) for a in person.get("aliases") or [])
    return [n.strip() for n in names if n and n.strip()]


def _fmt_person(person: dict) -> str:
    aliases = person.get("aliases") or []
    aliases_str = ", ".join(str(a) for a in aliases) if aliases else "(none)"
    return (
        f"{person.get('name', '(unnamed)')}\n"
        f"  role:    {person.get('role', 'unknown')}\n"
        f"  aliases: {aliases_str}"
    )


@mcp.tool()
def who_is(name: str = "") -> str:
    """Look up a colleague in the roster (people.yaml) — returns their role and
    aliases if known. Call it with no name (or "all" / "*") to list everyone in the
    roster."""
    people = config.load_people()
    needle = (name or "").strip().casefold()
    if needle in ("", "all", "*"):
        if not people:
            return "The roster (people.yaml) is empty."
        return f"{len(people)} people in the roster:\n" + "\n".join(_fmt_person(p) for p in people)

    for person in people:
        if any(n.casefold() == needle for n in _person_names(person)):
            return _fmt_person(person)

    # No exact name or alias: offer partial matches and near-spellings (transcripts
    # misspell names) rather than a dead end.
    known = {n.casefold() for person in people for n in _person_names(person)}
    similar = set(difflib.get_close_matches(needle, sorted(known), n=3, cutoff=0.75))
    near = [
        person for person in people
        if any(needle in n.casefold() or n.casefold() in similar for n in _person_names(person))
    ]
    if near:
        return (
            f"No exact match for {name!r} in the roster (people.yaml). Closest:\n"
            + "\n".join(_fmt_person(p) for p in near)
        )
    return f"{name!r} is not in the roster (people.yaml)."


@mcp.tool()
def name_speakers(
    conversation_id: str,
    speakers: dict[str, str],
    enroll_voiceprints: bool = False,
) -> str:
    """Put real names on the speakers of a recorded conversation. `speakers` maps each
    label as it appears in the transcript to that person's name, e.g.
    {"SPEAKER_00": "Ada Lovelace", "SPEAKER_01": "Grace Hopper"}. The labels are
    rewritten in the transcript and the conversation's participants are updated. Use
    when the user says who was talking ("speaker 1 was Ada"). To correct an earlier
    naming, the label can also be the name now in the transcript: {"Ada": "Grace"}.
    A label that matches no transcript line is skipped and reported.

    `enroll_voiceprints=True` also saves each named speaker's voice from this
    recording, so later recordings label them automatically. Set it only when the
    user is sure of the names."""
    conversation_id = (conversation_id or "").strip()
    md_path = _conversation_path(conversation_id)
    if md_path is None:
        return _conversation_not_found(conversation_id)

    mapping = {str(label).strip(): str(person).strip() for label, person in (speakers or {}).items()}
    if not mapping:
        return (
            "name_speakers needs speakers={<label in the transcript>: <real name>, ...}, "
            'e.g. {"SPEAKER_00": "Ada Lovelace"}. Nothing was changed.'
        )
    if not all(label and person for label, person in mapping.items()):
        return (
            f"name_speakers got a blank label or name in speakers={mapping!r}. "
            "Nothing was changed."
        )

    # Imported here so this server loads even where the speakers module is absent.
    from secondbrain import speakers as speakers_mod

    result = speakers_mod.relabel_conversation(
        md_path, mapping, enroll=enroll_voiceprints, source_note="mcp"
    )

    # A label that starts no transcript line and that the conversation doesn't know is
    # skipped by relabel_conversation: say so rather than list it as named.
    unmatched = result["unmatched"]
    named = {label: person for label, person in mapping.items() if label not in unmatched}
    if not named:
        return (
            f"No speakers named in {result['conversation_id']}: no transcript line starts with "
            f"{', '.join(unmatched)}. Nothing was changed; check the labels against get_conversation."
        )

    lines = [f"Named speakers in {result['conversation_id']}:"]
    lines.extend(f"  {label} → {person}" for label, person in named.items())
    lines.append(f"  transcript lines relabelled: {result['replaced']}")
    lines.append(f"  participants: {_fmt_participants(result['participants'])}")
    if enroll_voiceprints:
        enrolled = ", ".join(result["enrolled"]) or "none (no saved voice sample long enough)"
        lines.append(f"  voiceprints enrolled: {enrolled}")
    if unmatched:
        lines.append(
            f"  not in the transcript, skipped: {', '.join(unmatched)} "
            "(nothing was recorded for them; check the labels against get_conversation)"
        )
    if not result["replaced"]:
        lines.append(
            "  note: no transcript line starts with those labels, so no lines changed "
            "(the names were still recorded on the conversation); check the labels "
            "against get_conversation."
        )
    return "\n".join(lines)


@mcp.tool()
def add_thought(text: str, topics: str = "") -> str:
    """Capture a free-form THOUGHT from the user into their second brain (not from a
    recording). Use this whenever the user says things like "add to my brain / note this
    / remember that ...". `topics` is an optional comma-separated list of topic slugs to
    file the thought under (e.g. "odrive-safety, thermal"). The thought becomes
    immediately searchable and is filed into the given topic notes."""
    topic_list = [t.strip() for t in topics.split(",") if t.strip()]
    path = query_mod.add_thought(text, topic_list)
    slugs = query_mod.topic_slugs(topic_list)  # as filed: slugified, no repeats
    filed = f" filed under: {', '.join(slugs)}" if slugs else ""
    return f"Saved thought → {path.name}{filed}"


@mcp.tool()
def list_topics(query: str = "") -> str:
    """List the living topic notes (accumulated knowledge across conversations) with how
    many conversations have contributed to each and when each was last updated. Use to
    see what the brain knows about. Pass `query` to keep only topics whose slug or title
    contains it (case-insensitive), e.g. list_topics("safety")."""
    query = (query or "").strip()
    topics = query_mod.list_topics(query)
    if not topics:
        if not query:
            return "No topic notes yet."
        close = query_mod.suggest_topics(query)
        hint = f" Closest: {', '.join(close)}" if close else ""
        return f"No topic notes match {query!r}.{hint}"
    matching = f" matching {query!r}" if query else ""
    lines = [f"{len(topics)} topic(s){matching}:"]
    for t in topics:
        lines.append(
            f"  - {t['slug']}  ({t['entries']} contribution(s), updated {t['updated']})"
            f" — {t['title']}"
        )
    return "\n".join(lines)


@mcp.tool()
def get_topic(topic: str = "", slug: str = "") -> str:
    """Return the full living topic note for a slug (e.g. 'robot-safety-control-architecture').
    This is synthesized, accumulated knowledge — prefer it over raw transcript search when
    the user asks 'what do we know / what's our thinking about <topic>'. `slug` is accepted
    as an alias for `topic`. If no note has that slug, the closest slugs are suggested."""
    topic = (topic or slug).strip()
    if not topic:
        return "get_topic needs topic=<slug>. Find one with list_topics(query=<keyword>)."
    note = query_mod.get_topic(topic)
    if note is not None:
        return note

    close = query_mod.suggest_topics(topic)
    if not close:
        return (
            f"No topic note {topic!r}, and nothing close to it. list_topics(query=<keyword>) "
            'filters topics by name; search_conversations(<words>, kind="topic") searches inside them.'
        )
    titles = {t["slug"]: t["title"] for t in query_mod.list_topics()}
    listing = "\n".join(f"  - {s} — {titles[s]}" for s in close)
    return f"No topic note {topic!r}. Closest topics:\n{listing}"


@mcp.tool()
def list_action_items(open_only: bool = True) -> str:
    """List action items: those extracted from distilled conversations (with owner/task
    and source conversation) plus checklist lines ("- [ ] ...") typed into thoughts. Use
    for 'what do I need to do', 'open action items', or to help answer 'who should I talk
    to today' by seeing what's outstanding and who owns it. `open_only=False` also lists
    the ones already ticked off."""
    items = query_mod.list_action_items(open_only=open_only)
    if not items:
        return "No open action items found." if open_only else "No action items found."
    lines = [f"{len(items)} action item(s):"]
    for it in items:
        mark = " " if not it["done"] else "x"
        lines.append(f"  - [{mark}] {it['task']}\n      (from {it['source']}, {it['date']})")
    return "\n".join(lines)


MCP_HTTP_PORT = 8765


if __name__ == "__main__":
    if sys.argv[1:] == ["--http"]:
        mcp.settings.port = MCP_HTTP_PORT  # host stays 127.0.0.1: local clients only
        mcp.run(transport="streamable-http")
    elif sys.argv[1:]:
        sys.exit(f"usage: {sys.argv[0]} [--http]")
    else:
        mcp.run()  # stdio
