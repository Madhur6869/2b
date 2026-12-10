"""Put real names on a conversation's speakers.

Diarization labels each turn of the raw transcript with an anonymous cluster:

    SPEAKER_00: so the planner budget is the real problem
    SPEAKER_01: right, and nobody owns it

`relabel_conversation` rewrites those line prefixes to names, records the mapping in the
frontmatter (`speakers: {SPEAKER_00: Alex}`) and adds the names to `participants`, where a
name takes the place of its cluster's SPEAKER_xx placeholder.
`apply_voiceprints_to_conversation` does the same for the clusters whose voice matches
an enrolled voiceprint (secondbrain/voiceprints.py).

Only the raw transcript is touched: a distilled file's summary is prose, and a name in
it is not a speaker label.
"""
import re
import sys
from pathlib import Path

import yaml

from secondbrain import config, store, voiceprints

RAW_MARK = "<!-- RAW TRANSCRIPT -->"
_PLACEHOLDER_RE = re.compile(r"SPEAKER_\d+")


def is_placeholder(label) -> bool:
    """Whether `label` is an anonymous diarization cluster (SPEAKER_00) rather than a name."""
    return bool(_PLACEHOLDER_RE.fullmatch(str(label).strip()))


def merge_participants(participants: list[str], names) -> list[str]:
    """`participants` followed by each of `names` not already there (ignoring case)."""
    merged = list(participants or [])
    seen = {str(p).strip().casefold() for p in merged}
    for name in names:
        key = str(name).strip().casefold()
        if key and key not in seen:
            seen.add(key)
            merged.append(name)
    return merged


def _split_raw(body: str) -> tuple[str, str]:
    """(everything up to and including the raw-transcript marker, the raw transcript).

    An undistilled file has no marker and is all transcript.
    """
    head, mark, raw = body.partition(RAW_MARK)
    return (head + mark, raw) if mark else ("", body)


def _label_pattern(labels) -> re.Pattern:
    """Matches any of `labels` as the speaker prefix of a transcript line ("LABEL:")."""
    alternation = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    return re.compile(rf"^([ \t]*)({alternation})(?=[ \t]*:)", re.MULTILINE)


def _count_labels(text: str, labels) -> dict[str, int]:
    """How many transcript lines start with each of `labels`."""
    counts = dict.fromkeys(labels, 0)
    if counts:
        for match in _label_pattern(counts).finditer(text):
            counts[match.group(2)] += 1
    return counts


def _rewrite_labels(text: str, renames: dict[str, str]) -> tuple[str, int]:
    """Rename line-start speaker labels; returns (new text, lines changed).

    All renames happen in one pass, so swapping two labels, or renaming A to B while B
    becomes C, does what the mapping says instead of chaining.
    """
    if not renames:
        return text, 0
    return _label_pattern(renames).subn(lambda m: m.group(1) + renames[m.group(2)], text)


def _clean_mapping(mapping: dict[str, str]) -> dict[str, str]:
    cleaned = {}
    for old, new in (mapping or {}).items():
        old, new = str(old or "").strip(), str(new or "").strip()
        if old and new and old != new:
            cleaned[old] = new
    return cleaned


def relabel_conversation(
    md_path: Path,
    mapping: dict[str, str],
    *,
    enroll: bool = False,
    source_note: str = "manual",
) -> dict:
    """Rename speakers in a conversation: `mapping` is {current label: real name}.

    The current label is normally a diarization cluster (SPEAKER_00). To correct an
    earlier naming, either form works: the cluster again ({SPEAKER_00: "Sam"}), or the
    name now in the transcript ({"Alex": "Sam"}). Both rewrite the lines and repoint the
    cluster in the frontmatter.

    A label that starts no transcript line and that the frontmatter `speakers` doesn't
    know (as a cluster or as a name) is a typo or a guess. It is left out of the
    frontmatter and reported under "unmatched"; the other labels are still renamed.

    In `participants`, a named cluster's SPEAKER_xx placeholder gives way to the name. A
    name being corrected stays: that person may still have been in the room.

    With `enroll`, every renamed cluster that has a saved embedding and enough speech
    (config.VOICEPRINT_MIN_SECONDS) is also enrolled as a voiceprint for its new name.
    `source_note` says who decided (manual, voiceprint, ...) and goes in the log line.

    Returns {"conversation_id", "replaced" (lines rewritten), "participants", "enrolled",
    "unmatched" (the labels of `mapping` that were skipped)}.
    """
    md_path = Path(md_path)
    parsed = store.parse_conversation(md_path)
    fm = dict(parsed["frontmatter"] or {})
    mapping = _clean_mapping(mapping)
    assigned = dict(fm.get("speakers") or {})  # cluster label -> name it already has
    unchanged = {
        "conversation_id": md_path.stem,
        "replaced": 0,
        "participants": list(fm.get("participants") or []),
        "enrolled": [],
        "unmatched": [],
    }
    if not mapping:
        return unchanged

    head, raw = _split_raw(parsed["body"])
    lines = _count_labels(raw, mapping)
    known = {*assigned, *assigned.values()}
    unmatched = [old for old in mapping if not lines[old] and old not in known]
    if len(unmatched) == len(mapping):
        print(
            f"[speakers] {md_path.stem}: no transcript line is labelled "
            f"{', '.join(unmatched)} ({source_note}); nothing changed",
            file=sys.stderr,
        )
        return {**unchanged, "unmatched": unmatched}

    renames: dict[str, str] = {}   # label as written in the transcript -> new name
    clusters: dict[str, str] = {}  # diarization cluster -> new name
    for old, new in mapping.items():
        if old in unmatched:
            continue
        renames[old] = new
        named_old = [label for label, name in assigned.items() if name == old]
        if old not in assigned and named_old:
            # `old` is a name given earlier: repoint the cluster(s) that carry it.
            clusters.update({label: new for label in named_old})
            continue
        clusters[old] = new
        # The cluster's lines may already read as its earlier name. Rewrite those too,
        # unless another cluster shares that name and its lines can't be told apart.
        earlier = assigned.get(old)
        if (
            earlier
            and earlier != new
            and earlier not in mapping
            and list(assigned.values()).count(earlier) == 1
        ):
            renames.setdefault(earlier, new)

    # Enroll before touching the file: if the voiceprint store refuses (say the model
    # changed and the embedding sizes differ) nothing is left half-done, and running it
    # again after a later failure just replaces the same samples.
    enrolled: list[str] = []
    if enroll:
        saved = voiceprints.load_recording_embeddings(md_path.stem) or {}
        for label, name in clusters.items():
            entry = saved.get(label)
            if entry and float(entry.get("duration_s", 0.0)) >= config.VOICEPRINT_MIN_SECONDS:
                voiceprints.enroll(name, entry["vector"], source=md_path.stem, speaker=label)
                if name not in enrolled:
                    enrolled.append(name)

    raw, replaced = _rewrite_labels(raw, renames)
    fm["speakers"] = {**assigned, **clusters}
    # A cluster that has a name is no longer a participant under its placeholder. One
    # that some cluster was renamed *to* (two anonymous labels swapped) is still in use.
    in_use = {str(name).strip() for name in fm["speakers"].values()}
    named = {label for label in (*fm["speakers"], *renames) if is_placeholder(label)} - in_use
    fm["participants"] = merge_participants(
        [p for p in fm.get("participants") or [] if str(p).strip() not in named],
        [name for name in clusters.values() if not is_placeholder(name)],
    )
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, default_flow_style=None, allow_unicode=True)
    voiceprints.atomic_write_text(md_path, f"---\n{fm_yaml}---\n{head}{raw}")

    # Imported here: the index pulls in the embedding model, which callers that only
    # list or enroll voices shouldn't pay for.
    from secondbrain import index

    index.index_file(md_path)

    # stderr, not stdout: the MCP server calls this, and over stdio its stdout is the protocol.
    pairs = ", ".join(f"{label} -> {name}" for label, name in clusters.items())
    print(
        f"[speakers] {md_path.stem}: {pairs} ({source_note}); {replaced} line(s) relabelled"
        + (f"; enrolled {', '.join(enrolled)}" if enrolled else "")
        + (f"; not in the transcript, skipped: {', '.join(unmatched)}" if unmatched else ""),
        file=sys.stderr,
    )
    return {
        "conversation_id": md_path.stem,
        "replaced": replaced,
        "participants": fm["participants"],
        "enrolled": enrolled,
        "unmatched": unmatched,
    }


def apply_voiceprints_to_conversation(md_path: Path) -> dict:
    """Name a conversation's still-anonymous speakers from the enrolled voiceprints.

    Uses the embeddings saved when the recording was diarized. A cluster is left alone
    if the frontmatter already names it (a person or the distiller decided; a voice
    match doesn't overrule that) or if no transcript line carries its label any more.

    Returns `relabel_conversation`'s result plus "matched" ({label: {"name", "score",
    "duration_s"}} for what was applied) and, when nothing was, "skipped" with the reason.
    """
    md_path = Path(md_path)
    parsed = store.parse_conversation(md_path)
    fm = parsed["frontmatter"] or {}
    result = {
        "conversation_id": md_path.stem,
        "replaced": 0,
        "participants": list(fm.get("participants") or []),
        "enrolled": [],
        "unmatched": [],
        "matched": {},
    }

    saved = voiceprints.load_recording_embeddings(md_path.stem)
    if not saved:
        return {**result, "skipped": "no saved voice embeddings for this recording"}

    # Every cluster competes, named or not: one already named can still be the best
    # claim on a voice, which keeps a weaker anonymous cluster from taking that name.
    matches = voiceprints.match_speakers(
        {label: float(entry.get("duration_s", 0.0)) for label, entry in saved.items()},
        {label: entry["vector"] for label, entry in saved.items()},
    )
    assigned = fm.get("speakers") or {}
    _, raw = _split_raw(parsed["body"])
    matches = {
        label: match
        for label, match in matches.items()
        if label not in assigned and _label_pattern([label]).search(raw)
    }
    if not matches:
        return {**result, "skipped": "no unnamed speaker matches an enrolled voice"}

    relabelled = relabel_conversation(
        md_path,
        {label: match["name"] for label, match in matches.items()},
        enroll=False,
        source_note="voiceprint",
    )
    return {**relabelled, "matched": matches}
