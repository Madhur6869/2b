"""Hybrid embeddings + full-text LanceDB index for conversations, thoughts, and topics.

Fastembed produces dense 384-dim vectors and LanceDB native FTS provides BM25 keyword
matching, fused via Reciprocal Rank Fusion (RRF) in hybrid mode. Re-indexing any file
is idempotent: existing rows for that (kind, source) are deleted before re-adding.

Fail-hard: real errors (bad model, corrupt table, dimension mismatch) raise.
"""
import re
from datetime import datetime
from pathlib import Path

import fastembed
import lancedb
from lancedb.index import FTS

from secondbrain import config, store

_EMBEDDER = None
_DB = None

RAW_MARK = "<!-- RAW TRANSCRIPT -->"
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TOPIC_DATE_RE = re.compile(r"\((\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)\)")

_EXPECTED_COLS = {
    "id",
    "kind",
    "section",
    "source",
    "title",
    "date",
    "participants",
    "topics",
    "text",
    "search_text",
    "vector",
}

# Mild preference for clean synthesized content over noisy raw STT chunks.
_SECTION_WEIGHT = {
    "summary": 1.18,
    "topic": 1.15,
    "thought": 1.12,
    "transcript": 1.0,
}


def _get_embedder():
    """Lazy singleton fastembed embedder."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = fastembed.TextEmbedding(model_name=config.EMBED_MODEL)
    return _EMBEDDER


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts into 384-float vectors.

    fastembed's .embed() yields numpy arrays lazily; materialize and convert.
    """
    embedder = _get_embedder()
    return [vec.tolist() for vec in embedder.embed(texts)]


def _connect():
    """Lazy singleton LanceDB connection at config.INDEX_DIR."""
    global _DB
    if _DB is None:
        _DB = lancedb.connect(str(config.INDEX_DIR))
    return _DB


def reset_connection() -> None:
    """Reset the cached LanceDB connection (used by tests switching INDEX_DIR)."""
    global _DB
    _DB = None


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _has_current_schema(table) -> bool:
    return _EXPECTED_COLS.issubset(set(table.schema.names))


def _ensure_fts_index(table) -> None:
    """Ensure the native FTS index exists on `search_text`."""
    indices = table.list_indices()
    has_fts = any(
        "search_text" in (getattr(idx, "columns", None) or [])
        and "fts" in str(getattr(idx, "index_type", "")).lower()
        for idx in indices
    )
    if not has_fts:
        table.create_index("search_text", config=FTS(), replace=True)


def chunk_text(
    text: str,
    size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Boundary-aware window chunks with overlap; skip empty/whitespace-only chunks."""
    if size <= 0:
        raise ValueError(f"chunk size must be positive, got {size}")
    if overlap < 0 or overlap >= size:
        raise ValueError(f"overlap must be in [0, size), got {overlap} (size {size})")

    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    n = len(text)
    start = 0
    snap_margin = min(150, size // 4)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # Prefer snapping backward to a newline or word boundary within snap_margin.
            floor = max(start + size - snap_margin, start + 1)
            nl = text.rfind("\n", floor, end)
            if nl != -1:
                end = nl + 1
            else:
                sp = text.rfind(" ", floor, end)
                if sp != -1:
                    end = sp + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        if nxt <= start:
            nxt = start + max(1, size - overlap)
        start = nxt
    return chunks


def _split_conversation_sections(fm: dict, body: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (kind, [(section_name, clean_text), ...]) for a conversation/thought."""
    if fm.get("type") == "thought":
        clean = _COMMENT_RE.sub("", body).strip()
        return "thought", [("thought", clean)] if clean else []

    if RAW_MARK in body:
        summary_raw, transcript_raw = body.split(RAW_MARK, 1)
        sections: list[tuple[str, str]] = []
        summary_clean = _COMMENT_RE.sub("", summary_raw).strip()
        if summary_clean:
            sections.append(("summary", summary_clean))
        transcript_clean = transcript_raw.strip()
        if transcript_clean:
            sections.append(("transcript", transcript_clean))
        return "conversation", sections

    clean = _COMMENT_RE.sub("", body).strip()
    return "conversation", [("transcript", clean)] if clean else []


def _upsert_rows(kind: str, source: str, rows: list[dict]) -> int:
    """Replace all rows for (kind, source) with `rows`, creating the table + FTS if needed."""
    db = _connect()
    if config.LANCE_TABLE in db.table_names():
        table = db.open_table(config.LANCE_TABLE)
        if not _has_current_schema(table):
            # One-time transparent upgrade from the legacy schema (no kind/section/search_text).
            return reindex_all()
        pred = f"kind = {_sql_quote(kind)} AND source = {_sql_quote(source)}"
        table.delete(pred)
        if rows:
            table.add(rows)
            # Refresh native FTS so newly added rows are immediately indexed for shared terms.
            table.create_index("search_text", config=FTS(), replace=True)
        else:
            _ensure_fts_index(table)
        return len(rows)

    if not rows:
        return 0
    table = db.create_table(config.LANCE_TABLE, data=rows)
    table.create_index("search_text", config=FTS(), replace=True)
    return len(rows)


def delete_source(source: str, kind: str = "topic") -> None:
    """Remove all indexed chunks for a deleted/merged source."""
    db = _connect()
    if config.LANCE_TABLE not in db.table_names():
        return
    table = db.open_table(config.LANCE_TABLE)
    if _has_current_schema(table):
        table.delete(f"kind = {_sql_quote(kind)} AND source = {_sql_quote(source)}")
    else:
        table.delete(f"source = {_sql_quote(source)}")


def _build_rows_for_conversation(md_path: Path) -> tuple[str, str, list[dict]]:
    parsed = store.parse_conversation(md_path)
    stem = parsed["id"]
    fm = parsed["frontmatter"] or {}

    kind, sections = _split_conversation_sections(fm, parsed["body"])
    participants = ", ".join(str(p) for p in (fm.get("participants") or []) if p)
    topic_list = fm.get("topics") or fm.get("tags") or []
    topics_str = ", ".join(str(t) for t in topic_list if t)
    title = str(fm.get("title", "") or "")
    date = str(fm.get("date", "") or "")

    meta_prefix = " | ".join(p for p in (title, participants, topics_str) if p)

    chunk_specs: list[tuple[str, int, str, str]] = []
    for section, text in sections:
        for i, chunk in enumerate(chunk_text(text)):
            search_text = f"{meta_prefix}\n{chunk}" if meta_prefix else chunk
            chunk_specs.append((section, i, chunk, search_text))

    if not chunk_specs:
        return kind, stem, []

    vectors = embed_texts([spec[3] for spec in chunk_specs])
    rows = [
        {
            "id": f"{kind}:{stem}#{section}:{i}",
            "kind": kind,
            "section": section,
            "source": stem,
            "title": title,
            "date": date,
            "participants": participants,
            "topics": topics_str,
            "text": chunk,
            "search_text": search_text,
            "vector": vector,
        }
        for (section, i, chunk, search_text), vector in zip(chunk_specs, vectors)
    ]
    return kind, stem, rows


def _build_rows_for_topic(topic_path: Path) -> tuple[str, str, list[dict]]:
    topic_path = Path(topic_path)
    slug = topic_path.stem
    raw = topic_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else slug
    dates = _TOPIC_DATE_RE.findall(raw)
    if dates:
        date = max(dates)
    else:
        date = datetime.fromtimestamp(topic_path.stat().st_mtime).strftime("%Y-%m-%d")

    clean = _COMMENT_RE.sub("", raw).strip()
    chunks = chunk_text(clean)
    if not chunks:
        return "topic", slug, []

    meta_prefix = f"{title} | {slug}"
    search_texts = [f"{meta_prefix}\n{c}" for c in chunks]
    vectors = embed_texts(search_texts)
    rows = [
        {
            "id": f"topic:{slug}#topic:{i}",
            "kind": "topic",
            "section": "topic",
            "source": slug,
            "title": title,
            "date": date,
            "participants": "",
            "topics": slug,
            "text": chunk,
            "search_text": stext,
            "vector": vector,
        }
        for i, (chunk, stext, vector) in enumerate(zip(chunks, search_texts, vectors))
    ]
    return "topic", slug, rows


def index_file(md_path: Path) -> int:
    """Parse, chunk, embed, and (re)index a single conversation or thought file."""
    kind, stem, rows = _build_rows_for_conversation(md_path)
    return _upsert_rows(kind, stem, rows)


def index_topic(topic_path: Path) -> int:
    """Parse, chunk, embed, and (re)index a single living topic note."""
    kind, slug, rows = _build_rows_for_topic(topic_path)
    return _upsert_rows(kind, slug, rows)


def reindex_all() -> int:
    """Drop the table and rebuild it from every conversation, thought, and topic note."""
    db = _connect()
    if config.LANCE_TABLE in db.table_names():
        db.drop_table(config.LANCE_TABLE)

    all_rows: list[dict] = []
    for md_path in store.list_conversations():
        _, _, rows = _build_rows_for_conversation(md_path)
        all_rows.extend(rows)

    for topic_path in sorted(config.TOPICS_DIR.glob("*.md")):
        _, _, rows = _build_rows_for_topic(topic_path)
        all_rows.extend(rows)

    if not all_rows:
        return 0

    table = db.create_table(config.LANCE_TABLE, data=all_rows)
    table.create_index("search_text", config=FTS(), replace=True)
    return len(all_rows)


def _build_where(kind: str | None, since: str | None, until: str | None) -> str | None:
    clauses: list[str] = []
    if kind and kind.lower() != "all":
        clauses.append(f"kind = {_sql_quote(kind.lower())}")
    if since:
        clauses.append(f"date >= {_sql_quote(since.strip())}")
    if until:
        u = until.strip()
        if len(u) == 10:  # YYYY-MM-DD -> include the full day
            u = f"{u} 23:59"
        clauses.append(f"date <= {_sql_quote(u)}")
    return " AND ".join(clauses) if clauses else None


def _has_fts_tokens(query: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9]", query))


def search(
    query: str,
    k: int = config.MCP_DEFAULT_K,
    *,
    mode: str = "hybrid",
    kind: str | None = None,
    since: str | None = None,
    until: str | None = None,
    participant: str | None = None,
    topic: str | None = None,
) -> list[dict]:
    """Search the index using hybrid (vector + BM25 FTS), vector, or fts mode.

    Supports filtering by kind ('conversation'|'thought'|'topic'|'all'), date range
    (since/until as 'YYYY-MM-DD'), participant name, and topic slug.
    """
    if not query or not query.strip():
        return []
    k = max(1, int(k))
    mode = (mode or "hybrid").strip().lower()
    if mode not in ("hybrid", "vector", "fts"):
        raise ValueError(f"Unknown search mode {mode!r} (expected hybrid | vector | fts)")

    db = _connect()
    if config.LANCE_TABLE not in db.table_names():
        return []

    table = db.open_table(config.LANCE_TABLE)
    if table.count_rows() == 0:
        return []

    modern = _has_current_schema(table)
    effective_mode = mode
    if not modern:
        effective_mode = "vector"
    elif effective_mode in ("hybrid", "fts") and not _has_fts_tokens(query):
        if effective_mode == "fts":
            return []
        effective_mode = "vector"

    if modern and effective_mode in ("hybrid", "fts"):
        _ensure_fts_index(table)

    where = _build_where(kind, since, until) if modern else None
    has_post_filter = bool(participant or topic or (not modern and (kind or since or until)))
    fetch_k = max(k * 6, 30) if has_post_filter else max(k * 3, 15)

    if effective_mode == "hybrid":
        qvec = embed_texts([query])[0]
        q = table.search(query_type="hybrid").vector(qvec).text(query)
        if where:
            q = q.where(where)
        hits = q.limit(fetch_k).to_list()
    elif effective_mode == "fts":
        q = table.search(query, query_type="fts")
        if where:
            q = q.where(where)
        hits = q.limit(fetch_k).to_list()
    else:
        qvec = embed_texts([query])[0]
        q = table.search(qvec)
        if where:
            q = q.where(where)
        hits = q.limit(fetch_k).to_list()

    participant_needle = participant.strip().casefold() if participant else ""
    topic_needle = topic.strip().casefold() if topic else ""

    scored: list[dict] = []
    for hit in hits:
        h_kind = hit.get("kind", "conversation")
        h_section = hit.get("section", "transcript")
        h_participants = hit.get("participants", "") or ""
        h_topics = hit.get("topics", "") or ""
        h_text = hit.get("text", "") or ""

        if participant_needle:
            hay = f"{h_participants}\n{h_text}".casefold()
            if participant_needle not in hay:
                continue
        if topic_needle:
            hay_t = f"{h_topics},{hit.get('source', '')}".casefold()
            if topic_needle not in hay_t:
                continue

        if effective_mode == "hybrid":
            raw_score = float(hit.get("_relevance_score", 0.0))
            rank_key = raw_score * _SECTION_WEIGHT.get(h_section, 1.0)
        elif effective_mode == "fts":
            raw_score = float(hit.get("_score", 0.0))
            rank_key = raw_score * _SECTION_WEIGHT.get(h_section, 1.0)
        else:
            # Vector mode returns L2 distance (lower = better); convert to similarity for ranking.
            dist = float(hit.get("_distance", 0.0))
            raw_score = dist
            rank_key = (1.0 / (1.0 + max(0.0, dist))) * _SECTION_WEIGHT.get(h_section, 1.0)

        scored.append(
            {
                "kind": h_kind,
                "section": h_section,
                "source": hit["source"],
                "title": hit["title"],
                "date": hit["date"],
                "participants": h_participants,
                "topics": h_topics,
                "text": h_text,
                "score": raw_score,
                "_rank": rank_key,
            }
        )

    scored.sort(key=lambda r: r["_rank"], reverse=True)

    # Diversity cap: avoid letting one long transcript flood all k slots.
    max_per_source = 2 if k >= 3 else k
    per_source: dict[tuple[str, str], int] = {}
    results: list[dict] = []
    overflow: list[dict] = []
    for r in scored:
        key = (r["kind"], r["source"])
        cnt = per_source.get(key, 0)
        if cnt < max_per_source:
            per_source[key] = cnt + 1
            results.append(r)
        else:
            overflow.append(r)
        if len(results) >= k:
            break
    if len(results) < k:
        results.extend(overflow[: k - len(results)])

    for r in results:
        r.pop("_rank", None)
    return results
