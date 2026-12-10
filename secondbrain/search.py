"""Human-readable formatting for search results."""

_SNIPPET_LEN = 300


def format_results(results: list[dict]) -> str:
    """Render search results as a pretty multi-line string."""
    if not results:
        return "No results."

    blocks = []
    for rank, r in enumerate(results, start=1):
        title = r.get("title") or "(untitled)"
        source = r.get("source", "")
        kind = r.get("kind", "conversation")
        section = r.get("section", "")
        date = r.get("date", "")
        score = r.get("score", 0.0)
        topics = r.get("topics", "")

        text = (r.get("text") or "").strip()
        snippet = text.replace("\n", " ")
        if len(snippet) > _SNIPPET_LEN:
            snippet = snippet[:_SNIPPET_LEN].rstrip() + "…"

        tag = f"{kind}/{section}" if section and section != kind else kind
        header = f"{rank}. {title}  [{tag}: {source}]"
        meta_parts = [f"date: {date or '—'}", f"score: {score:.4f}"]
        if topics:
            meta_parts.append(f"topics: {topics}")
        meta = "   " + "   ".join(meta_parts)
        body = f"   {snippet}"
        blocks.append("\n".join((header, meta, body)))

    return "\n\n".join(blocks)
