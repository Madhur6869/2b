"""Shared fixtures: a throwaway brain in a temporary directory, and a fake embedder.

No test may read or write the real conversations/, topics/, index/, embeddings/ or
voiceprints.json, run the `claude` CLI, or load a speech or diarization model. `TempBrain`
enforces the first two: it points every path in `secondbrain.config` at a temporary
directory and makes the `claude` call and the real embedding model raise if reached.
"""
import contextlib
import hashlib
import io
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from secondbrain import config, distill, index

# config attribute -> where it lives under the temporary root
_PATHS = {
    "AUDIO_DIR": "audio",
    "CONVERSATIONS_DIR": "conversations",
    "TOPICS_DIR": "topics",
    "INDEX_DIR": "index",
    "EMBEDDINGS_DIR": "embeddings",
    "VOICEPRINTS_PATH": "voiceprints.json",
    "PEOPLE_PATH": "people.yaml",
    "GLOSSARY_PATH": "glossary.yaml",
}
_DIRS = ("AUDIO_DIR", "CONVERSATIONS_DIR", "TOPICS_DIR", "INDEX_DIR", "EMBEDDINGS_DIR")

TOPIC_INTRO = (
    "_Living note — knowledge accumulated across conversations. "
    "Auto-maintained by the second brain._"
)

# ---------------------------------------------------------------- fake embedder

EMBED_DIM = 128
_WORD_RE = re.compile(r"[a-z0-9]+")


def fake_embed_texts(texts: list[str]) -> list[list[float]]:
    """Unit bag-of-words vectors: texts that share words point the same way.

    Stands in for fastembed so the vector and hybrid paths run without loading a model.
    Each word is hashed to one of EMBED_DIM slots, so the same text always gets the same
    vector, in any process.
    """
    vectors = []
    for text in texts:
        vec = [0.0] * EMBED_DIM
        for word in _WORD_RE.findall(text.lower()):
            slot = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big")
            vec[slot % EMBED_DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if not norm:  # no words: any fixed direction will do, a zero vector will not
            vec[0] = norm = 1.0
        vectors.append([x / norm for x in vec])
    return vectors


def fastembed_model_cached() -> bool:
    """Whether the configured embedding model is already on disk, so the one test that
    loads the real model can run offline. Looks without creating the cache directory."""
    from fastembed import TextEmbedding

    cache = Path(os.getenv("FASTEMBED_CACHE_PATH") or Path(tempfile.gettempdir()) / "fastembed_cache")
    for model in TextEmbedding.list_supported_models():
        if model["model"] != config.EMBED_MODEL:
            continue
        repo = (model.get("sources") or {}).get("hf") or ""
        snapshots = cache / f"models--{repo.replace('/', '--')}" / "snapshots"
        return any(snapshots.glob(f"*/{model['model_file']}"))
    return False


# ---------------------------------------------------------------- the temporary brain


def _no_claude(prompt: str) -> str:
    raise AssertionError("a test reached the real `claude` CLI; patch distill._run_claude")


def _no_embedder():
    raise AssertionError("a test reached the real embedding model; use the fake embedder")


class TempBrain:
    """An empty brain in a temporary directory, for the life of start() ... stop().

    `embedder` is "fake" (fake_embed_texts, the default) or "real" (fastembed itself, for
    the one smoke test that checks the real model still fits the index).
    """

    def __init__(self, embedder: str = "fake"):
        if embedder not in ("fake", "real"):
            raise ValueError(f"embedder must be 'fake' or 'real', got {embedder!r}")
        self.embedder = embedder
        self.root: Path | None = None
        self.output = io.StringIO()  # everything the code under test printed
        self._stack = contextlib.ExitStack()

    def start(self) -> Path:
        stack = self._stack
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="2b-test-"))).resolve()
        stack.enter_context(mock.patch.object(config, "ROOT", self.root))
        for attr, name in _PATHS.items():
            stack.enter_context(mock.patch.object(config, attr, self.root / name))
        for attr in _DIRS:
            getattr(config, attr).mkdir()
        # mcp_server copied CONVERSATIONS_DIR out of config when it was imported.
        if "mcp_server" in sys.modules:
            stack.enter_context(
                mock.patch.object(sys.modules["mcp_server"], "CONVERSATIONS_DIR", config.CONVERSATIONS_DIR)
            )

        stack.enter_context(mock.patch.object(distill, "_run_claude", _no_claude))
        stack.enter_context(mock.patch.object(index, "_EMBEDDER", None))
        if self.embedder == "fake":
            stack.enter_context(mock.patch.object(index, "embed_texts", fake_embed_texts))
            stack.enter_context(mock.patch.object(index, "_get_embedder", _no_embedder))
        else:
            # The model is on disk (the caller checked): never reach for the network.
            stack.enter_context(mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))

        # The modules log with print(); keep that out of the test report.
        stack.enter_context(contextlib.redirect_stdout(self.output))
        stack.enter_context(contextlib.redirect_stderr(self.output))

        index.reset_connection()  # the cached connection points at another INDEX_DIR
        stack.callback(index.reset_connection)
        return self.root

    def stop(self) -> None:
        self._stack.close()


class BrainTestCase(unittest.TestCase):
    """A test case whose every test gets its own empty TempBrain (`self.brain`, `self.root`)."""

    embedder = "fake"

    def setUp(self):
        self.brain = TempBrain(self.embedder)
        self.root = self.brain.start()
        self.addCleanup(self.brain.stop)


# ---------------------------------------------------------------- writing fixture notes

_STAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})")


def date_of(conv_id: str) -> str:
    """'2026-03-01 09:30' for an id that starts '2026-03-01_0930'."""
    stamp = _STAMP_RE.match(conv_id)
    if not stamp:
        raise ValueError(f"fixture id {conv_id!r} must start with a YYYY-MM-DD_HHMM stamp")
    return f"{stamp[1]} {stamp[2]}:{stamp[3]}"


def _write_note(conv_id: str, frontmatter: dict, body: str) -> Path:
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False, default_flow_style=None, allow_unicode=True)
    path = config.CONVERSATIONS_DIR / f"{conv_id}.md"
    path.write_text(f"---\n{fm_yaml}---\n{body}", encoding="utf-8")
    return path


def write_conversation(
    conv_id: str,
    *,
    title: str = "",
    participants=(),
    transcript: str = "",
    summary: str | None = None,
    **frontmatter,
) -> Path:
    """Write conversations/<conv_id>.md the way ingest (and, given `summary`, distill) does.

    The date comes from the id's stamp unless `date=` is passed; other keyword arguments
    go into the frontmatter as they are.
    """
    fm = {
        "date": frontmatter.pop("date", None) or date_of(conv_id),
        "participants": list(participants),
        "title": title,
        **frontmatter,
    }
    if summary is None:
        return _write_note(conv_id, fm, f"{transcript.strip()}\n")
    fm.setdefault("distilled", True)
    body = (
        f"{distill.SUMMARY_MARK}\n{summary.strip()}\n\n"
        f"{distill.RAW_MARK}\n{transcript.strip()}\n"
    )
    return _write_note(conv_id, fm, body)


def write_thought(conv_id: str, text: str, *, tags=(), title: str = "") -> Path:
    """Write a typed thought the way store.write_thought does, under a chosen id."""
    fm = {
        "date": date_of(conv_id),
        "type": "thought",
        "participants": ["Me"],
        "tags": list(tags),
        "source": "session",
        "title": title or " ".join(text.split()[:8]),
        "distilled": True,
    }
    return _write_note(conv_id, fm, f"{text.strip()}\n")


def topic_entry(conv_id: str, conv_title: str, body: str, date: str = "") -> str:
    """One `## From:` entry of a topic note, as the distiller appends it."""
    return f"## From: {conv_title} ({date or date_of(conv_id)}) — [[{conv_id}]]\n{body.strip()}\n"


def write_topic(slug: str, title: str, entries=(), synthesis: str = "") -> Path:
    """Write topics/<slug>.md: title, intro line, optional synthesis block, then entries
    (each a (conv_id, conversation title, body) tuple or a ready-made topic_entry string)."""
    parts = [f"# {title}", TOPIC_INTRO]
    if synthesis:
        parts.append(synthesis.strip())
    for entry in entries:
        parts.append((entry if isinstance(entry, str) else topic_entry(*entry)).strip())
    path = config.TOPICS_DIR / f"{slug}.md"
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return path


def frontmatter_of(path: Path) -> dict:
    from secondbrain import store

    return store.parse_conversation(path)["frontmatter"]


def write_people(people: list[dict]) -> None:
    config.PEOPLE_PATH.write_text(yaml.safe_dump(people, sort_keys=False), encoding="utf-8")


def write_glossary(entries: list) -> None:
    config.GLOSSARY_PATH.write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")
