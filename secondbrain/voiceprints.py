"""Local voiceprints: recognise enrolled people by their voice.

Diarization gives every speaker in a recording an anonymous cluster (SPEAKER_00) and one
embedding of that cluster's voice. Enrolling a cluster under a name stores its embedding
here; each later recording compares its clusters against the enrolled voices and takes the
name when the match is confident (see `match_speakers`).

Two kinds of file, both gitignored and never leaving this machine:

  voiceprints.json          the enrolled voices
      {"voices": {"<Name>": {"centroid": [...],
                             "samples": [{"source": "<conversation id>", "speaker": "SPEAKER_00",
                                          "vector": [...], "added_at": "<ISO time>"}]}}}
  embeddings/<conv id>.json  the clusters of one recording, kept so a voice can be
                             enrolled from it later
      {"speakers": {"SPEAKER_00": {"duration_s": 123.4, "vector": [...]}}}

Embeddings from different diarization models are not comparable, so everything in the
store must have the same dimension.

Fail-hard: a corrupt store, a bad vector or a dimension mismatch raises.
"""
import json
import math
import os
import stat
import tempfile
from datetime import datetime
from pathlib import Path

from secondbrain import config


def atomic_write_text(path: Path, text: str) -> None:
    """Replace `path` with `text` in one step, so a crash mid-write can't truncate it.

    A new file is private to the user (0600); an existing one keeps its permissions.
    """
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- vector helpers


def normalize(vec) -> list[float]:
    """`vec` scaled to unit length. Raises ValueError if it is empty, zero or non-finite."""
    values = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in values))
    if not values or not math.isfinite(norm) or norm == 0.0:
        raise ValueError(
            f"Not a usable voice embedding ({len(values)} values, norm {norm}): "
            "it must be non-empty, finite and non-zero."
        )
    return [x / norm for x in values]


def cosine_similarity(a, b) -> float:
    """Cosine of the angle between two embeddings: 1.0 same direction, 0.0 unrelated."""
    if len(a) != len(b):
        raise ValueError(
            f"Cannot compare voice embeddings of different sizes ({len(a)} vs {len(b)}). "
            "They come from different diarization models; voices enrolled with the old "
            "model have to be removed and enrolled again."
        )
    return sum(x * y for x, y in zip(normalize(a), normalize(b)))


def speaker_durations(turns: list[dict]) -> dict[str, float]:
    """Total seconds of speech per speaker label, from diarization turns."""
    totals: dict[str, float] = {}
    for turn in turns:
        length = max(0.0, float(turn["end"]) - float(turn["start"]))
        totals[turn["speaker"]] = totals.get(turn["speaker"], 0.0) + length
    return totals


# ---------------------------------------------------------------- per-recording embeddings


def _embeddings_path(conv_id: str) -> Path:
    conv_id = str(conv_id)
    # Ids arrive from the command line and from MCP callers: never let one leave the folder.
    if not conv_id or conv_id in (".", "..") or Path(conv_id).name != conv_id:
        raise ValueError(f"Not a conversation id: {conv_id!r} (expected a conversation file's stem)")
    return config.EMBEDDINGS_DIR / f"{conv_id}.json"


def save_recording_embeddings(
    conv_id: str, turns: list[dict], embeddings: dict[str, list[float]]
) -> Path:
    """Save one recording's speaker embeddings, with how long each speaker talked."""
    durations = speaker_durations(turns)
    speakers = {
        label: {"duration_s": round(durations.get(label, 0.0), 2), "vector": normalize(vector)}
        for label, vector in embeddings.items()
    }
    path = _embeddings_path(conv_id)
    atomic_write_text(path, json.dumps({"speakers": speakers}) + "\n")
    return path


def load_recording_embeddings(conv_id: str) -> dict[str, dict] | None:
    """{label: {"duration_s": float, "vector": [...]}} for a recording, or None if none saved."""
    path = _embeddings_path(conv_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    speakers = data.get("speakers") if isinstance(data, dict) else None
    if not isinstance(speakers, dict):
        raise ValueError(f"{path} is not a recording-embeddings file (no 'speakers' map)")
    return speakers


def delete_recording_embeddings(conv_id: str) -> bool:
    """Drop a recording's saved embeddings. True if there were any.

    Needed when a recording is diarized again: the old clusters' labels mean nothing
    against the new transcript.
    """
    path = _embeddings_path(conv_id)
    if not path.exists():
        return False
    path.unlink()
    return True


# ---------------------------------------------------------------- the enrolled voices


def _check_store(data, where) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("voices"), dict):
        raise ValueError(f'{where}: expected {{"voices": {{...}}}}')


def load_store() -> dict:
    """The whole voiceprint store; an empty one if nothing has been enrolled yet."""
    path = config.VOICEPRINTS_PATH
    if not path.exists():
        return {"voices": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON ({exc}). Repair it, or delete it and enroll again.") from exc
    _check_store(data, path)
    return data


def save_store(data: dict) -> None:
    _check_store(data, "voiceprint store")
    atomic_write_text(config.VOICEPRINTS_PATH, json.dumps(data, ensure_ascii=False) + "\n")


def _find_voice(voices: dict, name: str) -> str | None:
    """The stored spelling of `name`, ignoring case, or None if not enrolled."""
    wanted = name.strip().casefold()
    return next((key for key in voices if key.strip().casefold() == wanted), None)


def _centroid(vectors: list[list[float]]) -> list[float]:
    """Unit-length mean of unit vectors: the voice all the samples agree on."""
    return normalize([sum(column) / len(vectors) for column in zip(*vectors)])


def enroll(name: str, vector: list[float], *, source: str = "", speaker: str = "") -> dict:
    """Add one voice sample for `name` and return {"name", "samples", "dim", "replaced", "moved_from"}.

    `source` and `speaker` say where the sample came from (conversation id and cluster
    label). The same cluster enrolled twice replaces its earlier sample, and one enrolled
    under a different name before is taken away from that name: it was one person
    speaking, and leaving it with both would make the two voices indistinguishable.
    A name differing only in case from an enrolled one is the same voice.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("A voiceprint needs a name")
    vector = normalize(vector)

    data = load_store()
    voices = data["voices"]
    enrolled_dim = next((len(v["centroid"]) for v in voices.values() if v.get("centroid")), None)
    if enrolled_dim is not None and enrolled_dim != len(vector):
        raise ValueError(
            f"This embedding has {len(vector)} values but the enrolled voiceprints have "
            f"{enrolled_dim}: the diarization model has changed since they were enrolled. "
            "Remove the old voiceprints (bin/voiceprint remove <Name>) and enroll again."
        )

    def same_origin(sample: dict) -> bool:
        # A sample with no origin can't be told apart from any other; never dedupe those.
        return bool(source or speaker) and (sample.get("source"), sample.get("speaker")) == (source, speaker)

    key = _find_voice(voices, name) or name
    moved_from = []
    for other, voice in list(voices.items()):
        if other == key or not any(same_origin(s) for s in voice["samples"]):
            continue
        voice["samples"] = [s for s in voice["samples"] if not same_origin(s)]
        moved_from.append(other)
        if voice["samples"]:
            voice["centroid"] = _centroid([s["vector"] for s in voice["samples"]])
        else:
            del voices[other]

    voice = voices.setdefault(key, {"centroid": [], "samples": []})
    replaced = any(same_origin(s) for s in voice["samples"])
    voice["samples"] = [s for s in voice["samples"] if not same_origin(s)]
    voice["samples"].append({
        "source": source,
        "speaker": speaker,
        "vector": vector,
        "added_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    })
    voice["centroid"] = _centroid([s["vector"] for s in voice["samples"]])
    save_store(data)
    return {
        "name": key,
        "samples": len(voice["samples"]),
        "dim": len(vector),
        "replaced": replaced,
        "moved_from": moved_from,
    }


def enroll_from_recording(conv_id: str, speaker_label: str, name: str) -> dict:
    """Enroll `name` from one speaker cluster of an already-diarized recording.

    Returns `enroll()`'s summary plus "duration_s", how much speech the sample is built
    from. Raises FileNotFoundError if the recording has no saved embeddings and KeyError
    if it has none for that speaker.
    """
    speakers = load_recording_embeddings(conv_id)
    if speakers is None:
        raise FileNotFoundError(
            f"No saved voice embeddings for {conv_id!r} ({_embeddings_path(conv_id)} does not "
            "exist). They are saved when a recording is diarized, so recordings older than "
            "this feature have none. If its audio is still on disk, "
            f"`bin/rediarize --file conversations/{conv_id}.md` re-diarizes it and saves them."
        )
    if speaker_label not in speakers:
        have = ", ".join(
            f"{label} ({entry.get('duration_s', 0.0):.0f}s)" for label, entry in sorted(speakers.items())
        ) or "none"
        raise KeyError(
            f"{conv_id} has no saved embedding for {speaker_label!r}. Speakers it has: {have}."
        )
    entry = speakers[speaker_label]
    summary = enroll(name, entry["vector"], source=conv_id, speaker=speaker_label)
    return {**summary, "duration_s": float(entry.get("duration_s", 0.0))}


def remove_voice(name: str) -> bool:
    """Forget an enrolled voice (name matched ignoring case). False if it wasn't enrolled."""
    data = load_store()
    key = _find_voice(data["voices"], name or "")
    if key is None:
        return False
    del data["voices"][key]
    save_store(data)
    return True


def list_voices() -> list[dict]:
    """[{"name": ..., "samples": int, "dim": int}] for every enrolled voice, by name."""
    voices = load_store()["voices"]
    return [
        {"name": name, "samples": len(voice["samples"]), "dim": len(voice["centroid"])}
        for name, voice in sorted(voices.items(), key=lambda item: item[0].casefold())
    ]


# ---------------------------------------------------------------- matching


def match_speakers(
    durations: dict[str, float],
    embeddings: dict[str, list[float]],
    *,
    threshold: float | None = None,
    margin: float | None = None,
    min_seconds: float | None = None,
) -> dict[str, dict]:
    """Name the speaker clusters whose voice is confidently an enrolled one.

    Returns {speaker_label: {"name": ..., "score": cosine, "duration_s": ...}} for the
    matches only. A cluster is matched to its best-scoring voice when
      - it spoke for at least `min_seconds` (short clusters give noisy embeddings),
      - the score reaches `threshold`, and
      - it beats the runner-up voice by `margin` (two similar enrolled voices are a
        guess, and a wrong name is worse than SPEAKER_xx).
    One person can't be two clusters: if several pick the same voice, the best score
    keeps it and the others stay unnamed. Unset limits come from config.yaml.
    """
    threshold = config.VOICEPRINT_MATCH_THRESHOLD if threshold is None else threshold
    margin = config.VOICEPRINT_MARGIN if margin is None else margin
    min_seconds = config.VOICEPRINT_MIN_SECONDS if min_seconds is None else min_seconds

    centroids = {
        name: voice["centroid"] for name, voice in load_store()["voices"].items() if voice.get("centroid")
    }
    if not centroids:
        return {}

    candidates = []
    for label, vector in embeddings.items():
        duration = float(durations.get(label, 0.0))
        if duration < min_seconds:
            continue
        try:
            vector = normalize(vector)
        except (TypeError, ValueError):
            continue
        scores = sorted(
            ((cosine_similarity(vector, centroid), name) for name, centroid in centroids.items()),
            reverse=True,
        )
        best_score, best_name = scores[0]
        second_best = scores[1][0] if len(scores) > 1 else None
        if best_score >= threshold and (second_best is None or best_score - second_best >= margin):
            candidates.append((best_score, label, best_name, duration))

    matches: dict[str, dict] = {}
    claimed = set()
    for score, label, name, duration in sorted(candidates, reverse=True):
        if name in claimed:
            continue
        claimed.add(name)
        matches[label] = {"name": name, "score": score, "duration_s": duration}
    return matches
