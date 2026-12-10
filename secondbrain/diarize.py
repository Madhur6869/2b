"""Speaker diarization (who-said-what) via pyannote.audio.

Produces speaker turns, aligns them to the Whisper transcript segments by maximal
time overlap, and renders a speaker-labelled transcript. The distillation step then
maps the anonymous SPEAKER_xx labels to real participant names from context.

Fail-hard: if enabled and the model/token is missing, we raise rather than silently
producing an unattributed transcript.
"""
import warnings
from pathlib import Path

from secondbrain import config

# pyannote.audio.core.io prints a 13 KB UserWarning at import when torchcodec can't load
# its FFmpeg libraries. We never use that decoder (see _load_waveform), so the warning is
# pure noise in every ingest log. Must be registered before pyannote.audio is imported.
warnings.filterwarnings("ignore", category=UserWarning, module=r"pyannote\.audio\.core\.io")

_PIPELINE = None
_PIPELINE_DEVICE = "cpu"  # device the loaded pipeline actually sits on


def _resolve_device():
    """Torch device for pyannote, from config.DIARIZE_DEVICE.

    'auto' prefers the Apple GPU (mps) and falls back to cpu. Transcription already
    runs on the GPU via MLX; pyannote is plain torch and stays on CPU unless moved
    explicitly, which makes it the slowest leg of ingest on long recordings.
    """
    import torch

    # getattr, not attribute access: a long-running process (the menubar) may hold a
    # config module imported before this setting existed. Throwing there would kill
    # diarization entirely and ingest.py would silently save an unlabelled transcript.
    want = getattr(config, "DIARIZE_DEVICE", "auto") or "auto"
    if want in ("auto", "mps"):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if want == "mps":
            print("[diarize] WARNING: device=mps requested but MPS is unavailable; using cpu.")
        return torch.device("cpu")
    return torch.device(want)


def _get_pipeline():
    global _PIPELINE, _PIPELINE_DEVICE
    if _PIPELINE is None:
        from pyannote.audio import Pipeline

        token = config.resolve_hf_token()
        print(f"[diarize] loading {config.DIARIZE_MODEL} (first run downloads the model)...")
        # pyannote/huggingface_hub renamed `use_auth_token` -> `token` in newer versions.
        try:
            pipe = Pipeline.from_pretrained(config.DIARIZE_MODEL, token=token)
        except TypeError:
            pipe = Pipeline.from_pretrained(config.DIARIZE_MODEL, use_auth_token=token)
        if pipe is None:
            raise RuntimeError(
                f"pyannote returned no pipeline for {config.DIARIZE_MODEL!r}. Accept the "
                f"model's terms at https://huggingface.co/{config.DIARIZE_MODEL} with the "
                f"same account as your token."
            )
        device = _resolve_device()
        if device.type != "cpu":
            try:
                pipe.to(device)
                _PIPELINE_DEVICE = device.type
                print(f"[diarize] pipeline on {device.type}")
            except Exception as exc:
                print(f"[diarize] WARNING: could not move pipeline to {device.type} "
                      f"({type(exc).__name__}: {exc}); staying on cpu.")
        _PIPELINE = pipe
    return _PIPELINE


def _load_waveform(audio_path: Path) -> dict:
    """The audio as pyannote's in-memory input, decoded with soundfile.

    Given a path, pyannote decodes through torchcodec, which links against one of a fixed
    set of FFmpeg major versions. `brew upgrade` to FFmpeg 9 (2026-10-22) broke it, and
    every recording for two weeks lost its speaker labels. Our files are all plain WAV.
    """
    import soundfile as sf
    import torch

    samples, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(samples.T), "sample_rate": rate}  # (channel, time)


def _speaker_embeddings(output, annotation) -> dict[str, list[float]]:
    """One L2-normalized voice embedding per speaker label, from a pyannote 4.x result.

    `speaker_embeddings` has one row per label, in `annotation.labels()` order. pyannote
    zero-pads the rows of speakers it has no centroid for; those and any non-finite row
    are left out, so every vector returned is usable for cosine matching. Empty when the
    pipeline gives no embeddings (pyannote 3.x, or oracle clustering).
    """
    matrix = getattr(output, "speaker_embeddings", None)
    if matrix is None:
        return {}
    import numpy as np

    matrix = np.asarray(matrix, dtype=np.float64)
    labels = list(annotation.labels())
    if matrix.ndim != 2 or matrix.shape[0] != len(labels):
        # Rows can't be attributed to speakers. The turns are still good, and losing
        # them over an optional extra would cost the whole transcript its labels.
        print(f"[diarize] WARNING: speaker_embeddings shape {matrix.shape} does not match "
              f"{len(labels)} speaker label(s); saving no voice embeddings.")
        return {}
    embeddings = {}
    for label, row in zip(labels, matrix):
        norm = float(np.linalg.norm(row))
        if not np.all(np.isfinite(row)) or not np.isfinite(norm) or norm == 0.0:
            continue
        embeddings[str(label)] = (row / norm).tolist()
    return embeddings


def diarize(audio_path: Path, num_speakers: int | None = None) -> list[dict]:
    """Return speaker turns: [{'start': float, 'end': float, 'speaker': str}, ...].

    Pass num_speakers (e.g. the known participant count) to guide clustering — on
    far-field mono audio the pipeline otherwise under-counts similar voices.
    """
    return diarize_with_embeddings(audio_path, num_speakers=num_speakers)[0]


def diarize_with_embeddings(
    audio_path: Path, num_speakers: int | None = None
) -> tuple[list[dict], dict[str, list[float]]]:
    """Speaker turns plus one voice embedding per speaker: (turns, {label: vector}).

    Turns are as in `diarize()`. The embeddings are what voiceprint matching compares
    against enrolled voices (secondbrain/voiceprints.py); the dict is empty when the
    pipeline produces none.
    """
    global _PIPELINE_DEVICE
    pipeline = _get_pipeline()
    print(f"[diarize] diarizing {Path(audio_path).name}"
          f"{f' (num_speakers={num_speakers})' if num_speakers else ''}...")

    audio = _load_waveform(audio_path)

    def _run(pipe):
        if num_speakers and num_speakers > 1:
            return pipe(audio, num_speakers=num_speakers)
        return pipe(audio)

    try:
        output = _run(pipeline)
    except Exception as exc:
        # Metal doesn't implement every op pyannote uses. Losing speaker labels
        # outright is worse than a slow run, so retry on CPU — loudly, and pin the
        # pipeline there so the rest of this process doesn't pay the failure twice.
        import torch

        if _PIPELINE_DEVICE == "cpu":
            raise  # already on CPU — this is a real failure, not an op-coverage gap
        print(f"[diarize] WARNING: {_PIPELINE_DEVICE} diarization failed "
              f"({type(exc).__name__}: {exc}). Retrying on cpu.")
        pipeline.to(torch.device("cpu"))
        _PIPELINE_DEVICE = "cpu"
        output = _run(pipeline)
    # pyannote 4.x wraps the result in a DiarizeOutput; unwrap to the Annotation
    # (which exposes itertracks). 3.x already returns the Annotation directly.
    annotation = getattr(output, "speaker_diarization", output)
    turns = [
        {"start": float(turn.start), "end": float(turn.end), "speaker": speaker}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    # No turns would label every line SPEAKER_? yet count as diarized, which makes the
    # audio eligible for deletion (prune.py) with nothing recovered.
    if not turns:
        raise RuntimeError(f"pyannote found no speech turns in {Path(audio_path).name}")
    embeddings = _speaker_embeddings(output, annotation)
    n_speakers = len({t["speaker"] for t in turns})
    print(f"[diarize] done: {len(turns)} turns, {n_speakers} speaker(s), "
          f"{len(embeddings)} voice embedding(s)")
    return turns, embeddings


def _overlap(a_start, a_end, b_start, b_end) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def label_segments(segments: list[dict], turns: list[dict]) -> list[dict]:
    """Attach a 'speaker' to each Whisper segment by maximal time overlap."""
    labeled = []
    for seg in segments:
        best_speaker, best_ov = "SPEAKER_?", 0.0
        for t in turns:
            ov = _overlap(seg["start"], seg["end"], t["start"], t["end"])
            if ov > best_ov:
                best_ov, best_speaker = ov, t["speaker"]
        labeled.append({**seg, "speaker": best_speaker})
    return labeled


def format_labeled_text(labeled: list[dict]) -> str:
    """Render 'SPEAKER_xx: text' blocks, merging consecutive same-speaker segments."""
    lines, cur_speaker, buf = [], None, []
    for seg in labeled:
        if seg["speaker"] != cur_speaker:
            if buf:
                lines.append(f"{cur_speaker}: " + " ".join(buf).strip())
            cur_speaker, buf = seg["speaker"], [seg["text"]]
        else:
            buf.append(seg["text"])
    if buf:
        lines.append(f"{cur_speaker}: " + " ".join(buf).strip())
    return "\n".join(lines)
