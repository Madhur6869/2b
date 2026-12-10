"""Voiceprints (enrolling and matching voices) and putting names on a transcript's speakers."""
import contextlib
import io
import json
import math
import stat
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for _helpers, however this is run

import _helpers as h

from secondbrain import config, index, speakers, voiceprints

CONV = "2026-03-01_0900_planner"
OTHER = "2026-03-02_1000_review"
ADA, GRACE = "Ada Lovelace", "Grace Hopper"

TRANSCRIPT = (
    "SPEAKER_00: so the planner budget is the real problem\n"
    "SPEAKER_01: right, and nobody owns it\n"
    "SPEAKER_00: I can take it this week\n"
)


def unit(*values: float) -> list[float]:
    return voiceprints.normalize(values)


def body_of(path: Path) -> str:
    return path.read_text(encoding="utf-8").split("---\n", 2)[2]


def save_embeddings(conv_id: str, clusters: dict[str, tuple[float, list[float]]]) -> None:
    """Save a recording's clusters, given as {label: (seconds of speech, vector)}."""
    turns = [{"speaker": label, "start": 0.0, "end": seconds} for label, (seconds, _) in clusters.items()]
    voiceprints.save_recording_embeddings(conv_id, turns, {label: vec for label, (_, vec) in clusters.items()})


class _Limits(h.BrainTestCase):
    """Fixed matching limits, whatever the config.yaml on this machine says."""

    def setUp(self):
        super().setUp()
        for attr, value in (
            ("VOICEPRINT_MATCH_THRESHOLD", 0.65),
            ("VOICEPRINT_MARGIN", 0.08),
            ("VOICEPRINT_MIN_SECONDS", 15.0),
        ):
            patcher = mock.patch.object(config, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class VectorTests(unittest.TestCase):
    def test_normalize_scales_to_unit_length(self):
        self.assertEqual(voiceprints.normalize([3, 4]), [0.6, 0.8])
        vec = voiceprints.normalize([0.2, -1.5, 7.0, 0.01])
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in vec)), 1.0)
        self.assertLess(vec[1], 0)  # direction kept

    def test_normalize_rejects_unusable_vectors(self):
        for bad in ([], [0.0, 0.0], [1.0, float("nan")], [float("inf"), 1.0]):
            with self.subTest(vector=bad):
                with self.assertRaises(ValueError):
                    voiceprints.normalize(bad)

    def test_cosine_similarity(self):
        self.assertAlmostEqual(voiceprints.cosine_similarity([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(voiceprints.cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(voiceprints.cosine_similarity([1, 0], [-1, 0]), -1.0)
        self.assertAlmostEqual(voiceprints.cosine_similarity([1, 1], [1, 0]), math.sqrt(0.5))

    def test_cosine_similarity_ignores_length(self):
        self.assertAlmostEqual(
            voiceprints.cosine_similarity([1, 2, 3], [4, 5, 6]),
            voiceprints.cosine_similarity([10, 20, 30], [0.4, 0.5, 0.6]),
        )

    def test_cosine_similarity_of_different_sizes_raises(self):
        with self.assertRaises(ValueError):
            voiceprints.cosine_similarity([1, 0], [1, 0, 0])

    def test_speaker_durations(self):
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5},
            {"speaker": "SPEAKER_01", "start": 2.5, "end": 4.0},
            {"speaker": "SPEAKER_00", "start": 4.0, "end": 10.0},
            {"speaker": "SPEAKER_01", "start": 12.0, "end": 11.0},  # backwards: counts as nothing
        ]
        self.assertEqual(voiceprints.speaker_durations(turns), {"SPEAKER_00": 8.5, "SPEAKER_01": 1.5})
        self.assertEqual(voiceprints.speaker_durations([]), {})


class RecordingEmbeddingsTests(h.BrainTestCase):
    def test_save_and_load(self):
        turns = [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 20.126},
            {"speaker": "SPEAKER_00", "start": 30.0, "end": 40.0},
            {"speaker": "SPEAKER_01", "start": 20.0, "end": 30.0},
        ]
        path = voiceprints.save_recording_embeddings(
            CONV, turns, {"SPEAKER_00": [3.0, 4.0], "SPEAKER_01": [0.0, 2.0]}
        )
        self.assertEqual(path, config.EMBEDDINGS_DIR / f"{CONV}.json")
        self.assertEqual(
            voiceprints.load_recording_embeddings(CONV),
            {
                "SPEAKER_00": {"duration_s": 30.13, "vector": [0.6, 0.8]},
                "SPEAKER_01": {"duration_s": 10.0, "vector": [0.0, 1.0]},
            },
        )

    def test_a_cluster_with_no_turns_has_no_duration(self):
        voiceprints.save_recording_embeddings(CONV, [], {"SPEAKER_00": [1.0, 0.0]})
        self.assertEqual(voiceprints.load_recording_embeddings(CONV)["SPEAKER_00"]["duration_s"], 0.0)

    def test_saving_again_replaces_the_file(self):
        save_embeddings(CONV, {"SPEAKER_00": (20, [1, 0]), "SPEAKER_01": (20, [0, 1])})
        save_embeddings(CONV, {"SPEAKER_00": (30, [0, 1])})
        self.assertEqual(
            voiceprints.load_recording_embeddings(CONV),
            {"SPEAKER_00": {"duration_s": 30.0, "vector": [0.0, 1.0]}},
        )
        self.assertEqual([p.name for p in config.EMBEDDINGS_DIR.iterdir()], [f"{CONV}.json"])

    def test_load_when_nothing_was_saved(self):
        self.assertIsNone(voiceprints.load_recording_embeddings(CONV))

    def test_a_bad_vector_is_refused_and_nothing_is_written(self):
        with self.assertRaises(ValueError):
            voiceprints.save_recording_embeddings(CONV, [], {"SPEAKER_00": [0.0, 0.0]})
        self.assertEqual(list(config.EMBEDDINGS_DIR.iterdir()), [])

    def test_load_of_a_file_that_is_not_embeddings_raises(self):
        (config.EMBEDDINGS_DIR / f"{CONV}.json").write_text('{"voices": {}}', encoding="utf-8")
        with self.assertRaises(ValueError):
            voiceprints.load_recording_embeddings(CONV)
        (config.EMBEDDINGS_DIR / f"{CONV}.json").write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(ValueError):
            voiceprints.load_recording_embeddings(CONV)

    def test_an_id_cannot_leave_the_embeddings_folder(self):
        (self.root / "outside.json").write_text('{"speakers": {}}', encoding="utf-8")
        for bad in ("../outside", "sub/outside", "..", ".", "", str(self.root / "outside")):
            with self.subTest(conv_id=bad):
                with self.assertRaises(ValueError):
                    voiceprints.load_recording_embeddings(bad)
                with self.assertRaises(ValueError):
                    voiceprints.save_recording_embeddings(bad, [], {"SPEAKER_00": [1.0]})
                with self.assertRaises(ValueError):
                    voiceprints.delete_recording_embeddings(bad)
        self.assertTrue((self.root / "outside.json").exists())

    def test_delete(self):
        save_embeddings(CONV, {"SPEAKER_00": (20, [1, 0])})
        self.assertTrue(voiceprints.delete_recording_embeddings(CONV))
        self.assertIsNone(voiceprints.load_recording_embeddings(CONV))
        self.assertFalse(voiceprints.delete_recording_embeddings(CONV))


class EnrollTests(h.BrainTestCase):
    def voices(self) -> dict:
        return voiceprints.load_store()["voices"]

    def test_store_starts_empty_and_is_not_created_by_reading(self):
        self.assertEqual(voiceprints.load_store(), {"voices": {}})
        self.assertEqual(voiceprints.list_voices(), [])
        self.assertFalse(config.VOICEPRINTS_PATH.exists())

    def test_first_sample(self):
        summary = voiceprints.enroll(ADA, [3.0, 4.0, 0.0], source=CONV, speaker="SPEAKER_00")
        self.assertEqual(
            summary, {"name": ADA, "samples": 1, "dim": 3, "replaced": False, "moved_from": []}
        )
        voice = self.voices()[ADA]
        self.assertEqual(voice["centroid"], [0.6, 0.8, 0.0])
        (sample,) = voice["samples"]
        self.assertEqual((sample["source"], sample["speaker"], sample["vector"]), (CONV, "SPEAKER_00", [0.6, 0.8, 0.0]))
        self.assertRegex(sample["added_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")

    def test_the_store_is_private_to_the_user(self):
        voiceprints.enroll(ADA, [1.0, 0.0], source=CONV, speaker="SPEAKER_00")
        self.assertEqual(stat.S_IMODE(config.VOICEPRINTS_PATH.stat().st_mode), 0o600)
        self.assertEqual([p.name for p in self.root.glob(".voiceprints*")], [])  # no temp file left

    def test_centroid_is_the_unit_mean_of_the_samples(self):
        voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=CONV, speaker="SPEAKER_00")
        summary = voiceprints.enroll(ADA, [0.0, 5.0, 0.0], source=OTHER, speaker="SPEAKER_01")
        self.assertEqual((summary["samples"], summary["replaced"]), (2, False))
        centroid = self.voices()[ADA]["centroid"]
        for got, want in zip(centroid, [math.sqrt(0.5), math.sqrt(0.5), 0.0]):
            self.assertAlmostEqual(got, want)

        voiceprints.enroll(ADA, [0.0, 0.0, 2.0], source="2026-03-03_0900_third", speaker="SPEAKER_00")
        centroid = self.voices()[ADA]["centroid"]
        for got in centroid:
            self.assertAlmostEqual(got, math.sqrt(1 / 3))

    def test_the_same_cluster_again_replaces_its_sample(self):
        voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=CONV, speaker="SPEAKER_00")
        voiceprints.enroll(ADA, [0.0, 1.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        summary = voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        self.assertEqual((summary["samples"], summary["replaced"]), (2, True))
        self.assertEqual(self.voices()[ADA]["centroid"], [1.0, 0.0, 0.0])

    def test_another_cluster_of_the_same_recording_is_a_separate_sample(self):
        voiceprints.enroll(ADA, [1.0, 0.0], source=CONV, speaker="SPEAKER_00")
        summary = voiceprints.enroll(ADA, [1.0, 0.1], source=CONV, speaker="SPEAKER_02")
        self.assertEqual((summary["samples"], summary["replaced"]), (2, False))

    def test_samples_without_an_origin_are_never_merged(self):
        voiceprints.enroll(ADA, [1.0, 0.0])
        summary = voiceprints.enroll(ADA, [1.0, 0.0])
        self.assertEqual((summary["samples"], summary["replaced"]), (2, False))

    def test_a_name_differing_only_in_case_is_the_same_voice(self):
        voiceprints.enroll(ADA, [1.0, 0.0], source=CONV, speaker="SPEAKER_00")
        summary = voiceprints.enroll("  ada LOVELACE ", [0.0, 1.0], source=OTHER, speaker="SPEAKER_00")
        self.assertEqual((summary["name"], summary["samples"]), (ADA, 2))
        self.assertEqual(list(self.voices()), [ADA])

    def test_reenrolling_a_cluster_under_a_new_name_moves_its_sample(self):
        voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=CONV, speaker="SPEAKER_00")
        voiceprints.enroll(ADA, [0.0, 1.0, 0.0], source=OTHER, speaker="SPEAKER_00")

        summary = voiceprints.enroll(GRACE, [0.0, 1.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        self.assertEqual(summary, {"name": GRACE, "samples": 1, "dim": 3, "replaced": False, "moved_from": [ADA]})
        voices = self.voices()
        self.assertEqual([s["source"] for s in voices[ADA]["samples"]], [CONV])
        self.assertEqual(voices[ADA]["centroid"], [1.0, 0.0, 0.0])  # recomputed without the sample
        self.assertEqual(voices[GRACE]["centroid"], [0.0, 1.0, 0.0])

        # Taking a voice's last sample removes the voice.
        summary = voiceprints.enroll(GRACE, [1.0, 0.0, 0.0], source=CONV, speaker="SPEAKER_00")
        self.assertEqual((summary["samples"], summary["moved_from"]), (2, [ADA]))
        self.assertEqual(list(self.voices()), [GRACE])

    def test_a_blank_name_or_a_bad_vector_is_refused(self):
        for name, vector in (("", [1.0, 0.0]), ("   ", [1.0, 0.0]), (None, [1.0, 0.0]), (ADA, [0.0, 0.0]), (ADA, [])):
            with self.subTest(name=name, vector=vector):
                with self.assertRaises(ValueError):
                    voiceprints.enroll(name, vector, source=CONV, speaker="SPEAKER_00")
        self.assertFalse(config.VOICEPRINTS_PATH.exists())

    def test_a_vector_of_another_size_is_refused(self):
        voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=CONV, speaker="SPEAKER_00")
        before = config.VOICEPRINTS_PATH.read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            voiceprints.enroll(GRACE, [1.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        self.assertEqual(config.VOICEPRINTS_PATH.read_text(encoding="utf-8"), before)

    def test_a_corrupt_store_raises(self):
        for text in ("{not json", "[]", '{"voices": []}', '{"people": {}}'):
            with self.subTest(text=text):
                config.VOICEPRINTS_PATH.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    voiceprints.load_store()
                with self.assertRaises(ValueError):
                    voiceprints.enroll(ADA, [1.0, 0.0])
                self.assertEqual(config.VOICEPRINTS_PATH.read_text(encoding="utf-8"), text)

    def test_list_and_remove(self):
        voiceprints.enroll("grace hopper", [0.0, 1.0], source=CONV, speaker="SPEAKER_01")
        voiceprints.enroll(ADA, [1.0, 0.0], source=CONV, speaker="SPEAKER_00")
        voiceprints.enroll(ADA, [1.0, 0.1], source=OTHER, speaker="SPEAKER_00")
        self.assertEqual(
            voiceprints.list_voices(),
            [{"name": ADA, "samples": 2, "dim": 2}, {"name": "grace hopper", "samples": 1, "dim": 2}],
        )
        self.assertTrue(voiceprints.remove_voice("ADA lovelace"))
        self.assertFalse(voiceprints.remove_voice(ADA))
        self.assertFalse(voiceprints.remove_voice(""))
        self.assertEqual([v["name"] for v in voiceprints.list_voices()], ["grace hopper"])

    def test_enroll_from_recording(self):
        save_embeddings(CONV, {"SPEAKER_00": (42.5, [0.0, 2.0]), "SPEAKER_01": (3.0, [1.0, 0.0])})
        summary = voiceprints.enroll_from_recording(CONV, "SPEAKER_00", ADA)
        self.assertEqual(
            summary,
            {"name": ADA, "samples": 1, "dim": 2, "replaced": False, "moved_from": [], "duration_s": 42.5},
        )
        (sample,) = self.voices()[ADA]["samples"]
        self.assertEqual((sample["source"], sample["speaker"], sample["vector"]), (CONV, "SPEAKER_00", [0.0, 1.0]))

    def test_enroll_from_recording_errors(self):
        with self.assertRaises(FileNotFoundError):
            voiceprints.enroll_from_recording(CONV, "SPEAKER_00", ADA)
        save_embeddings(CONV, {"SPEAKER_00": (42.5, [0.0, 2.0])})
        with self.assertRaises(KeyError) as caught:
            voiceprints.enroll_from_recording(CONV, "SPEAKER_05", ADA)
        self.assertIn("SPEAKER_00 (42s)", str(caught.exception))  # says which speakers it does have
        self.assertFalse(config.VOICEPRINTS_PATH.exists())


class MatchSpeakersTests(_Limits):
    def setUp(self):
        super().setUp()
        voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        voiceprints.enroll(GRACE, [0.0, 1.0, 0.0], source=OTHER, speaker="SPEAKER_01")

    def test_each_cluster_takes_the_voice_it_sounds_like(self):
        matches = voiceprints.match_speakers(
            {"SPEAKER_00": 60.0, "SPEAKER_01": 45.5, "SPEAKER_02": 30.0},
            {
                "SPEAKER_00": [0.1, 0.9, 0.05],
                "SPEAKER_01": [9.5, 0.5, 1.0],  # not unit length: only direction matters
                "SPEAKER_02": [0.0, 0.1, 1.0],  # nobody enrolled sounds like this
            },
        )
        self.assertEqual(set(matches), {"SPEAKER_00", "SPEAKER_01"})
        self.assertEqual(matches["SPEAKER_00"]["name"], GRACE)
        self.assertEqual(matches["SPEAKER_01"], {"name": ADA, "score": mock.ANY, "duration_s": 45.5})
        self.assertAlmostEqual(matches["SPEAKER_01"]["score"], voiceprints.cosine_similarity([9.5, 0.5, 1.0], [1, 0, 0]))
        self.assertGreater(matches["SPEAKER_01"]["score"], 0.99)

    def test_no_voices_enrolled(self):
        voiceprints.remove_voice(ADA)
        voiceprints.remove_voice(GRACE)
        self.assertEqual(voiceprints.match_speakers({"SPEAKER_00": 60.0}, {"SPEAKER_00": [1.0, 0.0, 0.0]}), {})

    def test_threshold(self):
        durations, embeddings = {"SPEAKER_00": 60.0}, {"SPEAKER_00": [0.6, 0.0, 0.8]}  # 0.60 like Ada
        self.assertEqual(voiceprints.match_speakers(durations, embeddings), {})
        self.assertEqual(voiceprints.match_speakers(durations, embeddings, threshold=0.61), {})
        matches = voiceprints.match_speakers(durations, embeddings, threshold=0.59)
        self.assertEqual(matches["SPEAKER_00"]["name"], ADA)

    def test_threshold_comes_from_config(self):
        durations, embeddings = {"SPEAKER_00": 60.0}, {"SPEAKER_00": [0.6, 0.0, 0.8]}
        with mock.patch.object(config, "VOICEPRINT_MATCH_THRESHOLD", 0.5):
            self.assertEqual(set(voiceprints.match_speakers(durations, embeddings)), {"SPEAKER_00"})

    def test_two_voices_too_close_to_call_is_no_match(self):
        voiceprints.remove_voice(GRACE)
        voiceprints.enroll(GRACE, [0.97, 0.243, 0.0], source=OTHER, speaker="SPEAKER_01")  # nearly Ada's
        durations, embeddings = {"SPEAKER_00": 60.0}, {"SPEAKER_00": [1.0, 0.12, 0.0]}
        self.assertEqual(voiceprints.match_speakers(durations, embeddings), {})
        matches = voiceprints.match_speakers(durations, embeddings, margin=0.0)
        self.assertEqual(matches["SPEAKER_00"]["name"], ADA)

    def test_margin_does_not_apply_with_one_voice(self):
        voiceprints.remove_voice(GRACE)
        matches = voiceprints.match_speakers({"SPEAKER_00": 60.0}, {"SPEAKER_00": [1.0, 0.12, 0.0]}, margin=0.9)
        self.assertEqual(matches["SPEAKER_00"]["name"], ADA)

    def test_short_clusters_are_not_matched(self):
        embeddings = {"SPEAKER_00": [1.0, 0.0, 0.0], "SPEAKER_01": [0.0, 1.0, 0.0]}
        matches = voiceprints.match_speakers({"SPEAKER_00": 14.9, "SPEAKER_01": 15.0}, embeddings)
        self.assertEqual(set(matches), {"SPEAKER_01"})
        matches = voiceprints.match_speakers({"SPEAKER_00": 14.9, "SPEAKER_01": 15.0}, embeddings, min_seconds=5)
        self.assertEqual(set(matches), {"SPEAKER_00", "SPEAKER_01"})
        # No duration known counts as none.
        self.assertEqual(voiceprints.match_speakers({}, embeddings), {})

    def test_one_voice_names_only_its_best_cluster(self):
        matches = voiceprints.match_speakers(
            {"SPEAKER_00": 60.0, "SPEAKER_01": 600.0, "SPEAKER_02": 60.0},
            {
                "SPEAKER_00": [1.0, 0.0, 0.0],     # 1.00 like Ada
                "SPEAKER_01": [0.9, 0.1, 0.42],    # 0.90 like Ada, and the longest
                "SPEAKER_02": [0.0, 1.0, 0.0],     # Grace
            },
        )
        self.assertEqual({label: m["name"] for label, m in matches.items()},
                         {"SPEAKER_00": ADA, "SPEAKER_02": GRACE})
        # The loser stays anonymous: it is not handed its second choice.
        self.assertNotIn("SPEAKER_01", matches)

    def test_the_loser_of_a_voice_does_not_take_its_second_choice(self):
        matches = voiceprints.match_speakers(
            {"SPEAKER_00": 60.0, "SPEAKER_01": 60.0},
            {"SPEAKER_00": [1.0, 0.0, 0.0], "SPEAKER_01": [0.8, 0.6, 0.0]},  # 0.80 Ada, 0.60 Grace
            threshold=0.5,
        )
        self.assertEqual({label: m["name"] for label, m in matches.items()}, {"SPEAKER_00": ADA})

    def test_an_unusable_cluster_vector_is_skipped(self):
        matches = voiceprints.match_speakers(
            {"SPEAKER_00": 60.0, "SPEAKER_01": 60.0, "SPEAKER_02": 60.0},
            {"SPEAKER_00": [0.0, 0.0, 0.0], "SPEAKER_01": None, "SPEAKER_02": [1.0, 0.0, 0.0]},
        )
        self.assertEqual(set(matches), {"SPEAKER_02"})

    def test_a_cluster_from_another_model_raises(self):
        with self.assertRaises(ValueError):
            voiceprints.match_speakers({"SPEAKER_00": 60.0}, {"SPEAKER_00": [1.0, 0.0]})


class MergeParticipantsTests(unittest.TestCase):
    def test_new_names_are_appended_in_order(self):
        self.assertEqual(speakers.merge_participants([ADA], [GRACE, "Alan Turing"]), [ADA, GRACE, "Alan Turing"])

    def test_names_already_there_are_not_repeated(self):
        self.assertEqual(
            speakers.merge_participants(["ada lovelace"], [" Ada Lovelace ", GRACE, "GRACE HOPPER"]),
            ["ada lovelace", GRACE],
        )

    def test_blank_names_and_missing_lists(self):
        self.assertEqual(speakers.merge_participants(None, ["", "  ", ADA]), [ADA])
        self.assertEqual(speakers.merge_participants([ADA], []), [ADA])

    def test_the_list_passed_in_is_not_changed(self):
        original = [ADA]
        speakers.merge_participants(original, [GRACE])
        self.assertEqual(original, [ADA])

    def test_is_placeholder(self):
        for label in ("SPEAKER_00", "SPEAKER_7", " SPEAKER_123 "):
            self.assertTrue(speakers.is_placeholder(label), label)
        for label in ("SPEAKER_", "SPEAKER_0A", "speaker_00", "Speaker 1", ADA, "", None, "XSPEAKER_00"):
            self.assertFalse(speakers.is_placeholder(label), label)


class RelabelTests(_Limits):
    def relabel(self, path, mapping, **kwargs):
        return speakers.relabel_conversation(path, mapping, **kwargs)

    def test_names_a_cluster(self):
        path = h.write_conversation(CONV, title="Planner budget", transcript=TRANSCRIPT, diarized=True)
        result = self.relabel(path, {"SPEAKER_00": ADA})
        self.assertEqual(
            result,
            {"conversation_id": CONV, "replaced": 2, "participants": [ADA], "enrolled": [], "unmatched": []},
        )
        self.assertEqual(
            body_of(path),
            f"{ADA}: so the planner budget is the real problem\n"
            "SPEAKER_01: right, and nobody owns it\n"
            f"{ADA}: I can take it this week\n",
        )
        self.assertEqual(
            h.frontmatter_of(path),
            {
                "date": "2026-03-01 09:00",
                "participants": [ADA],
                "title": "Planner budget",
                "diarized": True,
                "speakers": {"SPEAKER_00": ADA},
            },
        )

    def test_names_several_clusters_at_once(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        result = self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_01": GRACE})
        self.assertEqual((result["replaced"], result["participants"]), (3, [ADA, GRACE]))
        self.assertNotIn("SPEAKER_", body_of(path))
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": ADA, "SPEAKER_01": GRACE})

    def test_labels_and_names_are_trimmed(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        result = self.relabel(path, {" SPEAKER_00 ": f"  {ADA} "})
        self.assertEqual((result["replaced"], result["participants"]), (2, [ADA]))
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": ADA})

    def test_swapping_two_labels_happens_in_one_pass(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT, participants=[ADA])
        result = self.relabel(path, {"SPEAKER_00": "SPEAKER_01", "SPEAKER_01": "SPEAKER_00"})
        self.assertEqual(
            body_of(path),
            "SPEAKER_01: so the planner budget is the real problem\n"
            "SPEAKER_00: right, and nobody owns it\n"
            "SPEAKER_01: I can take it this week\n",
        )
        self.assertEqual(result["replaced"], 3)
        self.assertEqual(result["participants"], [ADA])  # a placeholder is not a participant

    def test_swapping_two_names(self):
        path = h.write_conversation(
            CONV,
            participants=[ADA, GRACE],
            speakers={"SPEAKER_00": ADA, "SPEAKER_01": GRACE},
            transcript=f"{ADA}: first\n{GRACE}: second\n{ADA}: third\n",
        )
        result = self.relabel(path, {ADA: GRACE, GRACE: ADA})
        self.assertEqual(body_of(path), f"{GRACE}: first\n{ADA}: second\n{GRACE}: third\n")
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": GRACE, "SPEAKER_01": ADA})
        self.assertEqual((result["replaced"], result["participants"], result["unmatched"]), (3, [ADA, GRACE], []))

    def test_a_rename_does_not_chain_into_another(self):
        path = h.write_conversation(
            CONV,
            participants=[ADA],
            speakers={"SPEAKER_01": ADA},
            transcript=f"SPEAKER_00: first\n{ADA}: second\n",
        )
        # SPEAKER_00 is really Ada; the cluster called Ada so far is Grace.
        self.relabel(path, {"SPEAKER_00": ADA, ADA: GRACE})
        self.assertEqual(body_of(path), f"{ADA}: first\n{GRACE}: second\n")
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_01": GRACE, "SPEAKER_00": ADA})

    def test_only_a_label_that_starts_a_line_is_renamed(self):
        path = h.write_conversation(
            CONV,
            transcript=(
                "SPEAKER_00: I heard SPEAKER_00: is what it calls me\n"
                "  SPEAKER_00: an indented turn\n"
                "SPEAKER_00 : a spaced colon\n"
                "SPEAKER_000: somebody else\n"
                "SPEAKER_00 without a colon is prose\n"
                "the SPEAKER_00: is mid-line here\n"
            ),
        )
        result = self.relabel(path, {"SPEAKER_00": ADA})
        self.assertEqual(
            body_of(path),
            f"{ADA}: I heard SPEAKER_00: is what it calls me\n"
            f"  {ADA}: an indented turn\n"
            f"{ADA} : a spaced colon\n"
            "SPEAKER_000: somebody else\n"
            "SPEAKER_00 without a colon is prose\n"
            "the SPEAKER_00: is mid-line here\n",
        )
        self.assertEqual(result["replaced"], 3)

    def test_a_label_that_is_the_start_of_another_label(self):
        path = h.write_conversation(CONV, transcript="SPEAKER_1: one\nSPEAKER_10: ten\nSPEAKER_1: one again\n")
        self.relabel(path, {"SPEAKER_1": ADA, "SPEAKER_10": GRACE})
        self.assertEqual(body_of(path), f"{ADA}: one\n{GRACE}: ten\n{ADA}: one again\n")

    def test_a_name_with_regex_characters(self):
        path = h.write_conversation(CONV, speakers={"SPEAKER_00": "A. (Ada)"}, transcript="A. (Ada): hi\nAx (Ada): no\n")
        result = self.relabel(path, {"A. (Ada)": ADA})
        self.assertEqual(body_of(path), f"{ADA}: hi\nAx (Ada): no\n")
        self.assertEqual(result["replaced"], 1)

    def test_the_summary_is_left_alone(self):
        summary = (
            "## TL;DR\nSPEAKER_00 offered to own the planner budget.\n\n"
            "## Decisions\nSPEAKER_00: owns the budget\n- SPEAKER_01 reviews it"
        )
        path = h.write_conversation(CONV, title="Planner budget", summary=summary, transcript=TRANSCRIPT)
        head_before, _, _ = body_of(path).partition(speakers.RAW_MARK)

        result = self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_01": GRACE})
        head_after, mark, raw = body_of(path).partition(speakers.RAW_MARK)
        self.assertEqual(head_after, head_before)
        self.assertIn("SPEAKER_00: owns the budget", head_after)
        self.assertEqual(mark, speakers.RAW_MARK)
        self.assertEqual(
            raw,
            f"\n{ADA}: so the planner budget is the real problem\n"
            f"{GRACE}: right, and nobody owns it\n"
            f"{ADA}: I can take it this week\n",
        )
        self.assertEqual(result["replaced"], 3)  # the summary's "SPEAKER_00:" line is not counted
        self.assertTrue(h.frontmatter_of(path)["distilled"])

    def test_a_named_cluster_leaves_participants_as_a_name_only(self):
        path = h.write_conversation(
            CONV, participants=["SPEAKER_00", "SPEAKER_01", GRACE], transcript=TRANSCRIPT
        )
        result = self.relabel(path, {"SPEAKER_00": ADA})
        # SPEAKER_01 is still anonymous, so it stays.
        self.assertEqual(result["participants"], ["SPEAKER_01", GRACE, ADA])
        self.assertEqual(h.frontmatter_of(path)["participants"], ["SPEAKER_01", GRACE, ADA])

        result = self.relabel(path, {"SPEAKER_01": GRACE})
        self.assertEqual(result["participants"], [GRACE, ADA])
        self.assertEqual(h.frontmatter_of(path)["participants"], [GRACE, ADA])

    def test_a_placeholder_left_by_an_earlier_naming_goes_too(self):
        path = h.write_conversation(
            CONV,
            participants=["SPEAKER_00", ADA, "SPEAKER_01"],
            speakers={"SPEAKER_00": ADA},
            transcript=f"{ADA}: first\nSPEAKER_01: second\n",
        )
        result = self.relabel(path, {"SPEAKER_01": GRACE})
        self.assertEqual(result["participants"], [ADA, GRACE])

    def test_a_participant_already_listed_is_not_repeated(self):
        path = h.write_conversation(CONV, participants=["ada lovelace"], transcript=TRANSCRIPT)
        result = self.relabel(path, {"SPEAKER_00": ADA})
        self.assertEqual(result["participants"], ["ada lovelace"])

    def test_correcting_a_name_by_the_name_in_the_transcript(self):
        path = h.write_conversation(
            CONV,
            participants=["SPEAKER_00", ADA],
            speakers={"SPEAKER_00": ADA},
            transcript=f"{ADA}: first\nSPEAKER_01: second\n{ADA}: third\n",
        )
        result = self.relabel(path, {ADA: GRACE})
        self.assertEqual(body_of(path), f"{GRACE}: first\nSPEAKER_01: second\n{GRACE}: third\n")
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": GRACE})
        self.assertEqual(result["replaced"], 2)
        self.assertEqual(result["unmatched"], [])
        # The placeholder goes; the corrected name stays (that person may have been there).
        self.assertEqual(result["participants"], [ADA, GRACE])

    def test_correcting_a_name_by_its_cluster(self):
        path = h.write_conversation(
            CONV,
            participants=[ADA],
            speakers={"SPEAKER_00": ADA},
            transcript=f"{ADA}: first\nSPEAKER_01: second\n{ADA}: third\n",
        )
        result = self.relabel(path, {"SPEAKER_00": GRACE})
        self.assertEqual(body_of(path), f"{GRACE}: first\nSPEAKER_01: second\n{GRACE}: third\n")
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": GRACE})
        self.assertEqual((result["replaced"], result["unmatched"]), (2, []))

    def test_correcting_by_cluster_when_two_clusters_share_the_name(self):
        path = h.write_conversation(
            CONV,
            participants=[ADA],
            speakers={"SPEAKER_00": ADA, "SPEAKER_01": ADA},
            transcript=f"{ADA}: first\n{ADA}: second\n",
        )
        before = body_of(path)
        result = self.relabel(path, {"SPEAKER_00": GRACE})
        # Whose lines are whose can't be told any more: the lines stay, the record changes.
        self.assertEqual(body_of(path), before)
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": GRACE, "SPEAKER_01": ADA})
        self.assertEqual((result["replaced"], result["unmatched"]), (0, []))
        self.assertEqual(result["participants"], [ADA, GRACE])

    def test_a_label_not_in_the_transcript_is_reported_and_not_recorded(self):
        path = h.write_conversation(CONV, participants=["SPEAKER_00"], transcript=TRANSCRIPT)
        result = self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_07": "Barbara Liskov", "Nobody": "Alan Turing"})
        self.assertEqual(
            result,
            {
                "conversation_id": CONV,
                "replaced": 2,
                "participants": [ADA],
                "enrolled": [],
                "unmatched": ["SPEAKER_07", "Nobody"],
            },
        )
        fm = h.frontmatter_of(path)
        self.assertEqual(fm["speakers"], {"SPEAKER_00": ADA})
        self.assertEqual(fm["participants"], [ADA])
        self.assertTrue(body_of(path).startswith(f"{ADA}: so the planner"))
        self.assertIn("SPEAKER_07", self.brain.output.getvalue())  # and the log says so

    def test_when_no_label_is_in_the_transcript_nothing_is_written(self):
        path = h.write_conversation(CONV, participants=[GRACE], transcript=TRANSCRIPT)
        before = path.read_bytes()
        result = self.relabel(path, {"SPEAKER_07": ADA, "SPEAKER_08": "Alan Turing"})
        self.assertEqual(
            result,
            {
                "conversation_id": CONV,
                "replaced": 0,
                "participants": [GRACE],
                "enrolled": [],
                "unmatched": ["SPEAKER_07", "SPEAKER_08"],
            },
        )
        self.assertEqual(path.read_bytes(), before)
        self.assertNotIn(config.LANCE_TABLE, index._connect().table_names())  # nor re-indexed

    def test_a_label_only_in_the_summary_is_unmatched(self):
        path = h.write_conversation(CONV, summary="SPEAKER_05: is quoted here", transcript=TRANSCRIPT)
        before = path.read_bytes()
        self.assertEqual(self.relabel(path, {"SPEAKER_05": ADA})["unmatched"], ["SPEAKER_05"])
        self.assertEqual(path.read_bytes(), before)

    def test_a_label_the_frontmatter_knows_is_not_unmatched(self):
        # Recorded as Ada in the frontmatter, though no line reads "Ada:" (or "SPEAKER_00:").
        path = h.write_conversation(
            CONV, participants=[ADA], speakers={"SPEAKER_00": ADA}, transcript="SPEAKER_01: only me here\n"
        )
        for label in (ADA, "SPEAKER_00"):
            with self.subTest(label=label):
                result = self.relabel(path, {label: GRACE})
                self.assertEqual((result["replaced"], result["unmatched"]), (0, []))
                self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": GRACE})
                self.assertEqual(result["participants"], [ADA, GRACE])
                h.write_conversation(
                    CONV, participants=[ADA], speakers={"SPEAKER_00": ADA}, transcript="SPEAKER_01: only me here\n"
                )

    def test_a_mapping_that_changes_nothing(self):
        path = h.write_conversation(CONV, participants=[GRACE], transcript=TRANSCRIPT)
        before = path.read_bytes()
        for mapping in ({}, None, {"": ADA}, {"SPEAKER_00": ""}, {"SPEAKER_00": "  "}, {"SPEAKER_00": "SPEAKER_00"}):
            with self.subTest(mapping=mapping):
                self.assertEqual(
                    self.relabel(path, mapping),
                    {"conversation_id": CONV, "replaced": 0, "participants": [GRACE], "enrolled": [], "unmatched": []},
                )
                self.assertEqual(path.read_bytes(), before)

    def test_the_file_keeps_its_permissions_and_no_temp_file_is_left(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        path.chmod(0o640)
        self.relabel(path, {"SPEAKER_00": ADA})
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
        self.assertEqual([p.name for p in config.CONVERSATIONS_DIR.iterdir()], [f"{CONV}.md"])

    def test_the_index_is_refreshed(self):
        path = h.write_conversation(CONV, title="Planner budget", transcript=TRANSCRIPT)
        index.index_file(path)
        self.assertEqual(index.search("planner budget", 3, participant="lovelace"), [])
        self.relabel(path, {"SPEAKER_00": ADA})
        (hit,) = index.search("planner budget", 3, participant="lovelace")
        self.assertEqual(hit["participants"], ADA)
        self.assertIn(f"{ADA}: so the planner budget", hit["text"])

    def test_it_logs_to_stderr_and_never_to_stdout(self):
        # Over stdio the MCP server's stdout is the protocol stream.
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_09": GRACE}, source_note="mcp")
            self.relabel(path, {"SPEAKER_09": GRACE})
        self.assertEqual(stdout.getvalue(), "")
        log = self.brain.output.getvalue()
        self.assertIn(f"[speakers] {CONV}: SPEAKER_00 -> {ADA} (mcp); 2 line(s) relabelled", log)
        self.assertIn("nothing changed", log)

    # -- enrolling voiceprints while naming

    def test_enroll_saves_the_voice_of_each_named_cluster_with_enough_speech(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0]), "SPEAKER_01": (14.0, [0.0, 1.0, 0.0])})
        result = self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_01": GRACE}, enroll=True)
        self.assertEqual(result["enrolled"], [ADA])  # Grace spoke for under the minimum
        self.assertEqual(result["participants"], [ADA, GRACE])
        voices = voiceprints.load_store()["voices"]
        self.assertEqual(list(voices), [ADA])
        (sample,) = voices[ADA]["samples"]
        self.assertEqual((sample["source"], sample["speaker"], sample["vector"]), (CONV, "SPEAKER_00", [1.0, 0.0, 0.0]))

    def test_without_enroll_no_voice_is_saved(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})
        self.assertEqual(self.relabel(path, {"SPEAKER_00": ADA})["enrolled"], [])
        self.assertFalse(config.VOICEPRINTS_PATH.exists())

    def test_enroll_without_saved_embeddings_still_renames(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        result = self.relabel(path, {"SPEAKER_00": ADA}, enroll=True)
        self.assertEqual((result["replaced"], result["enrolled"]), (2, []))
        self.assertFalse(config.VOICEPRINTS_PATH.exists())

    def test_an_unmatched_label_is_not_enrolled(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0]), "SPEAKER_07": (90.0, [0.0, 1.0, 0.0])})
        result = self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_07": GRACE}, enroll=True)
        self.assertEqual((result["enrolled"], result["unmatched"]), ([ADA], ["SPEAKER_07"]))
        self.assertEqual(list(voiceprints.load_store()["voices"]), [ADA])

        result = self.relabel(path, {"SPEAKER_07": GRACE}, enroll=True)
        self.assertEqual((result["enrolled"], result["unmatched"]), ([], ["SPEAKER_07"]))
        self.assertEqual(list(voiceprints.load_store()["voices"]), [ADA])

    def test_two_clusters_named_as_one_person_enroll_her_once(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0]), "SPEAKER_01": (60.0, [0.9, 0.1, 0.0])})
        result = self.relabel(path, {"SPEAKER_00": ADA, "SPEAKER_01": ADA}, enroll=True)
        self.assertEqual(result["enrolled"], [ADA])
        self.assertEqual(result["participants"], [ADA])
        self.assertEqual(len(voiceprints.load_store()["voices"][ADA]["samples"]), 2)

    def test_correcting_a_name_moves_the_enrolled_voice(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})
        self.relabel(path, {"SPEAKER_00": ADA}, enroll=True)
        result = self.relabel(path, {ADA: GRACE}, enroll=True)
        self.assertEqual(result["enrolled"], [GRACE])
        voices = voiceprints.load_store()["voices"]
        self.assertEqual(list(voices), [GRACE])  # the sample left Ada, who had no other
        self.assertEqual(len(voices[GRACE]["samples"]), 1)

    def test_if_enrolling_fails_the_transcript_is_untouched(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        voiceprints.enroll("Alan Turing", [1.0, 0.0, 0.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})  # another model's size
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            self.relabel(path, {"SPEAKER_00": ADA}, enroll=True)
        self.assertEqual(path.read_bytes(), before)


class ApplyVoiceprintsTests(_Limits):
    def setUp(self):
        super().setUp()
        voiceprints.enroll(ADA, [1.0, 0.0, 0.0], source=OTHER, speaker="SPEAKER_00")
        voiceprints.enroll(GRACE, [0.0, 1.0, 0.0], source=OTHER, speaker="SPEAKER_01")

    def apply(self, path):
        return speakers.apply_voiceprints_to_conversation(path)

    def test_names_the_cluster_that_matches_an_enrolled_voice(self):
        path = h.write_conversation(CONV, title="Planner budget", transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [0.95, 0.05, 0.1]), "SPEAKER_01": (60.0, [0.1, 0.1, 1.0])})
        result = self.apply(path)
        self.assertEqual(
            result,
            {
                "conversation_id": CONV,
                "replaced": 2,
                "participants": [ADA],
                "enrolled": [],
                "unmatched": [],
                "matched": {"SPEAKER_00": {"name": ADA, "score": mock.ANY, "duration_s": 60.0}},
            },
        )
        self.assertGreater(result["matched"]["SPEAKER_00"]["score"], 0.99)
        self.assertEqual(
            body_of(path),
            f"{ADA}: so the planner budget is the real problem\n"
            "SPEAKER_01: right, and nobody owns it\n"
            f"{ADA}: I can take it this week\n",
        )
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": ADA})
        # A voice match names a speaker; it does not add a sample to the voiceprint.
        self.assertEqual(len(voiceprints.load_store()["voices"][ADA]["samples"]), 1)

    def test_names_every_matching_cluster(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [0.0, 1.0, 0.0]), "SPEAKER_01": (60.0, [1.0, 0.0, 0.0])})
        result = self.apply(path)
        self.assertEqual({label: m["name"] for label, m in result["matched"].items()},
                         {"SPEAKER_00": GRACE, "SPEAKER_01": ADA})
        self.assertEqual(result["replaced"], 3)
        self.assertEqual(sorted(result["participants"]), [ADA, GRACE])

    def test_running_it_again_changes_nothing(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})
        self.apply(path)
        before = path.read_bytes()
        result = self.apply(path)
        self.assertEqual(result["matched"], {})
        self.assertEqual(result["skipped"], "no unnamed speaker matches an enrolled voice")
        self.assertEqual(path.read_bytes(), before)

    def test_no_saved_embeddings(self):
        path = h.write_conversation(CONV, participants=[GRACE], transcript=TRANSCRIPT)
        before = path.read_bytes()
        self.assertEqual(
            self.apply(path),
            {
                "conversation_id": CONV,
                "replaced": 0,
                "participants": [GRACE],
                "enrolled": [],
                "unmatched": [],
                "matched": {},
                "skipped": "no saved voice embeddings for this recording",
            },
        )
        self.assertEqual(path.read_bytes(), before)

    def test_no_voice_matches(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [0.0, 0.0, 1.0]), "SPEAKER_01": (5.0, [1.0, 0.0, 0.0])})
        before = path.read_bytes()
        result = self.apply(path)
        self.assertEqual((result["matched"], result["replaced"]), ({}, 0))
        self.assertEqual(result["skipped"], "no unnamed speaker matches an enrolled voice")
        self.assertEqual(path.read_bytes(), before)

    def test_nobody_enrolled(self):
        voiceprints.remove_voice(ADA)
        voiceprints.remove_voice(GRACE)
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})
        self.assertEqual(self.apply(path)["matched"], {})

    def test_a_cluster_somebody_already_named_is_not_overruled(self):
        path = h.write_conversation(
            CONV,
            participants=["Edsger Dijkstra"],
            speakers={"SPEAKER_00": "Edsger Dijkstra"},
            transcript="Edsger Dijkstra: first\nSPEAKER_01: second\n",
        )
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})  # sounds exactly like Ada
        before = path.read_bytes()
        result = self.apply(path)
        self.assertEqual(result["matched"], {})
        self.assertEqual(path.read_bytes(), before)

    def test_a_named_cluster_keeps_its_voice_from_a_weaker_anonymous_one(self):
        path = h.write_conversation(
            CONV,
            participants=[ADA],
            speakers={"SPEAKER_00": ADA},
            transcript=f"{ADA}: first\nSPEAKER_01: second\n",
        )
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0]), "SPEAKER_01": (60.0, [0.9, 0.1, 0.42])})
        before = path.read_bytes()
        result = self.apply(path)
        self.assertEqual(result["matched"], {})  # SPEAKER_01 would be Ada if SPEAKER_00 didn't compete
        self.assertEqual(path.read_bytes(), before)

    def test_a_cluster_with_no_line_in_the_transcript_is_left_alone(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0]), "SPEAKER_02": (60.0, [0.0, 1.0, 0.0])})
        result = self.apply(path)
        self.assertEqual(set(result["matched"]), {"SPEAKER_00"})
        self.assertEqual(result["participants"], [ADA])
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": ADA})

    def test_only_the_raw_transcript_counts_as_having_the_label(self):
        path = h.write_conversation(
            CONV, summary="SPEAKER_00: is quoted in the summary", transcript="SPEAKER_01: only me here\n"
        )
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})
        before = path.read_bytes()
        self.assertEqual(self.apply(path)["matched"], {})
        self.assertEqual(path.read_bytes(), before)

    def test_the_embeddings_file_is_read_not_changed(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        save_embeddings(CONV, {"SPEAKER_00": (60.0, [1.0, 0.0, 0.0])})
        saved = (config.EMBEDDINGS_DIR / f"{CONV}.json").read_bytes()
        self.apply(path)
        self.assertEqual((config.EMBEDDINGS_DIR / f"{CONV}.json").read_bytes(), saved)
        self.assertEqual(json.loads(saved)["speakers"]["SPEAKER_00"]["duration_s"], 60.0)


if __name__ == "__main__":
    unittest.main()
