"""The search index: chunking, indexing notes and topics, and every search mode and filter."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for _helpers, however this is run

import _helpers as h
import lancedb

from secondbrain import config, index

GRIPPER = "2026-03-01_0900_gripper-calibration"
CONVEYOR = "2026-04-10_1400_conveyor-budget"
STANDUP = "2026-06-20_1000_standup"
THOUGHT = "2026-05-02_0800_thought_motor-safety"


def table_rows() -> list[dict]:
    return index._connect().open_table(config.LANCE_TABLE).to_arrow().to_pylist()


def rows_for(source: str, kind: str | None = None) -> list[dict]:
    return [r for r in table_rows() if r["source"] == source and kind in (None, r["kind"])]


class ChunkTextTests(unittest.TestCase):
    def test_empty_and_whitespace_give_no_chunks(self):
        self.assertEqual(index.chunk_text(""), [])
        self.assertEqual(index.chunk_text("  \n\t\n "), [])

    def test_short_text_is_one_stripped_chunk(self):
        self.assertEqual(index.chunk_text("  one short line \n", size=100, overlap=10), ["one short line"])

    def test_text_of_exactly_size_is_one_chunk(self):
        text = "x" * 100
        self.assertEqual(index.chunk_text(text, size=100, overlap=10), [text])

    def test_bad_size_or_overlap_raises(self):
        for size, overlap in ((0, 0), (-5, 0), (10, -1), (10, 10), (10, 11)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    index.chunk_text("some text", size=size, overlap=overlap)

    def test_chunks_end_at_line_breaks(self):
        lines = [f"SPEAKER_00: line number {i:03d} of the talk" for i in range(40)]
        chunks = index.chunk_text("\n".join(lines), size=200, overlap=40)
        self.assertGreater(len(chunks), 5)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 200)
            # The overlap can start a chunk mid-line, but it never stops mid-line.
            self.assertIn(chunk.splitlines()[-1], lines)

    def test_chunks_end_at_word_breaks_when_there_is_no_line_break(self):
        text = " ".join(f"word{i:04d}" for i in range(200))
        chunks = index.chunk_text(text, size=100, overlap=20)
        self.assertGreater(len(chunks), 10)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 100)
            self.assertRegex(chunk, r"word\d{4}$")

    def test_a_line_break_is_preferred_to_a_nearer_word_break(self):
        text = "a" * 80 + "\n" + "b " * 100
        first = index.chunk_text(text, size=100, overlap=10)[0]
        self.assertEqual(first, "a" * 80)

    def test_unbroken_text_is_cut_at_size_with_overlap(self):
        text = "".join(f"{i:04d}" for i in range(300))  # 1200 chars, nowhere to snap
        chunks = index.chunk_text(text, size=200, overlap=50)
        self.assertEqual(len(chunks[0]), 200)
        for before, after in zip(chunks, chunks[1:]):
            self.assertEqual(after[:50], before[-50:])
        self.assertEqual(chunks[0] + "".join(c[50:] for c in chunks[1:]), text)

    def test_every_word_lands_whole_in_some_chunk(self):
        words = [f"w{i}" for i in range(500)]
        chunks = index.chunk_text(" ".join(words), size=120, overlap=30)
        # The overlap may open a chunk with the tail of a word; the chunk before has it whole.
        seen = {word for chunk in chunks for word in chunk.split()}
        self.assertLessEqual(set(words), seen)

    def test_overlap_close_to_size_still_finishes(self):
        text = " ".join("abcdefghij"[i % 10] * 3 for i in range(60))
        chunks = index.chunk_text(text, size=10, overlap=9)
        self.assertLess(len(chunks), len(text))
        self.assertEqual(chunks[-1], text[-len(chunks[-1]):])

    def test_default_size_comes_from_config(self):
        text = "word " * (config.CHUNK_SIZE // 2)
        for chunk in index.chunk_text(text):
            self.assertLessEqual(len(chunk), config.CHUNK_SIZE)


class IndexFileTests(h.BrainTestCase):
    def test_distilled_conversation_is_indexed_as_summary_and_transcript(self):
        path = h.write_conversation(
            GRIPPER,
            title="Gripper calibration drift",
            participants=["Ada Lovelace", "Grace Hopper"],
            topics=["gripper-calibration", "cold-start"],
            summary="## TL;DR\nThe gripper drifts after a cold start.",
            transcript="SPEAKER_00: the offset moved again\nSPEAKER_01: recalibrate on boot",
        )
        self.assertEqual(index.index_file(path), 2)

        by_section = {r["section"]: r for r in table_rows()}
        self.assertEqual(set(by_section), {"summary", "transcript"})
        summary, transcript = by_section["summary"], by_section["transcript"]
        self.assertEqual(summary["text"], "## TL;DR\nThe gripper drifts after a cold start.")
        self.assertEqual(transcript["text"], "SPEAKER_00: the offset moved again\nSPEAKER_01: recalibrate on boot")
        self.assertEqual(summary["id"], f"conversation:{GRIPPER}#summary:0")
        self.assertEqual(transcript["id"], f"conversation:{GRIPPER}#transcript:0")
        for row in (summary, transcript):
            self.assertEqual(row["kind"], "conversation")
            self.assertEqual(row["source"], GRIPPER)
            self.assertEqual(row["title"], "Gripper calibration drift")
            self.assertEqual(row["date"], "2026-03-01 09:00")
            self.assertEqual(row["participants"], "Ada Lovelace, Grace Hopper")
            self.assertEqual(row["topics"], "gripper-calibration, cold-start")
            self.assertNotIn("<!--", row["text"])
            self.assertEqual(len(row["vector"]), h.EMBED_DIM)
            # Title, people and topics are searchable from every chunk.
            self.assertEqual(
                row["search_text"],
                "Gripper calibration drift | Ada Lovelace, Grace Hopper | gripper-calibration, cold-start\n"
                + row["text"],
            )

    def test_undistilled_conversation_is_all_transcript(self):
        path = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: over by ten percent")
        self.assertEqual(index.index_file(path), 1)
        (row,) = table_rows()
        self.assertEqual((row["kind"], row["section"]), ("conversation", "transcript"))
        self.assertEqual(row["topics"], "")
        self.assertEqual(row["participants"], "")
        self.assertEqual(row["search_text"], "Budget\nSPEAKER_00: over by ten percent")

    def test_untitled_note_without_people_or_topics_has_no_prefix(self):
        path = h.write_conversation(CONVEYOR, transcript="SPEAKER_00: hello there")
        index.index_file(path)
        (row,) = table_rows()
        self.assertEqual(row["search_text"], row["text"])

    def test_thought_is_its_own_kind_and_files_under_its_tags(self):
        path = h.write_thought(THOUGHT, "Enforce the motor lock at the listener", tags=["motor-safety"])
        self.assertEqual(index.index_file(path), 1)
        (row,) = table_rows()
        self.assertEqual((row["kind"], row["section"]), ("thought", "thought"))
        self.assertEqual(row["id"], f"thought:{THOUGHT}#thought:0")
        self.assertEqual(row["topics"], "motor-safety")
        self.assertEqual(row["text"], "Enforce the motor lock at the listener")

    def test_long_transcript_becomes_several_numbered_chunks(self):
        transcript = "\n".join(f"SPEAKER_00: sentence number {i} about the conveyor" for i in range(120))
        path = h.write_conversation(CONVEYOR, title="Long one", transcript=transcript)
        count = index.index_file(path)
        self.assertGreater(count, 3)
        ids = sorted(r["id"] for r in table_rows())
        self.assertEqual(ids, sorted(f"conversation:{CONVEYOR}#transcript:{i}" for i in range(count)))

    def test_reindexing_a_file_replaces_its_rows(self):
        path = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: first version")
        other = h.write_conversation(STANDUP, title="Standup", transcript="SPEAKER_00: nothing blocked")
        index.index_file(path)
        index.index_file(other)
        index.index_file(path)
        self.assertEqual(len(table_rows()), 2)

        h.write_conversation(CONVEYOR, title="Budget v2", transcript="SPEAKER_00: second version")
        index.index_file(path)
        (row,) = rows_for(CONVEYOR)
        self.assertEqual(row["title"], "Budget v2")
        self.assertEqual(row["text"], "SPEAKER_00: second version")
        self.assertEqual(len(rows_for(STANDUP)), 1)

    def test_a_file_that_became_empty_loses_its_rows(self):
        path = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: something")
        other = h.write_conversation(STANDUP, title="Standup", transcript="SPEAKER_00: nothing blocked")
        index.index_file(path)
        index.index_file(other)
        h.write_conversation(CONVEYOR, title="Budget", transcript="")
        self.assertEqual(index.index_file(path), 0)
        self.assertEqual([r["source"] for r in table_rows()], [STANDUP])

    def test_an_empty_file_does_not_create_the_table(self):
        path = h.write_conversation(CONVEYOR, title="Budget", transcript="")
        self.assertEqual(index.index_file(path), 0)
        self.assertNotIn(config.LANCE_TABLE, index._connect().table_names())
        self.assertEqual(index.search("budget"), [])

    def test_index_topic(self):
        path = h.write_topic(
            "motor-safety",
            "Motor Safety",
            [
                (THOUGHT, "Motor lock", "- Enforce the lock at the listener"),
                (STANDUP, "Standup", "- Lock firmware ships next sprint"),
            ],
            synthesis=(
                "<!-- SYNTHESIS (auto-generated) -->\n<!-- synth_entries: 2 -->\n"
                "## Current State\n- The lock lives in the listener\n<!-- /SYNTHESIS -->"
            ),
        )
        self.assertEqual(index.index_topic(path), 1)
        (row,) = table_rows()
        self.assertEqual((row["kind"], row["section"], row["source"]), ("topic", "topic", "motor-safety"))
        self.assertEqual(row["id"], "topic:motor-safety#topic:0")
        self.assertEqual(row["title"], "Motor Safety")
        self.assertEqual(row["topics"], "motor-safety")
        self.assertEqual(row["participants"], "")
        self.assertEqual(row["date"], "2026-06-20 10:00")  # its newest entry
        self.assertNotIn("<!--", row["text"])
        self.assertIn("The lock lives in the listener", row["text"])
        self.assertIn("Lock firmware ships next sprint", row["text"])
        self.assertTrue(row["search_text"].startswith("Motor Safety | motor-safety\n"))

    def test_topic_without_dated_entries_is_dated_by_its_file(self):
        path = config.TOPICS_DIR / "loose-notes.md"
        path.write_text("no heading here, just words about belts\n", encoding="utf-8")
        index.index_topic(path)
        (row,) = table_rows()
        self.assertEqual(row["title"], "loose-notes")  # no "# Title" line: the slug
        self.assertRegex(row["date"], r"^\d{4}-\d{2}-\d{2}$")

    def test_topic_and_conversation_with_the_same_name_do_not_replace_each_other(self):
        conv = h.write_conversation("2026-01-01_0000_shared", title="Conversation", transcript="SPEAKER_00: hi")
        topic = h.write_topic("2026-01-01_0000_shared", "Topic", [(STANDUP, "Standup", "- a fact")])
        index.index_file(conv)
        index.index_topic(topic)
        index.index_file(conv)
        self.assertEqual(sorted(r["kind"] for r in table_rows()), ["conversation", "topic"])

    def test_delete_source(self):
        conv = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: over budget")
        topic = h.write_topic("motor-safety", "Motor Safety", [(STANDUP, "Standup", "- a fact")])
        index.index_file(conv)
        index.index_topic(topic)

        index.delete_source(CONVEYOR)  # kind defaults to topic: not this conversation
        self.assertEqual(len(table_rows()), 2)
        index.delete_source("motor-safety")
        self.assertEqual([r["kind"] for r in table_rows()], ["conversation"])
        index.delete_source(CONVEYOR, kind="conversation")
        self.assertEqual(table_rows(), [])
        self.assertEqual(index.search("budget"), [])  # an emptied table is not an error

    def test_delete_source_before_anything_is_indexed(self):
        index.delete_source("motor-safety")
        self.assertNotIn(config.LANCE_TABLE, index._connect().table_names())

    def test_a_quote_in_a_source_name_is_escaped(self):
        path = h.write_topic("it's-a-slug", "Quoted", [(STANDUP, "Standup", "- a fact")])
        index.index_topic(path)
        index.index_topic(path)
        self.assertEqual(len(table_rows()), 1)
        index.delete_source("it's-a-slug")
        self.assertEqual(table_rows(), [])

    def test_reindex_all_rebuilds_from_the_files_on_disk(self):
        gone = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: over budget")
        index.index_file(gone)
        gone.unlink()
        h.write_conversation(STANDUP, title="Standup", summary="## TL;DR\nNothing blocked.", transcript="SPEAKER_00: ok")
        h.write_thought(THOUGHT, "Enforce the motor lock at the listener", tags=["motor-safety"])
        h.write_topic("motor-safety", "Motor Safety", [(THOUGHT, "Motor lock", "- Enforce the lock")])

        self.assertEqual(index.reindex_all(), 4)
        found = sorted((r["kind"], r["section"], r["source"]) for r in table_rows())
        self.assertEqual(found, [
            ("conversation", "summary", STANDUP),
            ("conversation", "transcript", STANDUP),
            ("thought", "thought", THOUGHT),
            ("topic", "topic", "motor-safety"),
        ])
        self.assertEqual([r["source"] for r in index.search("lock", 3, mode="fts", kind="topic")], ["motor-safety"])

    def test_reindex_all_with_nothing_on_disk(self):
        path = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: over budget")
        index.index_file(path)
        path.unlink()
        self.assertEqual(index.reindex_all(), 0)
        self.assertEqual(index.search("budget"), [])

    def test_reset_connection_reopens_the_index(self):
        path = h.write_conversation(CONVEYOR, title="Budget", transcript="SPEAKER_00: over budget")
        index.index_file(path)
        index.reset_connection()
        self.assertEqual([r["source"] for r in index.search("budget", 1)], [CONVEYOR])


class SearchTests(unittest.TestCase):
    """Read-only searches over one small brain, built once."""

    @classmethod
    def setUpClass(cls):
        cls.brain = h.TempBrain()
        cls.brain.start()
        cls.addClassCleanup(cls.brain.stop)

        long_transcript = "\n".join(
            f"SPEAKER_0{i % 2}: the gripper calibration offset drifted again on run {i}, "
            "log the encoder counts"
            for i in range(60)
        )
        h.write_conversation(
            GRIPPER,
            title="Gripper calibration drift",
            participants=["Ada Lovelace", "Grace Hopper"],
            topics=["gripper-calibration"],
            summary=(
                "## TL;DR\nThe gripper calibration drifts after a cold start and the controller "
                "raises fault ERR-344.\n\n## Decisions\n- Recalibrate on boot"
            ),
            transcript=long_transcript,
        )
        h.write_conversation(
            CONVEYOR,
            title="Conveyor budget review",
            participants=["Alan Turing"],
            topics=["conveyor-budget"],
            transcript=(
                "SPEAKER_00: the conveyor budget is over by ten percent\n"
                "SPEAKER_01: we need a cheaper belt supplier, Grace said the same"
            ),
        )
        # Summary and transcript say the same thing, to compare how sections rank.
        h.write_conversation(
            STANDUP,
            title="Standup",
            participants=["Alan Turing"],
            summary="Firmware release slipped to Friday",
            transcript="Firmware release slipped to Friday",
        )
        h.write_thought(THOUGHT, "Motor safety lock should be enforced at the listener", tags=["motor-safety"])
        h.write_topic("motor-safety", "Motor Safety", [(THOUGHT, "Motor lock", "- Enforce the safety lock at the listener")])
        index.reindex_all()  # as bin/reindex leaves it: every row is in the full-text index

    def sources(self, query, k=10, **kwargs):
        return [r["source"] for r in index.search(query, k, **kwargs)]

    def test_each_mode_puts_the_matching_note_first(self):
        for mode in ("hybrid", "fts", "vector"):
            with self.subTest(mode=mode):
                self.assertEqual(self.sources("conveyor budget supplier", 3, mode=mode)[0], CONVEYOR)
                self.assertEqual(self.sources("gripper calibration", 3, mode=mode)[0], GRIPPER)

    def test_result_fields(self):
        (hit,) = index.search("conveyor budget supplier", 1)
        self.assertEqual(
            set(hit),
            {"kind", "section", "source", "title", "date", "participants", "topics", "text", "score"},
        )
        self.assertEqual(hit["kind"], "conversation")
        self.assertEqual(hit["section"], "transcript")
        self.assertEqual(hit["title"], "Conveyor budget review")
        self.assertEqual(hit["date"], "2026-04-10 14:00")
        self.assertEqual(hit["participants"], "Alan Turing")
        self.assertEqual(hit["topics"], "conveyor-budget")
        self.assertIn("cheaper belt supplier", hit["text"])
        self.assertIsInstance(hit["score"], float)

    def test_empty_query_finds_nothing(self):
        self.assertEqual(index.search(""), [])
        self.assertEqual(index.search("   "), [])

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            index.search("gripper", mode="fuzzy")

    def test_mode_is_case_insensitive_and_defaults_to_hybrid(self):
        self.assertEqual(self.sources("conveyor", 1, mode=" FTS "), [CONVEYOR])
        self.assertEqual(self.sources("conveyor", 1, mode=None), [CONVEYOR])

    def test_k_is_at_least_one(self):
        self.assertEqual(len(index.search("gripper", 0)), 1)
        self.assertEqual(len(index.search("gripper", -3)), 1)

    def test_fts_matches_an_exact_token(self):
        hits = index.search("ERR-344", 5, mode="fts")
        self.assertEqual([(r["source"], r["section"]) for r in hits], [(GRIPPER, "summary")])
        self.assertIn("ERR-344", hits[0]["text"])
        self.assertEqual(self.sources("err-344", 5, mode="fts"), [GRIPPER])  # case-insensitive

    def test_hybrid_puts_an_exact_token_first(self):
        hit = index.search("ERR-344", 3, mode="hybrid")[0]
        self.assertEqual((hit["source"], hit["section"]), (GRIPPER, "summary"))

    def test_fts_matches_title_people_and_topics(self):
        # None of these words is in the chunk text itself.
        self.assertEqual(self.sources("Turing review", 1, mode="fts"), [CONVEYOR])
        self.assertEqual(self.sources("Lovelace", 1, mode="fts"), [GRIPPER])

    def test_fts_with_no_matching_word_finds_nothing(self):
        self.assertEqual(index.search("xylophone", 5, mode="fts"), [])

    def test_query_without_letters_or_digits(self):
        self.assertEqual(index.search("?!...", 3, mode="fts"), [])
        self.assertEqual(len(index.search("?!...", 3, mode="hybrid")), 3)  # falls back to vectors

    def test_since(self):
        self.assertEqual(
            set(self.sources("budget calibration safety firmware", since="2026-05-01")),
            {THOUGHT, "motor-safety", STANDUP},
        )
        self.assertEqual(self.sources("budget calibration safety firmware", since="2027-01-01"), [])

    def test_until_includes_the_whole_day(self):
        found = set(self.sources("budget calibration safety firmware", until="2026-04-10"))
        self.assertEqual(found, {GRIPPER, CONVEYOR})  # the conveyor talk was at 14:00 that day
        self.assertEqual(set(self.sources("budget calibration safety firmware", until="2026-04-09")), {GRIPPER})

    def test_until_with_a_time_is_exact(self):
        found = set(self.sources("budget calibration safety firmware", until="2026-04-10 13:59"))
        self.assertEqual(found, {GRIPPER})

    def test_since_and_until_together(self):
        found = set(self.sources("budget calibration safety firmware", since="2026-04-01", until="2026-05-31"))
        self.assertEqual(found, {CONVEYOR, THOUGHT, "motor-safety"})

    def test_date_filters_apply_in_every_mode(self):
        for mode in ("hybrid", "fts", "vector"):
            with self.subTest(mode=mode):
                self.assertEqual(self.sources("gripper calibration", 3, mode=mode)[0], GRIPPER)
                self.assertNotIn(GRIPPER, self.sources("gripper calibration", mode=mode, since="2026-04-01"))
                self.assertEqual(
                    set(self.sources("gripper calibration", mode=mode, until="2026-03-31")), {GRIPPER}
                )

    def test_kind(self):
        query = "safety lock listener budget gripper"
        self.assertEqual(set(self.sources(query, kind="topic")), {"motor-safety"})
        self.assertEqual(set(self.sources(query, kind="thought")), {THOUGHT})
        self.assertEqual(set(self.sources(query, kind="conversation")), {GRIPPER, CONVEYOR, STANDUP})
        self.assertEqual({r["kind"] for r in index.search(query, 10, kind="Topic")}, {"topic"})
        everything = {GRIPPER, CONVEYOR, STANDUP, THOUGHT, "motor-safety"}
        self.assertEqual(set(self.sources(query, kind="all")), everything)
        self.assertEqual(set(self.sources(query, kind=None)), everything)

    def test_participant(self):
        query = "budget calibration safety firmware"
        self.assertEqual(set(self.sources(query, participant="turing")), {CONVEYOR, STANDUP})
        self.assertEqual(set(self.sources(query, participant="  ADA love ")), {GRIPPER})
        self.assertEqual(self.sources(query, participant="nobody"), [])

    def test_participant_also_matches_a_name_said_in_the_text(self):
        # Grace took part in the gripper talk and is mentioned in the conveyor one.
        self.assertEqual(
            set(self.sources("budget calibration safety firmware", participant="grace")),
            {GRIPPER, CONVEYOR},
        )

    def test_topic(self):
        query = "budget calibration safety firmware"
        self.assertEqual(set(self.sources(query, topic="conveyor-budget")), {CONVEYOR})
        # A thought's tags and a topic note's own slug both count.
        self.assertEqual(set(self.sources(query, topic="motor-safety")), {THOUGHT, "motor-safety"})
        self.assertEqual(set(self.sources(query, topic="MOTOR")), {THOUGHT, "motor-safety"})
        self.assertEqual(self.sources(query, topic="no-such-topic"), [])

    def test_filters_combine(self):
        self.assertEqual(
            self.sources("firmware budget", kind="conversation", participant="turing", since="2026-06-01"),
            [STANDUP, STANDUP],
        )

    def test_one_long_note_cannot_take_every_slot(self):
        for mode in ("hybrid", "fts", "vector"):
            with self.subTest(mode=mode):
                found = self.sources("gripper calibration encoder safety", 4, mode=mode)
                self.assertEqual(len(found), 4)
                self.assertLessEqual(found.count(GRIPPER), 2)

    def test_small_k_is_not_capped_below_k(self):
        self.assertEqual(self.sources("gripper calibration encoder", 2, mode="fts"), [GRIPPER, GRIPPER])
        self.assertEqual(self.sources("gripper calibration encoder", 1, mode="fts"), [GRIPPER])

    def test_slots_nothing_else_can_fill_go_back_to_the_long_note(self):
        found = self.sources("gripper calibration encoder", 5, mode="fts", participant="lovelace")
        self.assertEqual(found, [GRIPPER] * 5)
        texts = [r["text"] for r in index.search("gripper calibration encoder", 5, mode="fts", participant="lovelace")]
        self.assertEqual(len(set(texts)), 5)  # five different chunks, not one repeated

    def test_summary_ranks_above_a_transcript_that_says_the_same(self):
        for mode in ("hybrid", "fts", "vector"):
            with self.subTest(mode=mode):
                hits = index.search("firmware release slipped to Friday", 2, mode=mode, kind="conversation")
                self.assertEqual([(r["source"], r["section"]) for r in hits],
                                 [(STANDUP, "summary"), (STANDUP, "transcript")])

    def test_vector_score_is_a_distance(self):
        hits = index.search("firmware release slipped to Friday", 5, mode="vector")
        self.assertAlmostEqual(hits[0]["score"], min(r["score"] for r in hits))
        self.assertGreaterEqual(hits[0]["score"], 0.0)


class RowsAddedAfterTheIndexWasBuiltTests(h.BrainTestCase):
    """index_file / index_topic add rows to a table whose full-text index already exists."""

    def setUp(self):
        super().setUp()
        for i in range(5):
            h.write_conversation(
                f"2026-03-0{i + 1}_0900_note{i}",
                title=f"Note {i}",
                participants=["Grace Hopper"],
                transcript=f"Grace Hopper: remark about widget{i}",
            )
        index.reindex_all()
        self.new = h.write_conversation(
            "2026-03-09_0900_newest",
            title="Newest",
            participants=["Grace Hopper"],
            transcript="Grace Hopper: remark about the flywheel",
        )
        index.index_file(self.new)

    def test_found_by_meaning(self):
        self.assertEqual(index.search("remark about the flywheel", 1, mode="vector")[0]["source"], self.new.stem)
        self.assertEqual(index.search("remark about the flywheel", 1, mode="hybrid")[0]["source"], self.new.stem)

    def test_found_by_a_word_no_other_note_has(self):
        self.assertEqual([r["source"] for r in index.search("flywheel", 10, mode="fts")], [self.new.stem])

    def test_found_by_a_word_every_note_has(self):
        found = [r["source"] for r in index.search("hopper", 10, mode="fts")]
        self.assertEqual(len(found), 6)
        self.assertIn(self.new.stem, found)

    def test_found_by_a_word_every_note_has_once_the_index_is_rebuilt(self):
        index.reindex_all()
        found = [r["source"] for r in index.search("hopper", 10, mode="fts")]
        self.assertEqual(len(found), 6)
        self.assertIn(self.new.stem, found)


class LegacySchemaTests(h.BrainTestCase):
    """A table written before kind/section/topics/search_text existed."""

    def setUp(self):
        super().setUp()
        self.gripper = h.write_conversation(
            GRIPPER, title="Gripper", participants=["Ada Lovelace"], topics=["gripper-calibration"],
            summary="Calibration drifts after a cold start", transcript="SPEAKER_00: gripper calibration drifts",
        )
        self.conveyor = h.write_conversation(
            CONVEYOR, title="Budget", participants=["Alan Turing"], transcript="SPEAKER_00: conveyor belt budget",
        )
        rows = [
            {
                "id": f"{path.stem}#0",
                "source": path.stem,
                "title": title,
                "date": h.date_of(path.stem),
                "participants": people,
                "text": text,
                "vector": h.fake_embed_texts([text])[0],
            }
            for path, title, people, text in (
                (self.gripper, "Gripper", "Ada Lovelace", "gripper calibration drifts"),
                (self.conveyor, "Budget", "Alan Turing", "conveyor belt budget"),
            )
        ]
        lancedb.connect(str(config.INDEX_DIR)).create_table(config.LANCE_TABLE, data=rows)
        index.reset_connection()

    def columns(self) -> set[str]:
        return set(index._connect().open_table(config.LANCE_TABLE).schema.names)

    def test_search_still_works_on_the_old_table(self):
        self.assertNotIn("search_text", self.columns())
        for mode in ("hybrid", "fts", "vector"):  # only vectors exist: every mode uses them
            with self.subTest(mode=mode):
                hit = index.search("gripper calibration", 1, mode=mode)[0]
                self.assertEqual(hit["source"], GRIPPER)
                self.assertEqual((hit["kind"], hit["section"], hit["topics"]), ("conversation", "transcript", ""))
        self.assertEqual(
            [r["source"] for r in index.search("gripper belt", 5, participant="turing")], [CONVEYOR]
        )

    def test_indexing_one_file_rebuilds_the_whole_table(self):
        self.assertEqual(index.index_file(self.conveyor), 3)  # every chunk on disk, not just this file's
        self.assertTrue(index._EXPECTED_COLS <= self.columns())
        found = sorted((r["source"], r["section"]) for r in table_rows())
        self.assertEqual(found, [(GRIPPER, "summary"), (GRIPPER, "transcript"), (CONVEYOR, "transcript")])
        # The new columns work straight away.
        self.assertEqual([r["source"] for r in index.search("belt", 3, mode="fts")], [CONVEYOR])
        self.assertEqual(
            [r["section"] for r in index.search("calibration", 3, topic="gripper-calibration")],
            ["summary", "transcript"],
        )

    def test_indexing_a_topic_rebuilds_the_whole_table(self):
        topic = h.write_topic("motor-safety", "Motor Safety", [(GRIPPER, "Gripper", "- Lock it")])
        self.assertEqual(index.index_topic(topic), 4)
        self.assertEqual({r["kind"] for r in table_rows()}, {"conversation", "topic"})

    def test_delete_source_on_the_old_table(self):
        index.delete_source(CONVEYOR)
        self.assertEqual([r["source"] for r in table_rows()], [GRIPPER])


@unittest.skipUnless(h.fastembed_model_cached(), "the fastembed model is not in the local cache")
class RealEmbedderSmokeTest(h.BrainTestCase):
    """The one test that loads the real model: it must still fit the index."""

    embedder = "real"

    def test_real_embeddings_index_and_search(self):
        (vector,) = index.embed_texts(["hello world"])
        self.assertEqual(len(vector), 384)
        self.assertTrue(all(isinstance(x, float) for x in vector))

        thermal = h.write_conversation(
            "2026-03-01_0900_thermal", title="Thermal",
            transcript="SPEAKER_00: the motor temperature climbs too high during long runs",
        )
        lunch = h.write_conversation(
            "2026-03-02_0900_lunch", title="Lunch",
            transcript="SPEAKER_00: lunch menu planning for the team offsite",
        )
        index.index_file(thermal)
        index.index_file(lunch)

        # No word in common with either note: only meaning can rank them.
        by_meaning = [r["source"] for r in index.search("actuator overheating", 2, mode="vector")]
        self.assertEqual(by_meaning, [thermal.stem, lunch.stem])
        self.assertEqual(index.search("offsite menu", 1, mode="hybrid")[0]["source"], lunch.stem)
        self.assertEqual(index.search("offsite", 1, mode="fts")[0]["source"], lunch.stem)


if __name__ == "__main__":
    unittest.main()
