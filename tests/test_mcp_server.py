"""The MCP tools in mcp_server.py, called as plain functions over a temporary brain."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for _helpers, however this is run

import _helpers as h

# Imported before any TempBrain starts: TempBrain repoints the CONVERSATIONS_DIR that
# mcp_server copied out of config only if the module is already loaded.
import mcp_server as srv

from secondbrain import config, index

GRIPPER = "2026-03-01_0900_gripper-calibration"
CONVEYOR = "2026-04-10_1400_conveyor-budget"
THOUGHT = "2026-05-02_0800_thought_motor-safety"
MEETING = "2026-06-01_1000_planner"
ADA, GRACE, ALAN = "Ada Lovelace", "Grace Hopper", "Alan Turing"

# The action list ends the summary, so only the raw-transcript marker stops it.
SUMMARY = (
    "## TL;DR\nThe gripper calibration drifts after a cold start and raises fault ERR-344.\n\n"
    "## Decisions\n- [ ] a checkbox outside the action section\n\n"
    "## Action items\n- [ ] Ada: recalibrate the gripper on boot\n- [x] Grace: file fault ERR-344"
)
GRIPPER_TRANSCRIPT = (
    "SPEAKER_00: the gripper calibration offset drifted again\n"
    "- [ ] said aloud in the transcript, not an action item"
)
CONVEYOR_TRANSCRIPT = "\n".join(
    f"SPEAKER_0{i % 2}: line {i}, the conveyor budget is over, we need a cheaper belt supplier"
    for i in range(40)
)
THOUGHT_TEXT = (
    "Motor safety lock should be enforced at the listener\n"
    "- [ ] order spare limit switches\n"
    "- [X] email the vendor"
)
MEETING_TRANSCRIPT = (
    "SPEAKER_00: so the planner budget is the real problem\n"
    "SPEAKER_01: right, and nobody owns it\n"
    "SPEAKER_00: I can take it this week\n"
)
OUTSIDE = "---\ntitle: outside the store\n---\nSPEAKER_00: TOP-SECRET-OUTSIDE\n"


def sources(out: str) -> list[str]:
    """The source ids in a search_conversations result, best first."""
    return re.findall(r"^    source id:    (\S+)", out, re.MULTILINE)


def listed(out: str) -> list[str]:
    """The conversation ids in a list_recent_conversations result, in order."""
    return re.findall(r"^  - (\S+)$", out, re.MULTILINE)


class ReadToolTests(unittest.TestCase):
    """The tools that only read, over one small brain built once."""

    @classmethod
    def setUpClass(cls):
        cls.brain = h.TempBrain()
        cls.root = cls.brain.start()
        cls.addClassCleanup(cls.brain.stop)

        h.write_conversation(
            GRIPPER,
            title="Gripper calibration drift",
            participants=[ADA, GRACE],
            topics=["gripper-calibration"],
            summary=SUMMARY,
            transcript=GRIPPER_TRANSCRIPT,
        )
        # Undistilled, no topics of its own, and one speaker who is not a participant.
        h.write_conversation(
            CONVEYOR,
            title="Conveyor budget review",
            participants=[ALAN],
            speakers={"SPEAKER_01": "Edsger Dijkstra"},
            transcript=CONVEYOR_TRANSCRIPT,
        )
        h.write_thought(THOUGHT, THOUGHT_TEXT, tags=["motor-safety"])
        h.write_topic("gripper-calibration", "Gripper Calibration", [(GRIPPER, "Gripper calibration drift", "- Recalibrate on boot")])
        h.write_topic(
            "motor-safety",
            "Motor Safety",
            [
                (THOUGHT, "Motor lock", "- Enforce the safety lock at the listener"),
                (CONVEYOR, "Conveyor budget review", "- The guard interlock is a safety item"),
            ],
        )
        h.write_people([
            {"name": ADA, "role": "Controls engineer", "aliases": ["Ada", "AL"]},
            {"name": GRACE, "role": "Firmware lead"},
        ])
        # Real files that an id must not be able to reach.
        (cls.root / "README.md").write_text(OUTSIDE)
        (config.CONVERSATIONS_DIR / "sub").mkdir()
        (config.CONVERSATIONS_DIR / "sub" / "nested.md").write_text(OUTSIDE)
        index.reindex_all()

    # ------------------------------------------------------------ search_conversations

    def test_search_is_hybrid_by_default(self):
        out = srv.search_conversations("cheaper belt supplier", k=3)
        self.assertRegex(out, r"^Top \d result\(s\) for 'cheaper belt supplier' \[mode=hybrid\]:\n")
        self.assertEqual(sources(out)[0], CONVEYOR)
        self.assertIn(
            "#1  Conveyor budget review\n"
            "    kind:         conversation / transcript\n"
            "    date:         2026-04-10 14:00\n"
            f"    participants: {ALAN}\n"
            f"    source id:    {CONVEYOR}\n"
            "    score:        ",
            out,
        )
        self.assertRegex(out, r"    excerpt:\n      .*\n      SPEAKER_0\d: line \d+, the conveyor budget is over")
        self.assertNotIn("L2 distance", out)

    def test_search_fts_matches_exact_keywords(self):
        out = srv.search_conversations("ERR-344", mode="FTS")
        self.assertIn("[mode=fts]", out)
        self.assertEqual(set(sources(out)), {GRIPPER})
        self.assertIn("    kind:         conversation / summary\n", out)
        self.assertIn("    topics:       gripper-calibration\n", out)
        self.assertEqual(
            srv.search_conversations("zeppelin", mode="fts"),
            "No results matched query: 'zeppelin' [mode=fts]",
        )

    def test_search_vector_scores_are_marked_as_distances(self):
        out = srv.search_conversations("gripper calibration", k=1, mode="vector")
        self.assertRegex(out, r"score:        \d+\.\d{4}  \(L2 distance — lower is closer\)")

    def test_search_kind_topic(self):
        for kind in ("topic", "Topics"):
            with self.subTest(kind=kind):
                out = srv.search_conversations("safety lock", kind=kind)
                self.assertIn("[mode=hybrid, kind=topic]", out)
                self.assertEqual(sources(out)[0], "motor-safety")
                self.assertLessEqual(set(sources(out)), {"motor-safety", "gripper-calibration"})
                self.assertIn("    source id:    motor-safety  (topic slug — read with get_topic)\n", out)
                self.assertEqual(set(re.findall(r"kind:\s+(.+)", out)), {"topic"})
                self.assertNotIn("participants:", out)  # a topic note has none
        self.assertEqual(set(sources(srv.search_conversations("safety lock", kind="thought"))), {THOUGHT})

    def test_search_since_and_until(self):
        query = "calibration budget safety"
        late = srv.search_conversations(query, k=10, since="2026-04-01")
        self.assertIn("since=2026-04-01", late)
        self.assertIn(CONVEYOR, sources(late))
        self.assertNotIn(GRIPPER, sources(late))

        early = sources(srv.search_conversations(query, k=10, until="2026-03-31"))
        self.assertIn(GRIPPER, early)
        self.assertFalse({CONVEYOR, THOUGHT} & set(early))

        between = srv.search_conversations(query, k=10, kind="conversation", since="2026-03-02", until="2026-04-10")
        self.assertEqual(set(sources(between)), {CONVEYOR})  # `until` takes in the whole day
        self.assertEqual(
            srv.search_conversations(query, since="2026-04-10 14:01", until="2026-05-02 07:59"),
            f"No results matched query: {query!r} [mode=hybrid, since=2026-04-10 14:01, until=2026-05-02 07:59]",
        )

    def test_search_participant(self):
        out = srv.search_conversations("budget calibration", k=10, participant="TURING")
        self.assertIn("participant=TURING", out)
        self.assertEqual(set(sources(out)), {CONVEYOR})

    def test_search_topic(self):
        out = srv.search_conversations("calibration", k=10, topic="Gripper-Cal")
        self.assertEqual(set(sources(out)), {GRIPPER, "gripper-calibration"})

    def test_search_rejects_a_bad_kind_date_mode_or_query(self):
        with self.assertRaisesRegex(ValueError, "Unknown kind 'podcast'"):
            srv.search_conversations("gripper", kind="podcast")
        for arg in ("since", "until"):
            for bad in ("yesterday", "2026-3-1", "2026-03-01T09:00", "03/01/2026"):
                with self.subTest(arg=arg, bad=bad):
                    with self.assertRaisesRegex(ValueError, f"{arg} must be YYYY-MM-DD"):
                        srv.search_conversations("gripper", **{arg: bad})
        with self.assertRaisesRegex(ValueError, "Unknown search mode"):
            srv.search_conversations("gripper", mode="psychic")
        self.assertEqual(srv.search_conversations("  "), "search_conversations needs a non-empty query.")

    # ------------------------------------------------------------ get_conversation

    def test_get_conversation_returns_metadata_and_the_whole_note(self):
        out = srv.get_conversation(GRIPPER)
        self.assertTrue(
            out.startswith(
                f"id: {GRIPPER}\n"
                f"path: {config.CONVERSATIONS_DIR / GRIPPER}.md\n"
                "--- metadata ---\n"
                "date: 2026-03-01 09:00\n"
            ),
            out,
        )
        self.assertIn("title: Gripper calibration drift\n", out)
        self.assertRegex(out, r"\n--- transcript \(\d+ chars\) ---\n")
        self.assertIn(SUMMARY, out)
        self.assertTrue(out.endswith(GRIPPER_TRANSCRIPT))
        self.assertEqual(srv.get_conversation(source_id=GRIPPER), out)
        self.assertEqual(srv.get_conversation(f"  {GRIPPER} "), out)

    def test_get_conversation_pages_a_long_transcript(self):
        total = len(CONVEYOR_TRANSCRIPT)
        first = srv.get_conversation(CONVEYOR, max_chars=1000)
        self.assertTrue(
            first.endswith(
                f"\n--- truncated: transcript chars 0-1000 of {total}; "
                "call get_conversation again with offset=1000 for the next page ---"
            ),
            first[-200:],
        )
        pages, offset = [], 0
        while offset is not None:
            out = srv.get_conversation(CONVEYOR, max_chars=1000, offset=offset)
            page, _, footer = out.split(" chars) ---\n", 1)[1].rpartition("\n--- ")
            pages.append(page)
            more = re.search(r"offset=(\d+) for the next page", footer)
            offset = int(more[1]) if more else None
        self.assertGreater(len(pages), 2)
        self.assertEqual("".join(pages), CONVEYOR_TRANSCRIPT)
        self.assertRegex(footer, rf"^end of transcript \(chars \d+-{total} of {total}\) ---$")

        for whole in (srv.get_conversation(CONVEYOR), srv.get_conversation(CONVEYOR, max_chars=0)):
            self.assertTrue(whole.endswith(f"--- transcript ({total} chars) ---\n{CONVEYOR_TRANSCRIPT}"))

    def test_get_conversation_summary_only(self):
        out = srv.get_conversation(GRIPPER, summary_only=True)
        self.assertIn("title: Gripper calibration drift\n", out)
        self.assertTrue(out.endswith(f"--- distilled summary ({len(SUMMARY)} chars) ---\n{SUMMARY}"), out)
        self.assertNotIn("SPEAKER_00", out)
        paged = srv.get_conversation(GRIPPER, summary_only=True, max_chars=40)
        self.assertTrue(
            paged.endswith(
                f"{SUMMARY[:40]}\n--- truncated: summary chars 0-40 of {len(SUMMARY)}; "
                "call get_conversation again with summary_only=True, offset=40 for the next page ---"
            ),
            paged,
        )

    def test_get_conversation_summary_only_without_a_summary(self):
        out = srv.get_conversation(CONVEYOR, summary_only=True)
        self.assertTrue(
            out.endswith(
                "--- not distilled yet: no summary; showing the start of the raw transcript ---\n"
                f"{CONVEYOR_TRANSCRIPT[:2000]}\n"
                f"--- preview: first 2000 of {len(CONVEYOR_TRANSCRIPT)} chars; "
                "call get_conversation without summary_only for the full transcript ---"
            ),
            out[-300:],
        )
        thought = srv.get_conversation(THOUGHT, summary_only=True)
        self.assertTrue(thought.endswith(f"--- thought ({len(THOUGHT_TEXT)} chars) ---\n{THOUGHT_TEXT}"), thought)

    def test_get_conversation_cannot_leave_the_conversations_folder(self):
        for bad in ("../README", "sub/../../README", str(self.root / "README"), "sub/nested"):
            with self.subTest(id=bad):
                out = srv.get_conversation(bad)
                self.assertTrue(out.startswith(f"Conversation not found: {bad!r}\n"), out)
                self.assertNotIn("TOP-SECRET-OUTSIDE", out)

    def test_get_conversation_with_an_unknown_or_missing_id(self):
        self.assertEqual(
            srv.get_conversation("2026-01-01_0000_nope"),
            "Conversation not found: '2026-01-01_0000_nope'\n"
            "A few available conversation ids:\n"
            f"  - {THOUGHT}\n  - {CONVEYOR}\n  - {GRIPPER}",
        )
        self.assertIn("get_conversation needs conversation_id=", srv.get_conversation())

    # ------------------------------------------------------------ list_recent_conversations

    def test_list_recent_is_newest_first_and_capped_at_n(self):
        out = srv.list_recent_conversations()
        self.assertTrue(out.startswith("3 most recent conversation(s):\n"), out)
        self.assertEqual(listed(out), [THOUGHT, CONVEYOR, GRIPPER])
        self.assertIn(
            f"  - {GRIPPER}\n"
            "      date:         2026-03-01 09:00\n"
            "      title:        Gripper calibration drift\n"
            f"      participants: {ADA}, {GRACE}\n"
            "      topics:       gripper-calibration",
            out,
        )
        self.assertEqual(listed(srv.list_recent_conversations(n=2)), [THOUGHT, CONVEYOR])
        self.assertEqual(listed(srv.list_recent_conversations(n=0)), [THOUGHT])  # at least one

    def test_list_recent_since(self):
        out = srv.list_recent_conversations(since="2026-04-10")
        self.assertTrue(out.startswith("2 most recent conversation(s) [since=2026-04-10]:\n"), out)
        self.assertEqual(listed(out), [THOUGHT, CONVEYOR])
        self.assertEqual(
            srv.list_recent_conversations(since="2027-01-01"),
            "No conversations matched [since=2027-01-01].",
        )
        with self.assertRaisesRegex(ValueError, "since must be YYYY-MM-DD"):
            srv.list_recent_conversations(since="last week")

    def test_list_recent_participant(self):
        self.assertEqual(listed(srv.list_recent_conversations(participant="hopper")), [GRIPPER])
        # Someone named only in the `speakers` map still counts.
        self.assertEqual(listed(srv.list_recent_conversations(participant="DIJKSTRA")), [CONVEYOR])
        self.assertEqual(listed(srv.list_recent_conversations(participant="nobody")), [])

    def test_list_recent_topic_follows_frontmatter_and_backlinks(self):
        self.assertEqual(listed(srv.list_recent_conversations(topic="gripper")), [GRIPPER])
        # The conveyor note has no topics of its own: the topic note links back to it.
        out = srv.list_recent_conversations(topic="Motor Safety")
        self.assertEqual(listed(out), [THOUGHT, CONVEYOR])
        self.assertIn(f"      participants: {ALAN}\n      topics:       motor-safety", out)
        # Filters apply before n is taken.
        self.assertEqual(listed(srv.list_recent_conversations(n=1, topic="motor-safety", participant="turing")), [CONVEYOR])

    # ------------------------------------------------------------ list_topics / get_topic

    def test_list_topics(self):
        self.assertEqual(
            srv.list_topics(),
            "2 topic(s):\n"
            "  - gripper-calibration  (1 contribution(s), updated 2026-03-01) — Gripper Calibration\n"
            "  - motor-safety  (2 contribution(s), updated 2026-05-02) — Motor Safety",
        )

    def test_list_topics_query(self):
        for query in ("safety", "MOTOR safety", " motor-saf "):
            with self.subTest(query=query):
                out = srv.list_topics(query)
                self.assertTrue(out.startswith(f"1 topic(s) matching {query.strip()!r}:\n"), out)
                self.assertIn("  - motor-safety  (2 contribution(s)", out)
                self.assertNotIn("gripper", out)
        self.assertEqual(
            srv.list_topics("gripr"),
            "No topic notes match 'gripr'. Closest: gripper-calibration",
        )
        self.assertEqual(srv.list_topics("zzzz"), "No topic notes match 'zzzz'.")

    def test_get_topic(self):
        note = (config.TOPICS_DIR / "motor-safety.md").read_text()
        self.assertIn(f"[[{CONVEYOR}]]\n- The guard interlock is a safety item", note)
        for kwargs in ({"topic": "motor-safety"}, {"slug": "motor-safety"}, {"topic": " Motor Safety "}):
            with self.subTest(**kwargs):
                self.assertEqual(srv.get_topic(**kwargs), note)

    def test_get_topic_suggests_the_closest_slugs_on_a_miss(self):
        self.assertEqual(
            srv.get_topic("motor-saftey"),
            "No topic note 'motor-saftey'. Closest topics:\n  - motor-safety — Motor Safety",
        )
        self.assertEqual(
            srv.get_topic("calibration"),
            "No topic note 'calibration'. Closest topics:\n  - gripper-calibration — Gripper Calibration",
        )
        self.assertIn("No topic note 'zzzz', and nothing close to it.", srv.get_topic("zzzz"))
        self.assertIn("get_topic needs topic=<slug>", srv.get_topic())

    # ------------------------------------------------------------ who_is

    def test_who_is_matches_a_name_or_an_alias(self):
        ada = f"{ADA}\n  role:    Controls engineer\n  aliases: Ada, AL"
        for name in (ADA, "ada lovelace", " ADA ", "al"):
            with self.subTest(name=name):
                self.assertEqual(srv.who_is(name), ada)
        self.assertEqual(srv.who_is(GRACE), f"{GRACE}\n  role:    Firmware lead\n  aliases: (none)")

    def test_who_is_lists_the_roster(self):
        for name in ("", "all", " ALL ", "*"):
            with self.subTest(name=name):
                self.assertEqual(
                    srv.who_is(name),
                    "2 people in the roster:\n"
                    f"{ADA}\n  role:    Controls engineer\n  aliases: Ada, AL\n"
                    f"{GRACE}\n  role:    Firmware lead\n  aliases: (none)",
                )

    def test_who_is_falls_back_to_partial_and_misspelt_names(self):
        for name in ("hopper", "Grase Hoper"):  # part of a name; a transcript's misspelling
            with self.subTest(name=name):
                self.assertEqual(
                    srv.who_is(name),
                    f"No exact match for {name!r} in the roster (people.yaml). Closest:\n"
                    f"{GRACE}\n  role:    Firmware lead\n  aliases: (none)",
                )
        self.assertEqual(srv.who_is("Zebedee"), "'Zebedee' is not in the roster (people.yaml).")

    # ------------------------------------------------------------ list_action_items

    def test_list_action_items_open_only(self):
        # Newest source first; the thought's checklist and the conversation's action
        # section, but no other section's checkbox and nothing from the raw transcript.
        self.assertEqual(
            srv.list_action_items(),
            "2 action item(s):\n"
            "  - [ ] order spare limit switches\n"
            f"      (from {THOUGHT}, 2026-05-02 08:00)\n"
            "  - [ ] Ada: recalibrate the gripper on boot\n"
            f"      (from {GRIPPER}, 2026-03-01 09:00)",
        )
        self.assertEqual(srv.list_action_items(open_only=True), srv.list_action_items())

    def test_list_action_items_including_done(self):
        self.assertEqual(
            srv.list_action_items(open_only=False),
            "4 action item(s):\n"
            "  - [ ] order spare limit switches\n"
            f"      (from {THOUGHT}, 2026-05-02 08:00)\n"
            "  - [x] email the vendor\n"
            f"      (from {THOUGHT}, 2026-05-02 08:00)\n"
            "  - [ ] Ada: recalibrate the gripper on boot\n"
            f"      (from {GRIPPER}, 2026-03-01 09:00)\n"
            "  - [x] Grace: file fault ERR-344\n"
            f"      (from {GRIPPER}, 2026-03-01 09:00)",
        )


class EmptyBrainTests(h.BrainTestCase):
    def test_every_read_tool_says_there_is_nothing(self):
        self.assertEqual(srv.search_conversations("gripper"), "No results matched query: 'gripper' [mode=hybrid]")
        self.assertTrue(srv.get_conversation("nope").endswith("  (none recorded yet)"))
        self.assertEqual(srv.list_recent_conversations(), "No conversations recorded yet.")
        self.assertEqual(srv.list_topics(), "No topic notes yet.")
        self.assertIn("nothing close to it", srv.get_topic("gripper"))
        self.assertEqual(srv.who_is(), "The roster (people.yaml) is empty.")
        self.assertEqual(srv.who_is("Ada"), "'Ada' is not in the roster (people.yaml).")
        self.assertEqual(srv.list_action_items(), "No open action items found.")
        self.assertEqual(srv.list_action_items(open_only=False), "No action items found.")


class AddThoughtTests(h.BrainTestCase):
    TEXT = "Torque limit must be enforced in firmware"

    def test_saves_files_under_topics_and_indexes_both(self):
        h.write_topic("motor-safety", "Motor Safety", [(GRIPPER, "Gripper calibration drift", "- Lock the motor")])

        # A topic name and its slug are one topic.
        out = srv.add_thought(f"  {self.TEXT}\n", topics="Motor Safety, thermal, , motor-safety")
        saved = re.fullmatch(r"Saved thought → (\S+)\.md filed under: motor-safety, thermal", out)
        self.assertIsNotNone(saved, out)
        thought_id = saved[1]

        path = config.CONVERSATIONS_DIR / f"{thought_id}.md"
        fm = h.frontmatter_of(path)
        self.assertEqual((fm["type"], fm["title"], fm["distilled"]), ("thought", self.TEXT, True))
        self.assertEqual(fm["tags"], ["Motor Safety", "thermal", "motor-safety"])
        self.assertTrue(path.read_text().endswith(f"---\n{self.TEXT}\n"))

        # Appended to the existing note; a new note started for the new topic.
        entry = f"## From: {self.TEXT} ({fm['date']}) — [[{thought_id}]]\n- {self.TEXT}\n"
        existing = srv.get_topic("motor-safety")
        self.assertTrue(existing.startswith("# Motor Safety\n"))
        self.assertIn("- Lock the motor", existing)
        self.assertEqual(existing.count(entry), 1)
        self.assertEqual(srv.get_topic("thermal"), f"# Thermal\n\n{h.TOPIC_INTRO}\n\n{entry}")
        self.assertIn("  - motor-safety  (2 contribution(s)", srv.list_topics())
        self.assertEqual(listed(srv.list_recent_conversations(topic="thermal")), [thought_id])

        # Searchable straight away, as a thought and inside both topic notes. Default
        # (hybrid) mode only: rows added to an existing table are outside its full-text
        # index until the next rebuild (the known defect pinned in test_index.py).
        for mode in ("hybrid", "fts"):
            with self.subTest(mode=mode):
                found = sources(srv.search_conversations("torque limit firmware", mode=mode, kind="thought"))
                self.assertEqual(found, [thought_id])
        found = sources(srv.search_conversations("torque limit firmware", kind="topic"))
        self.assertEqual(set(found), {"motor-safety", "thermal"})

    def test_without_topics_nothing_is_filed(self):
        out = srv.add_thought(self.TEXT)
        saved = re.fullmatch(r"Saved thought → (\S+)\.md", out)
        self.assertIsNotNone(saved, out)
        self.assertEqual(h.frontmatter_of(config.CONVERSATIONS_DIR / f"{saved[1]}.md")["tags"], [])
        self.assertEqual(list(config.TOPICS_DIR.iterdir()), [])
        self.assertEqual(sources(srv.search_conversations("torque limit", mode="fts")), [saved[1]])

    def test_an_empty_thought_is_refused(self):
        with self.assertRaises(ValueError):
            srv.add_thought("  \n", topics="thermal")
        self.assertEqual(list(config.CONVERSATIONS_DIR.iterdir()), [])
        self.assertEqual(list(config.TOPICS_DIR.iterdir()), [])


class NameSpeakersTests(h.BrainTestCase):
    def setUp(self):
        super().setUp()
        self.path = h.write_conversation(
            MEETING,
            title="Planner budget",
            participants=["SPEAKER_00", "SPEAKER_01"],
            transcript=MEETING_TRANSCRIPT,
            diarized=True,
        )

    def body(self) -> str:
        return self.path.read_text().split("---\n", 2)[2]

    def test_relabels_the_transcript_and_updates_the_frontmatter(self):
        out = srv.name_speakers(f" {MEETING} ", {" SPEAKER_00 ": f" {ADA} "})
        self.assertEqual(
            out,
            f"Named speakers in {MEETING}:\n"
            f"  SPEAKER_00 → {ADA}\n"
            "  transcript lines relabelled: 2\n"
            f"  participants: SPEAKER_01, {ADA}",
        )
        self.assertEqual(
            self.body(),
            f"{ADA}: so the planner budget is the real problem\n"
            "SPEAKER_01: right, and nobody owns it\n"
            f"{ADA}: I can take it this week\n",
        )
        fm = h.frontmatter_of(self.path)
        self.assertEqual(fm["speakers"], {"SPEAKER_00": ADA})
        self.assertEqual(fm["participants"], ["SPEAKER_01", ADA])
        self.assertEqual((fm["title"], fm["date"], fm["diarized"]), ("Planner budget", "2026-06-01 10:00", True))
        # Re-indexed under the new name.
        self.assertEqual(sources(srv.search_conversations("planner budget", participant="lovelace")), [MEETING])

    def test_corrects_an_earlier_naming_by_the_name_now_in_the_transcript(self):
        srv.name_speakers(MEETING, {"SPEAKER_00": ADA, "SPEAKER_01": ALAN})
        out = srv.name_speakers(MEETING, {ADA: GRACE})
        self.assertIn(f"  {ADA} → {GRACE}\n  transcript lines relabelled: 2\n", out)
        self.assertEqual(h.frontmatter_of(self.path)["speakers"], {"SPEAKER_00": GRACE, "SPEAKER_01": ALAN})
        self.assertNotIn(ADA, self.body())

    def test_enrolling_without_a_saved_voice_sample_says_so(self):
        out = srv.name_speakers(MEETING, {"SPEAKER_00": ADA}, enroll_voiceprints=True)
        self.assertIn("  voiceprints enrolled: none (no saved voice sample long enough)", out)
        self.assertFalse(config.VOICEPRINTS_PATH.exists())

    def test_cannot_leave_the_conversations_folder(self):
        outside = self.root / "outside.md"
        outside.write_text(OUTSIDE)
        for bad in ("../outside", str(self.root / "outside"), "", "2026-01-01_0000_nope"):
            with self.subTest(id=bad):
                out = srv.name_speakers(bad, {"SPEAKER_00": ADA})
                self.assertTrue(out.startswith(f"Conversation not found: {bad!r}\n"), out)
        self.assertEqual(outside.read_text(), OUTSIDE)

    def test_a_label_that_is_not_in_the_transcript_is_reported(self):
        before = self.path.read_text()
        out = srv.name_speakers(MEETING, {"SPEAKER_07": GRACE})
        self.assertIn("SPEAKER_07", out)
        self.assertIn("Nothing was changed", out)
        self.assertNotIn("→", out)  # nobody was named
        self.assertEqual(self.path.read_text(), before)

    def test_matched_labels_are_named_and_the_others_reported(self):
        out = srv.name_speakers(MEETING, {"SPEAKER_00": ADA, "SPEAKER_07": GRACE})
        self.assertIn(f"  SPEAKER_00 → {ADA}\n", out)
        self.assertIn("  transcript lines relabelled: 2\n", out)
        self.assertNotIn(f"SPEAKER_07 → {GRACE}", out)
        self.assertRegex(out, r"\n  not in the transcript, skipped: SPEAKER_07\b")
        fm = h.frontmatter_of(self.path)
        self.assertEqual(fm["speakers"], {"SPEAKER_00": ADA})
        self.assertEqual(fm["participants"], ["SPEAKER_01", ADA])

    def test_an_empty_or_blank_mapping_changes_nothing(self):
        before = self.path.read_text()
        for mapping in ({}, None, {"SPEAKER_00": "  "}, {" ": ADA}):
            with self.subTest(mapping=mapping):
                self.assertIn("Nothing was changed.", srv.name_speakers(MEETING, mapping))
        self.assertEqual(self.path.read_text(), before)


if __name__ == "__main__":
    unittest.main()
