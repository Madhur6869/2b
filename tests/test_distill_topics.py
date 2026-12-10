"""Distillation (parsing the model's reply, rewriting notes) and topic-note consolidation.

The `claude` CLI is never run: distill._run_claude is replaced by a canned reply.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for _helpers, however this is run

import _helpers as h

from secondbrain import config, distill, index, topics

CONV = "2026-03-01_0900_planner"
EARLIER = "2026-02-10_1500_kickoff"
FOLLOWUP = "2026-03-01_0900_planner-followup"  # CONV's id is a prefix of this one
LATER = "2026-03-05_1000_retro"
ADA, GRACE = "Ada Lovelace", "Grace Hopper"

TRANSCRIPT = (
    "SPEAKER_00: so the planner budget is the real problem\n"
    "SPEAKER_01: right Ada, and nobody owns it, SPEAKER_00: is what the tool calls you\n"
    "SPEAKER_00: I can take it this week\n"
)

SUMMARY = """## TL;DR
The planner budget has no owner, so Ada takes it.

## Decisions
- Ada owns the planner budget from this week

## Open questions
- none

## Entities
- People: Ada Lovelace, Grace Hopper
- Projects/Systems: planner"""

REPLY = f"""===TITLE===
Planner budget ownership
===SPEAKERS===
SPEAKER_00 | Ada | high | addressed as Ada by the other speaker
SPEAKER_01 | Grace Hopper | medium | talks about her compiler
===SUMMARY===
{SUMMARY}

===TOPICS===
### planner-budget | Planner Budget
- Ada Lovelace owns the planner budget.
### Motor Safety | Motor Safety
- The lock is enforced at the listener.
===END===
"""

SECOND_REPLY = """===TITLE===
Planner budget, second pass
===SPEAKERS===
- none
===SUMMARY===
## TL;DR
A corrected summary.

===TOPICS===
### planner-budget | Planner Budget
- The planner budget moved to Grace Hopper.
### gripper-calibration | Gripper Calibration
- Recalibrate the gripper on boot.
===END===
"""

SYNTHESIS = """## Current State
- The lock lives in the listener (changed 2026-03-05).

## Open Threads
- none"""

ROSTER = [
    {"name": ADA, "role": "Planner lead", "aliases": ["ada", "Aida"]},
    {"name": GRACE, "role": "Compilers"},
]


def claude_says(reply):
    """Patch the `claude` call; the mock records the prompt it was given."""
    side_effect = reply if callable(reply) or isinstance(reply, Exception) else None
    return mock.patch.object(
        distill, "_run_claude", return_value=None if side_effect else reply, side_effect=side_effect
    )


def topic_rows(slug: str) -> list[dict]:
    rows = index._connect().open_table(config.LANCE_TABLE).to_arrow().to_pylist()
    return [r for r in rows if r["kind"] == "topic" and r["source"] == slug]


def topic_text(slug: str) -> str:
    return (config.TOPICS_DIR / f"{slug}.md").read_text(encoding="utf-8")


class ParseOutputTests(unittest.TestCase):
    def test_full_reply(self):
        title, summary, topic_list, speakers = distill._parse_output(REPLY)
        self.assertEqual(title, "Planner budget ownership")
        self.assertEqual(summary, SUMMARY)
        self.assertEqual(
            topic_list,
            [
                ("planner-budget", "Planner Budget", "- Ada Lovelace owns the planner budget."),
                ("motor-safety", "Motor Safety", "- The lock is enforced at the listener."),
            ],
        )
        self.assertEqual(
            speakers,
            [
                {"label": "SPEAKER_00", "name": "Ada", "confidence": "high",
                 "evidence": "addressed as Ada by the other speaker"},
                {"label": "SPEAKER_01", "name": GRACE, "confidence": "medium",
                 "evidence": "talks about her compiler"},
            ],
        )

    def test_reply_without_a_speakers_section(self):
        reply = "===TITLE===\nOld style\n===SUMMARY===\n## TL;DR\nShort.\n===TOPICS===\n### a-topic | A Topic\n- fact\n===END===\n"
        title, summary, topic_list, speakers = distill._parse_output(reply)
        self.assertEqual((title, summary), ("Old style", "## TL;DR\nShort."))
        self.assertEqual(topic_list, [("a-topic", "A Topic", "- fact")])
        self.assertEqual(speakers, [])

    def test_speakers_section_naming_nobody(self):
        self.assertEqual(distill._parse_output(SECOND_REPLY)[3], [])

    def test_speaker_lines(self):
        reply = """===SPEAKERS===
SPEAKER_00 | Ada Lovelace | high | addressed by name | twice
- SPEAKER_01 | "Grace Hopper" | Medium | says she wrote the compiler
* `SPEAKER_02` | **Alan Turing** | HIGH
SPEAKER_03 | unknown | high | no idea who
SPEAKER_04 | Edsger Dijkstra | low | a guess
SPEAKER_00 | Barbara Liskov | high | a second line for the same label
SPEAKER_05 | SPEAKER_06 | high | a label is not a name
Speaker 7 | Barbara Liskov | high | not a label
SPEAKER_08 | Name: With Colon | high | could not be a line prefix
SPEAKER_09 | Katherine Johnson
SPEAKER_10 | | high | blank name
- none
The speakers are already named.
===SUMMARY===
s
===TOPICS===
===END==="""
        self.assertEqual(
            distill._parse_output(reply)[3],
            [
                {"label": "SPEAKER_00", "name": ADA, "confidence": "high",
                 "evidence": "addressed by name | twice"},
                {"label": "SPEAKER_01", "name": GRACE, "confidence": "medium",
                 "evidence": "says she wrote the compiler"},
                {"label": "SPEAKER_02", "name": "Alan Turing", "confidence": "high", "evidence": ""},
            ],
        )

    def test_sections_may_come_in_any_order_with_text_around_them(self):
        reply = (
            "Sure, here it is.\n===TOPICS===\n### a-topic | A Topic\n- fact\n"
            "===SUMMARY===\nThe summary.\n===TITLE===\n\n  \"## Quoted title\"\nignored second line\n"
            "===END===\nThanks!"
        )
        title, summary, topic_list, _ = distill._parse_output(reply)
        self.assertEqual(title, "Quoted title")
        self.assertEqual(summary, "The summary.")
        self.assertEqual(topic_list, [("a-topic", "A Topic", "- fact")])

    def test_no_title_section(self):
        self.assertEqual(distill._parse_output("===SUMMARY===\ns\n===TOPICS===\n===END===")[0], "")

    def test_no_topics_is_fine_but_the_section_must_be_there(self):
        self.assertEqual(distill._parse_output("===SUMMARY===\ns\n===TOPICS===\n===END===")[2], [])
        with self.assertRaises(RuntimeError):
            distill._parse_output("===TITLE===\nt\n===SUMMARY===\ns\n===END===")

    def test_missing_or_empty_summary_raises(self):
        for reply in ("", "I could not read the transcript.", "===TITLE===\nt\n===TOPICS===\n### a | A\n- x\n===END===",
                      "===SUMMARY===\n   \n===TOPICS===\n### a | A\n- x\n===END==="):
            with self.subTest(reply=reply):
                with self.assertRaises(RuntimeError):
                    distill._parse_output(reply)

    def test_topic_blocks(self):
        reply = """===SUMMARY===
s
===TOPICS===
### Motor Safety! | Motor Safety
- first fact

- second fact
### no-separator-here
- dropped: the heading has no title
### empty-topic | Empty
### nothing-learned | Nothing
- none
### motor-safety | A Later Title
- third fact
===END==="""
        self.assertEqual(
            distill._parse_output(reply)[2],
            # One entry per slug: the repeat is folded in under the first title.
            [("motor-safety", "Motor Safety", "- first fact\n\n- second fact\n- third fact")],
        )


class PromptTests(h.BrainTestCase):
    def test_roster_block(self):
        h.write_people(ROSTER + [{"role": "nameless"}, {"name": "  "}, {"name": "Alan Turing", "aliases": "alan"}])
        self.assertEqual(
            distill._roster_block().split(":\n", 1)[1],
            f"- {ADA} | Planner lead | also heard as: ada, Aida\n- {GRACE} | Compilers\n- Alan Turing | also heard as: alan",
        )
        self.assertEqual(
            distill._roster_names(),
            {"ada lovelace": ADA, "ada": ADA, "aida": ADA, "grace hopper": GRACE, "alan turing": "Alan Turing",
             "alan": "Alan Turing"},
        )

    def test_roster_fallback(self):
        for people in (None, []):
            with self.subTest(people=people):
                if people is not None:
                    h.write_people(people)
                self.assertIn("No roster of known people is configured", distill._roster_block())
                self.assertNotIn("\n- ", distill._roster_block())
                self.assertEqual(distill._roster_names(), {})

    def test_glossary_block(self):
        h.write_glossary([
            {"term": "ExampleMotor", "mishearings": ["example mortar", "ex-motor"], "note": "brushless motor controller"},
            {"term": "Flywheel", "mishearings": "fly wheel"},
            "Gripper",
            {"note": "an entry with no term"},
        ])
        self.assertEqual(
            distill._glossary_block().split(":\n", 1)[1],
            '- ExampleMotor <- "example mortar", "ex-motor" (brushless motor controller)\n'
            '- Flywheel <- "fly wheel"\n'
            "- Gripper",
        )

    def test_glossary_fallback(self):
        self.assertIn("No domain glossary is configured", distill._glossary_block())
        h.write_glossary([])
        self.assertIn("No domain glossary is configured", distill._glossary_block())

    def test_topic_index(self):
        self.assertEqual(distill._topic_index(), "(none yet)")
        h.write_topic("motor-safety", "Motor Safety")
        (config.TOPICS_DIR / "untitled-note.md").write_text("no heading\n", encoding="utf-8")
        self.assertEqual(distill._topic_index(), "- motor-safety | Motor Safety\n- untitled-note | untitled-note")

    def test_the_prompt_carries_roster_glossary_participants_topics_and_transcript(self):
        h.write_people(ROSTER)
        h.write_glossary([{"term": "ExampleMotor", "mishearings": ["example mortar"]}])
        h.write_topic("motor-safety", "Motor Safety")
        path = h.write_conversation(CONV, participants=[ADA, "Alan Turing"], transcript=TRANSCRIPT)
        with claude_says(REPLY) as claude:
            distill.distill_file(path)
        (prompt,) = claude.call_args.args
        self.assertIn(f"- {ADA} | Planner lead | also heard as: ada, Aida", prompt)
        self.assertIn('- ExampleMotor <- "example mortar"', prompt)
        self.assertIn(f"Participants in this conversation: {ADA}, Alan Turing\n", prompt)
        self.assertIn("- motor-safety | Motor Safety\n", prompt)
        self.assertTrue(prompt.endswith(f"RAW TRANSCRIPT:\n{TRANSCRIPT}\n"))
        self.assertNotIn("{", prompt.split("RAW TRANSCRIPT:")[0])  # every placeholder was filled

    def test_the_prompt_without_roster_glossary_participants_or_topics(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        with claude_says(REPLY) as claude:
            distill.distill_file(path)
        (prompt,) = claude.call_args.args
        self.assertIn("No roster of known people is configured", prompt)
        self.assertIn("No domain glossary is configured", prompt)
        self.assertIn("Participants in this conversation: unknown\n", prompt)
        self.assertIn("\n(none yet)\n", prompt)

    def test_a_redistill_is_given_the_raw_transcript_not_the_old_summary(self):
        h.write_people(ROSTER)
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        with claude_says(REPLY):
            distill.distill_file(path)
        with claude_says(SECOND_REPLY) as claude:
            distill.distill_file(path)
        (prompt,) = claude.call_args.args
        self.assertNotIn("has no owner, so Ada takes it", prompt)
        self.assertNotIn(distill.SUMMARY_MARK, prompt)
        self.assertTrue(prompt.endswith(f"{ADA}: I can take it this week\n\n"))


class DistillFileTests(h.BrainTestCase):
    def setUp(self):
        super().setUp()
        h.write_people(ROSTER)

    def distill(self, path, reply=REPLY):
        with claude_says(reply) as claude:
            result = distill.distill_file(path)
        self.assertEqual(claude.call_count, 1)
        return result

    def test_frontmatter_body_and_result(self):
        path = h.write_conversation(CONV, title="untitled", transcript=TRANSCRIPT, diarized=True)
        result = self.distill(path)
        self.assertEqual(
            result,
            {
                "title": "Planner budget ownership",
                "summary": SUMMARY,
                "topics": ["planner-budget", "motor-safety"],
                "speakers": {"SPEAKER_00": ADA},
            },
        )
        self.assertEqual(
            h.frontmatter_of(path),
            {
                "date": "2026-03-01 09:00",
                # Both identified speakers, spelled as in the roster ("Ada" is an alias).
                "participants": [ADA, GRACE],
                "title": "Planner budget ownership",
                "diarized": True,
                "distilled": True,
                "topics": ["planner-budget", "motor-safety"],
                "speakers": {"SPEAKER_00": ADA},  # only the high-confidence one
            },
        )
        self.assertEqual(
            path.read_text(encoding="utf-8").split("---\n", 2)[2],
            f"{distill.SUMMARY_MARK}\n{SUMMARY}\n\n{distill.RAW_MARK}\n"
            f"{ADA}: so the planner budget is the real problem\n"
            # Medium confidence: named as a participant, not written into the transcript.
            "SPEAKER_01: right Ada, and nobody owns it, SPEAKER_00: is what the tool calls you\n"
            f"{ADA}: I can take it this week\n",
        )

    def test_topic_notes_are_created_and_appended_to(self):
        h.write_topic("planner-budget", "Planner Budget", [(EARLIER, "Kickoff", "- The budget is 40 ms.")])
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        self.distill(path)
        self.assertEqual(
            topic_text("planner-budget"),
            f"# Planner Budget\n\n{h.TOPIC_INTRO}\n\n"
            f"## From: Kickoff (2026-02-10 15:00) — [[{EARLIER}]]\n- The budget is 40 ms.\n"
            f"\n## From: Planner budget ownership (2026-03-01 09:00) — [[{CONV}]]\n"
            "- Ada Lovelace owns the planner budget.\n",
        )
        self.assertEqual(
            topic_text("motor-safety"),
            f"# Motor Safety\n\n{h.TOPIC_INTRO}\n"
            f"\n## From: Planner budget ownership (2026-03-01 09:00) — [[{CONV}]]\n"
            "- The lock is enforced at the listener.\n",
        )

    def test_everything_is_indexed(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        self.distill(path)
        rows = index._connect().open_table(config.LANCE_TABLE).to_arrow().to_pylist()
        self.assertEqual(
            sorted((r["kind"], r["section"], r["source"]) for r in rows),
            [
                ("conversation", "summary", CONV),
                ("conversation", "transcript", CONV),
                ("topic", "topic", "motor-safety"),
                ("topic", "topic", "planner-budget"),
            ],
        )
        summary = next(r for r in rows if r["section"] == "summary")
        self.assertEqual(summary["title"], "Planner budget ownership")
        self.assertEqual(summary["participants"], f"{ADA}, {GRACE}")
        self.assertEqual(summary["topics"], "planner-budget, motor-safety")
        for query, slug in (("Ada Lovelace owns the planner budget", "planner-budget"),
                            ("the lock is enforced at the listener", "motor-safety")):
            self.assertEqual(index.search(query, 1, mode="vector", kind="topic")[0]["source"], slug)
        hits = index.search("planner budget", 5, topic="motor-safety", kind="conversation")
        self.assertEqual({r["source"] for r in hits}, {CONV})

    def test_without_a_title_in_the_reply_the_old_title_stays(self):
        path = h.write_conversation(CONV, title="My own title", transcript=TRANSCRIPT)
        result = self.distill(path, REPLY.replace("===TITLE===\nPlanner budget ownership\n", ""))
        self.assertEqual(result["title"], "My own title")
        self.assertEqual(h.frontmatter_of(path)["title"], "My own title")
        self.assertIn(f"## From: My own title (2026-03-01 09:00) — [[{CONV}]]", topic_text("planner-budget"))

    def test_participants_already_listed_are_not_repeated(self):
        path = h.write_conversation(CONV, participants=["ada", "Alan Turing"], transcript=TRANSCRIPT)
        self.distill(path)
        # "ada" is the roster's alias for Ada Lovelace, who is therefore already there.
        self.assertEqual(h.frontmatter_of(path)["participants"], ["ada", "Alan Turing", GRACE])

    def test_a_name_not_in_the_roster_is_kept_as_written(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        self.distill(path, REPLY.replace("SPEAKER_00 | Ada |", "SPEAKER_00 | Barbara Liskov |"))
        fm = h.frontmatter_of(path)
        self.assertEqual(fm["participants"], ["Barbara Liskov", GRACE])
        self.assertEqual(fm["speakers"], {"SPEAKER_00": "Barbara Liskov"})

    def test_auto_relabel_can_be_turned_off(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        with mock.patch.object(config, "DISTILL_AUTO_RELABEL", False):
            result = self.distill(path)
        self.assertEqual(result["speakers"], {})
        fm = h.frontmatter_of(path)
        self.assertNotIn("speakers", fm)
        self.assertEqual(fm["participants"], [ADA, GRACE])  # still known to have been there
        self.assertTrue(path.read_text(encoding="utf-8").endswith(f"{distill.RAW_MARK}\n{TRANSCRIPT}"))

    def test_a_label_somebody_already_named_is_left_alone(self):
        path = h.write_conversation(
            CONV, participants=["Edsger Dijkstra"], speakers={"SPEAKER_00": "Edsger Dijkstra"}, transcript=TRANSCRIPT
        )
        result = self.distill(path)
        self.assertEqual(result["speakers"], {})
        self.assertEqual(h.frontmatter_of(path)["speakers"], {"SPEAKER_00": "Edsger Dijkstra"})
        self.assertTrue(path.read_text(encoding="utf-8").endswith(f"{distill.RAW_MARK}\n{TRANSCRIPT}"))

    def test_a_confident_label_that_is_not_in_the_transcript_is_not_recorded(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        result = self.distill(path, REPLY.replace("SPEAKER_00 | Ada |", "SPEAKER_05 | Ada |"))
        self.assertEqual(result["speakers"], {})
        self.assertNotIn("speakers", h.frontmatter_of(path))

    def test_redistilling_replaces_the_summary(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        self.distill(path)
        result = self.distill(path, SECOND_REPLY)
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count(distill.SUMMARY_MARK), 1)
        self.assertEqual(text.count(distill.RAW_MARK), 1)
        self.assertIn("A corrected summary.", text)
        self.assertNotIn("has no owner, so Ada takes it", text)
        self.assertEqual(result["title"], "Planner budget, second pass")
        # The transcript, relabelled by the first pass, comes through unchanged.
        self.assertTrue(text.endswith(
            f"{distill.RAW_MARK}\n{ADA}: so the planner budget is the real problem\n"
            "SPEAKER_01: right Ada, and nobody owns it, SPEAKER_00: is what the tool calls you\n"
            f"{ADA}: I can take it this week\n"
        ))
        fm = h.frontmatter_of(path)
        self.assertEqual(fm["speakers"], {"SPEAKER_00": ADA})
        self.assertEqual(fm["participants"], [ADA, GRACE])

    def test_redistilling_replaces_only_this_conversations_topic_entries(self):
        earlier = (EARLIER, "Kickoff", "- The budget is 40 ms.\n- Nobody owns it yet.")
        followup = (FOLLOWUP, "Follow-up", "- The budget was cut to 30 ms.")
        h.write_topic("planner-budget", "Planner Budget", [earlier])
        path = h.write_conversation(CONV, topics=["hand-added"], transcript=TRANSCRIPT)
        self.distill(path)
        # Other conversations file under the same topics afterwards, so this one's
        # entry sits between theirs in one note and ahead of theirs in the other.
        for slug in ("planner-budget", "motor-safety"):
            with (config.TOPICS_DIR / f"{slug}.md").open("a", encoding="utf-8") as note:
                note.write("\n" + h.topic_entry(*followup))
        self.assertEqual(
            [topics._entry_conv_id(e) for e in topics._split_note(topic_text("planner-budget"))[1]],
            [EARLIER, CONV, FOLLOWUP],
        )

        result = self.distill(path, SECOND_REPLY)
        self.assertEqual(result["topics"], ["planner-budget", "gripper-calibration"])

        _, entries = topics._split_note(topic_text("planner-budget"))
        self.assertEqual([topics._entry_conv_id(e) for e in entries], [EARLIER, FOLLOWUP, CONV])
        self.assertEqual(entries[0].strip(), h.topic_entry(*earlier).strip())
        self.assertEqual(entries[1].strip(), h.topic_entry(*followup).strip())
        self.assertEqual(
            entries[2].strip(),
            f"## From: Planner budget, second pass (2026-03-01 09:00) — [[{CONV}]]\n"
            "- The planner budget moved to Grace Hopper.",
        )
        self.assertNotIn("Ada Lovelace owns the planner budget", topic_text("planner-budget"))

        # The topic this conversation no longer feeds keeps the other conversation's entry.
        self.assertEqual(
            topic_text("motor-safety"),
            f"# Motor Safety\n\n{h.TOPIC_INTRO}\n\n{h.topic_entry(*followup)}",
        )
        self.assertIn("Recalibrate the gripper on boot", topic_text("gripper-calibration"))

        # Frontmatter: the stale slug goes, a hand-added one stays.
        self.assertEqual(h.frontmatter_of(path)["topics"], ["hand-added", "planner-budget", "gripper-calibration"])

        # And the index follows the notes.
        self.assertNotIn("enforced at the listener", " ".join(r["text"] for r in topic_rows("motor-safety")))
        self.assertIn("cut to 30 ms", " ".join(r["text"] for r in topic_rows("motor-safety")))
        self.assertIn("moved to Grace Hopper", " ".join(r["text"] for r in topic_rows("planner-budget")))
        self.assertEqual(len(topic_rows("gripper-calibration")), 1)

    def test_redistilling_with_the_same_reply_changes_nothing(self):
        h.write_topic("planner-budget", "Planner Budget", [(EARLIER, "Kickoff", "- The budget is 40 ms.")])
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        self.distill(path)
        conversation, notes = path.read_text(encoding="utf-8"), {
            slug: topic_text(slug) for slug in ("planner-budget", "motor-safety")
        }
        self.distill(path)
        self.distill(path)
        self.assertEqual(path.read_text(encoding="utf-8"), conversation)
        for slug, text in notes.items():
            self.assertEqual(topic_text(slug), text)

    def test_removing_entries_for_one_conversation_only(self):
        mine = (CONV, "Planner", "- mine, first\n- mine, second")
        theirs = (FOLLOWUP, "Follow-up", f"- theirs, mentioning [[{CONV}]] in a bullet")
        other = (EARLIER, "Kickoff", "- a different conversation")
        for slug, entries in (("first", [mine, theirs, other]), ("middle", [theirs, mine, other]),
                              ("last", [theirs, other, mine]), ("twice", [mine, theirs, mine, other]),
                              ("absent", [theirs, other])):
            h.write_topic(slug, slug.title(), entries)
        absent_before = topic_text("absent")

        self.assertEqual(distill._remove_conv_from_topics(CONV), ["first", "last", "middle", "twice"])
        for slug in ("first", "middle", "last", "twice"):
            with self.subTest(note=slug):
                self.assertEqual(
                    topic_text(slug),
                    f"# {slug.title()}\n\n{h.TOPIC_INTRO}\n\n"
                    f"{h.topic_entry(*theirs)}\n{h.topic_entry(*other)}",
                )
        self.assertEqual(topic_text("absent"), absent_before)
        self.assertEqual(distill._remove_conv_from_topics(CONV), [])

    def test_an_entry_whose_title_quotes_this_conversation_is_kept(self):
        quoting = (EARLIER, f"Follow-up to [[{CONV}]]", "- a different conversation")
        h.write_topic("planner-budget", "Planner Budget", [quoting, (CONV, "Planner", "- mine")])
        distill._remove_conv_from_topics(CONV)
        self.assertEqual(
            topic_text("planner-budget"),
            f"# Planner Budget\n\n{h.TOPIC_INTRO}\n\n{h.topic_entry(*quoting)}",
        )

    def test_an_unusable_reply_raises_and_leaves_everything_as_it_was(self):
        h.write_topic("planner-budget", "Planner Budget", [(EARLIER, "Kickoff", "- The budget is 40 ms.")])
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        conversation, note = path.read_bytes(), topic_text("planner-budget")
        for reply in ("Sorry, I can't help with that.", RuntimeError("`claude -p` failed (exit 1)")):
            with self.subTest(reply=reply):
                with claude_says(reply), self.assertRaises(RuntimeError):
                    distill.distill_file(path)
                self.assertEqual(path.read_bytes(), conversation)
                self.assertEqual(topic_text("planner-budget"), note)
                self.assertEqual(distill.find_undistilled(), [path])
        # The lock was released: the next run goes through.
        self.assertEqual(self.distill(path)["title"], "Planner budget ownership")

    def test_distill_all_does_the_undistilled_conversations_only(self):
        first = h.write_conversation(CONV, transcript=TRANSCRIPT)
        second = h.write_conversation(LATER, transcript="SPEAKER_00: one more thing\n")
        done = h.write_conversation(EARLIER, summary="Already distilled.", transcript="SPEAKER_00: hello\n")
        thought = h.write_thought("2026-03-02_0800_thought_lock", "Enforce the lock at the listener")
        untouched = done.read_bytes(), thought.read_bytes()
        self.assertEqual(distill.find_undistilled(), [second, first])  # newest first

        with claude_says(REPLY) as claude:
            self.assertEqual(distill.distill_all(), 2)
            self.assertEqual(claude.call_count, 2)
            self.assertEqual(distill.distill_all(), 0)
            self.assertEqual(claude.call_count, 2)
        self.assertEqual(distill.find_undistilled(), [])
        self.assertEqual((done.read_bytes(), thought.read_bytes()), untouched)
        self.assertIn("nothing to distill", self.brain.output.getvalue())
        # Both conversations fed the same topic: one entry each.
        self.assertEqual(
            [topics._entry_conv_id(e) for e in topics._split_note(topic_text("planner-budget"))[1]],
            [LATER, CONV],
        )

    def test_the_lock_file_lives_in_the_brain(self):
        path = h.write_conversation(CONV, transcript=TRANSCRIPT)
        self.distill(path)
        self.assertTrue((self.root / ".distill.lock").exists())
        self.assertEqual([p.name for p in config.CONVERSATIONS_DIR.iterdir()], [f"{CONV}.md"])  # no temp file left


class SyncFrontmatterTopicsTests(h.BrainTestCase):
    def test_backfills_the_slugs_that_cite_each_conversation(self):
        partly = h.write_conversation(CONV, title="Planner", topics=["zeta-first", "alpha"], transcript=TRANSCRIPT, diarized=True)
        bare = h.write_conversation(EARLIER, title="Kickoff", summary="A summary.", transcript="SPEAKER_00: hello\n")
        complete = h.write_conversation(FOLLOWUP, title="Follow-up", topics=["gamma"], transcript="SPEAKER_00: again\n")
        unlinked = h.write_conversation("2026-01-05_0900_unlinked", title="Unlinked", transcript="SPEAKER_00: alone\n")
        thought = h.write_thought("2026-03-02_0800_thought_lock", "Enforce the lock", tags=["gamma"])
        h.write_topic("alpha", "Alpha", [(CONV, "Planner", "- a"), (EARLIER, "Kickoff", "- b")])
        h.write_topic(
            "beta", "Beta",
            [(EARLIER, "Kickoff", "- c"), (CONV, f"Planner, see [[{FOLLOWUP}]]", "- d"),
             ("2025-12-31_2359_deleted", "A conversation since deleted", "- e")],
            synthesis=f"{topics.SYNTH_START}\n## Current State\n- see [[{unlinked.stem}]]\n{topics.SYNTH_END}",
        )
        h.write_topic("gamma", "Gamma", [(FOLLOWUP, "Follow-up", "- f"), (thought.stem, "Enforce the lock", "- g")])
        bodies = {p: p.read_text(encoding="utf-8").split("---\n", 2)[2] for p in (partly, bare, thought)}
        unchanged = {p: p.read_bytes() for p in (complete, unlinked)}

        result = topics.sync_frontmatter_topics()
        self.assertEqual(result, {"conversations_updated": 3, "total_links": 7})
        # What was there keeps its place; additions follow in alphabetical order.
        self.assertEqual(h.frontmatter_of(partly)["topics"], ["zeta-first", "alpha", "beta"])
        self.assertEqual(h.frontmatter_of(bare)["topics"], ["alpha", "beta"])
        self.assertEqual(h.frontmatter_of(thought)["topics"], ["gamma"])
        for path, body in bodies.items():
            self.assertEqual(path.read_text(encoding="utf-8").split("---\n", 2)[2], body)
        for path, raw in unchanged.items():
            self.assertEqual(path.read_bytes(), raw)
        # The rest of the frontmatter is untouched.
        fm = h.frontmatter_of(partly)
        self.assertEqual((fm["title"], fm["date"], fm["diarized"]), ("Planner", "2026-03-01 09:00", True))
        self.assertTrue(h.frontmatter_of(bare)["distilled"])

        after = {p: p.read_bytes() for p in (partly, bare, complete, unlinked, thought)}
        self.assertEqual(topics.sync_frontmatter_topics(), {"conversations_updated": 0, "total_links": 7})
        for path, raw in after.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_nothing_to_do(self):
        self.assertEqual(topics.sync_frontmatter_topics(), {"conversations_updated": 0, "total_links": 0})
        h.write_conversation(CONV, transcript=TRANSCRIPT)
        h.write_topic("alpha", "Alpha")
        self.assertEqual(topics.sync_frontmatter_topics(), {"conversations_updated": 0, "total_links": 0})

    def test_a_bare_string_topics_field_counts_as_one_topic(self):
        path = h.write_conversation(CONV, topics="alpha", transcript=TRANSCRIPT)
        h.write_topic("alpha", "Alpha", [(CONV, "Planner", "- a")])
        h.write_topic("beta", "Beta", [(CONV, "Planner", "- b")])
        topics.sync_frontmatter_topics()
        self.assertEqual(h.frontmatter_of(path)["topics"], ["alpha", "beta"])

    def test_the_claude_cli_is_not_used(self):
        h.write_conversation(CONV, transcript=TRANSCRIPT)
        h.write_topic("alpha", "Alpha", [(CONV, "Planner", "- a")])
        with claude_says(AssertionError("no model call expected")) as claude:
            topics.sync_frontmatter_topics()
        claude.assert_not_called()


class AuditTopicsTests(h.BrainTestCase):
    def entries(self, count: int, prefix: str = "note"):
        return [(f"2026-01-{i + 1:02d}_0900_{prefix}{i}", f"Talk {i}", f"- fact {i}") for i in range(count)]

    def test_empty(self):
        self.assertEqual(
            topics.audit_topics(),
            {"total": 0, "singletons": [], "large": [], "synthesized": 0, "similar_pairs": []},
        )

    def test_report(self):
        h.write_topic("motor-safety", "Motor Safety", self.entries(6))
        h.write_topic("motor-safety-lock", "Motor Safety Lock", self.entries(5))
        h.write_topic("conveyor-belt", "Conveyor Belt", self.entries(2))
        h.write_topic("conveyor-belt-budget", "Conveyor Belt Budget", self.entries(4))
        h.write_topic("gripper", "Gripper", self.entries(1))
        h.write_topic("empty-note", "Empty Note")
        with claude_says(SYNTHESIS):
            topics.synthesize_topic("motor-safety")

        report = topics.audit_topics()
        self.assertEqual(report["total"], 6)
        self.assertEqual(report["singletons"], ["empty-note", "gripper"])
        self.assertEqual(
            report["large"],
            [
                {"slug": "motor-safety", "entries": 6, "synthesized": True, "stale": False},
                {"slug": "motor-safety-lock", "entries": 5, "synthesized": False, "stale": False},
            ],
        )
        self.assertEqual(report["synthesized"], 1)
        self.assertEqual(
            [(p["a"], p["b"]) for p in report["similar_pairs"]],
            [("conveyor-belt", "conveyor-belt-budget"), ("motor-safety", "motor-safety-lock")],
        )
        for pair in report["similar_pairs"]:
            self.assertAlmostEqual(pair["similarity"], 2 / 3)

    def test_similar_pairs_are_ranked_and_need_half_their_words_in_common(self):
        for slug in ("motor-safety", "safety-motor", "motor-safety-lock-design", "motor", "gripper-design"):
            h.write_topic(slug, slug)
        pairs = [(p["a"], p["b"], round(p["similarity"], 2)) for p in topics.audit_topics()["similar_pairs"]]
        self.assertEqual(
            pairs,
            [
                ("motor-safety", "safety-motor", 1.0),  # same words, another order
                ("motor", "motor-safety", 0.5),
                ("motor", "safety-motor", 0.5),
                ("motor-safety", "motor-safety-lock-design", 0.5),
                ("motor-safety-lock-design", "safety-motor", 0.5),
            ],
        )

    def test_a_synthesis_goes_stale_when_the_log_changes(self):
        path = h.write_topic("motor-safety", "Motor Safety", self.entries(5))
        with claude_says(SYNTHESIS):
            topics.synthesize_topic("motor-safety")
        self.assertFalse(topics.audit_topics()["large"][0]["stale"])

        fresh = path.read_text(encoding="utf-8")
        path.write_text(fresh.replace("- fact 2", "- fact 2, since corrected"), encoding="utf-8")
        self.assertTrue(topics.audit_topics()["large"][0]["stale"])  # same count, different log

        path.write_text(fresh, encoding="utf-8")
        self.assertFalse(topics.audit_topics()["large"][0]["stale"])
        distill._append_topic("motor-safety", "Motor Safety", "- a sixth fact", CONV, "Planner", "2026-03-01 09:00")
        self.assertEqual(
            topics.audit_topics()["large"],
            [{"slug": "motor-safety", "entries": 6, "synthesized": True, "stale": True}],
        )

    def test_it_only_reads(self):
        path = h.write_topic("motor-safety", "Motor Safety", self.entries(6))
        before = path.read_bytes()
        with claude_says(AssertionError("no model call expected")) as claude:
            topics.audit_topics()
        claude.assert_not_called()
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse((self.root / ".distill.lock").exists())


class MergeTopicsTests(h.BrainTestCase):
    SHARED = "2026-01-10_0900_shared"
    ONLY_OLD = "2026-01-20_0900_only-old"
    ONLY_TARGET = "2026-01-30_0900_only-target"
    ELSEWHERE = "2026-02-05_0900_elsewhere"

    def setUp(self):
        super().setUp()
        self.old = h.write_topic(
            "motor-lock", "Motor Lock",
            [(self.SHARED, "Shared talk", "- the lock is in the listener\n- only the old note says this"),
             (self.ONLY_OLD, "Old talk", "- firmware ships next sprint")],
            synthesis=f"{topics.SYNTH_START}\n## Current State\n- an old synthesis\n\n## Open Threads\n- none\n{topics.SYNTH_END}",
        )
        self.target = h.write_topic(
            "motor-safety", "Motor Safety",
            [(self.SHARED, "Shared talk", "- the lock is in the listener\n- only the target says this"),
             (self.ONLY_TARGET, "Target talk", "- e-stop cuts power")],
        )
        self.convs = {
            self.SHARED: h.write_conversation(self.SHARED, topics=["motor-lock", "motor-safety"], transcript="SPEAKER_00: a\n"),
            self.ONLY_OLD: h.write_conversation(self.ONLY_OLD, topics=["first", "motor-lock", "last"], transcript="SPEAKER_00: b\n"),
            self.ONLY_TARGET: h.write_conversation(self.ONLY_TARGET, topics=["motor-safety"], transcript="SPEAKER_00: c\n"),
            self.ELSEWHERE: h.write_conversation(self.ELSEWHERE, topics=["gripper"], transcript="SPEAKER_00: d\n"),
        }
        index.reindex_all()

    def test_merge(self):
        untouched = {cid: self.convs[cid].read_bytes() for cid in (self.ONLY_TARGET, self.ELSEWHERE)}
        result = topics.merge_topics("motor-lock", "motor-safety")
        self.assertEqual(
            result,
            {"moved_entries": 1, "folded_entries": 1, "conversations_updated": 2, "target": "motor-safety"},
        )
        self.assertFalse(self.old.exists())
        self.assertEqual(
            self.target.read_text(encoding="utf-8"),
            f"# Motor Safety\n\n{h.TOPIC_INTRO}\n\n"
            # One entry per conversation: the old note's extra line joins the existing entry.
            f"## From: Shared talk (2026-01-10 09:00) — [[{self.SHARED}]]\n"
            "- the lock is in the listener\n- only the target says this\n- only the old note says this\n\n"
            f"## From: Target talk (2026-01-30 09:00) — [[{self.ONLY_TARGET}]]\n- e-stop cuts power\n\n"
            f"## From: Old talk (2026-01-20 09:00) — [[{self.ONLY_OLD}]]\n- firmware ships next sprint\n",
        )
        self.assertNotIn("an old synthesis", self.target.read_text(encoding="utf-8"))

        self.assertEqual(h.frontmatter_of(self.convs[self.SHARED])["topics"], ["motor-safety"])
        self.assertEqual(h.frontmatter_of(self.convs[self.ONLY_OLD])["topics"], ["first", "motor-safety", "last"])
        for cid, raw in untouched.items():
            self.assertEqual(self.convs[cid].read_bytes(), raw)
        self.assertTrue(self.convs[self.ONLY_OLD].read_text(encoding="utf-8").endswith("---\nSPEAKER_00: b\n"))

    def test_the_index_follows(self):
        self.assertEqual(len(topic_rows("motor-lock")), 1)
        topics.merge_topics("motor-lock", "motor-safety")
        self.assertEqual(topic_rows("motor-lock"), [])
        merged = " ".join(r["text"] for r in topic_rows("motor-safety"))
        self.assertIn("firmware ships next sprint", merged)
        self.assertIn("only the old note says this", merged)
        rows = index._connect().open_table(config.LANCE_TABLE).to_arrow().to_pylist()
        filed = {r["source"]: r["topics"] for r in rows if r["kind"] == "conversation"}
        self.assertEqual(
            filed,
            {self.SHARED: "motor-safety", self.ONLY_OLD: "first, motor-safety, last",
             self.ONLY_TARGET: "motor-safety", self.ELSEWHERE: "gripper"},
        )

    def test_the_targets_synthesis_goes_stale(self):
        with claude_says(SYNTHESIS):
            topics.synthesize_topic("motor-safety")
        self.assertFalse(topics._status(self.target)["stale"])
        topics.merge_topics("motor-lock", "motor-safety")
        self.assertEqual(
            topics._status(self.target),
            {"slug": "motor-safety", "entries": 3, "synthesized": True, "stale": True},
        )
        self.assertIn("The lock lives in the listener", self.target.read_text(encoding="utf-8"))  # kept, not dropped

    def test_an_old_note_that_adds_nothing_is_just_deleted(self):
        self.old.write_text(
            f"# Motor Lock\n\n{h.topic_entry(self.SHARED, 'Shared talk', '- the lock is in the listener')}",
            encoding="utf-8",
        )
        before = self.target.read_bytes()
        result = topics.merge_topics("motor-lock", "motor-safety")
        self.assertEqual((result["moved_entries"], result["folded_entries"]), (0, 0))
        self.assertEqual(self.target.read_bytes(), before)
        self.assertFalse(self.old.exists())

    def test_slugs_may_be_given_as_file_names(self):
        result = topics.merge_topics(" motor-lock.md ", "motor-safety.md")
        self.assertEqual(result["target"], "motor-safety")
        self.assertFalse(self.old.exists())

    def test_bad_slugs_change_nothing(self):
        (self.root / "outside.md").write_text("# Outside\n", encoding="utf-8")
        snapshot = {p: p.read_bytes() for p in (self.old, self.target, *self.convs.values())}
        for old, target in (
            ("motor-lock", "motor-lock"),
            ("motor-lock", "no-such-topic"),
            ("no-such-topic", "motor-safety"),
            ("", "motor-safety"),
            ("../outside", "motor-safety"),
            ("motor-lock", "../outside"),
        ):
            with self.subTest(old=old, target=target):
                with self.assertRaises(ValueError):
                    topics.merge_topics(old, target)
        for path, raw in snapshot.items():
            self.assertEqual(path.read_bytes(), raw)
        self.assertTrue((self.root / "outside.md").exists())


class SynthesizeTopicTests(h.BrainTestCase):
    ENTRIES = [
        ("2026-03-05_0900_newest", "Newest talk", "- the lock moved into the listener"),
        ("2026-01-10_0900_oldest", "Oldest talk", "- the lock is in the publisher"),
        ("2026-02-01_0900_middle", "Middle talk", "- the publisher lock drops messages"),
    ]

    def setUp(self):
        super().setUp()
        self.path = h.write_topic("motor-safety", "Motor Safety", self.ENTRIES)
        self.log = "\n\n".join(h.topic_entry(*e).strip() for e in self.ENTRIES)

    def block(self, entries: int, body: str = SYNTHESIS) -> str:
        text = self.path.read_text(encoding="utf-8")
        digest = topics._SYNTH_DIGEST_RE.search(text).group(1)
        return (
            f"{topics.SYNTH_START}\n<!-- synth_entries: {entries} -->\n"
            f"<!-- synth_digest: {digest} -->\n{body}\n{topics.SYNTH_END}"
        )

    def test_writes_the_synthesis_between_the_intro_and_the_log(self):
        with claude_says(f"Here is the synthesis:\n\n{SYNTHESIS}\n```\n") as claude:
            self.assertEqual(topics.synthesize_topic("motor-safety"), self.path)
        self.assertEqual(claude.call_count, 1)
        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            f"# Motor Safety\n\n{h.TOPIC_INTRO}\n\n{self.block(3)}\n\n{self.log}\n",
        )
        self.assertEqual(
            topics._status(self.path),
            {"slug": "motor-safety", "entries": 3, "synthesized": True, "stale": False},
        )

    def test_the_model_is_given_the_log_oldest_first(self):
        with claude_says(SYNTHESIS) as claude:
            topics.synthesize_topic("motor-safety")
        (prompt,) = claude.call_args.args
        self.assertIn('the topic "Motor Safety"', prompt)
        log = prompt.split("TOPIC LOG:\n", 1)[1]
        positions = [log.index(f"[[{conv_id}]]") for conv_id in
                     ("2026-01-10_0900_oldest", "2026-02-01_0900_middle", "2026-03-05_0900_newest")]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("- the publisher lock drops messages", log)
        self.assertNotIn(h.TOPIC_INTRO, log)

    def test_the_synthesis_is_indexed(self):
        with claude_says(SYNTHESIS):
            topics.synthesize_topic("motor-safety")
        (row,) = topic_rows("motor-safety")
        self.assertIn("The lock lives in the listener", row["text"])
        self.assertNotIn("<!--", row["text"])

    def test_resynthesizing_replaces_the_block_and_ignores_the_old_one(self):
        with claude_says(SYNTHESIS):
            topics.synthesize_topic("motor-safety")
        added = ("2026-04-01_0900_added", "Added talk", "- the lock is now firmware")
        with self.path.open("a", encoding="utf-8") as note:
            note.write("\n" + h.topic_entry(*added))
        self.assertTrue(topics._status(self.path)["stale"])

        newer = SYNTHESIS.replace("lives in the listener", "is in firmware")
        with claude_says(newer) as claude:
            topics.synthesize_topic("motor-safety")
        (prompt,) = claude.call_args.args
        self.assertNotIn("lives in the listener", prompt)  # derived from the log alone
        self.assertNotIn("synth_entries", prompt)
        text = self.path.read_text(encoding="utf-8")
        self.assertEqual(text.count(topics.SYNTH_START), 1)
        self.assertEqual(text.count(topics.SYNTH_END), 1)
        self.assertEqual(
            text,
            f"# Motor Safety\n\n{h.TOPIC_INTRO}\n\n{self.block(4, newer)}\n\n{self.log}\n\n{h.topic_entry(*added)}",
        )
        self.assertFalse(topics._status(self.path)["stale"])

    def test_a_note_without_the_intro_line(self):
        self.path.write_text(f"# Motor Safety\n\nSome hand-written context.\n\n{self.log}\n", encoding="utf-8")
        with claude_says(SYNTHESIS):
            topics.synthesize_topic("motor-safety")
        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            f"# Motor Safety\n\nSome hand-written context.\n\n{self.block(3)}\n\n{self.log}\n",
        )

    def test_a_note_without_a_heading_is_titled_by_its_slug(self):
        self.path.write_text(f"{self.log}\n", encoding="utf-8")
        with claude_says(SYNTHESIS) as claude:
            topics.synthesize_topic("motor-safety")
        self.assertIn('the topic "motor-safety"', claude.call_args.args[0])
        self.assertEqual(self.path.read_text(encoding="utf-8"), f"{self.block(3)}\n\n{self.log}\n")

    def test_an_entry_filed_while_the_model_was_working_is_kept(self):
        added = ("2026-04-01_0900_added", "Added talk", "- filed while the model was thinking")

        def slow_model(prompt: str) -> str:
            with self.path.open("a", encoding="utf-8") as note:
                note.write("\n" + h.topic_entry(*added))
            return SYNTHESIS

        with claude_says(slow_model):
            topics.synthesize_topic("motor-safety")
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("- filed while the model was thinking", text)
        self.assertEqual(text.count("## From:"), 4)
        # The synthesis describes the three entries it saw, so it reads as stale.
        self.assertIn("<!-- synth_entries: 3 -->", text)
        self.assertTrue(topics._status(self.path)["stale"])

    def test_an_unusable_reply_raises_and_leaves_the_note_alone(self):
        before = self.path.read_bytes()
        for reply in (
            "I can't summarise this.",
            "## Current State\n- no open threads section",
            f"{SYNTHESIS}\n\n## From: A made-up talk (2026-01-01) — [[2026-01-01_0000_fake]]\n- invented",
            f"## Current State\n- x {topics.SYNTH_END}\n\n## Open Threads\n- none",
            f"## Current State\n{topics.SYNTH_START}\n\n## Open Threads\n- none",
        ):
            with self.subTest(reply=reply):
                with claude_says(reply), self.assertRaises(RuntimeError):
                    topics.synthesize_topic("motor-safety")
                self.assertEqual(self.path.read_bytes(), before)

    def test_nothing_to_synthesize(self):
        h.write_topic("empty-note", "Empty Note")
        with claude_says(SYNTHESIS) as claude:
            for slug in ("empty-note", "no-such-topic", "../outside", ""):
                with self.subTest(slug=slug):
                    with self.assertRaises(ValueError):
                        topics.synthesize_topic(slug)
        claude.assert_not_called()

    def test_an_unterminated_synthesis_block_is_refused(self):
        self.path.write_text(
            f"# Motor Safety\n\n{topics.SYNTH_START}\n## Current State\n- cut off\n\n{self.log}\n", encoding="utf-8"
        )
        before = self.path.read_bytes()
        with claude_says(SYNTHESIS) as claude, self.assertRaises(ValueError):
            topics.synthesize_topic("motor-safety")
        claude.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_synthesize_large_topics(self):
        def entries(count):
            return [(f"2026-01-{i + 1:02d}_0900_talk{i}", f"Talk {i}", f"- fact {i}") for i in range(count)]

        h.write_topic("big-fresh", "Big Fresh", entries(7))
        h.write_topic("big-stale", "Big Stale", entries(5))
        h.write_topic("big-new", "Big New", entries(6))
        with claude_says(SYNTHESIS) as claude:
            topics.synthesize_topic("big-fresh")
            topics.synthesize_topic("big-stale")
            distill._append_topic("big-stale", "Big Stale", "- one more", CONV, "Planner", "2026-03-01 09:00")
            claude.reset_mock()

            # Missing or stale only, biggest first; motor-safety (3 entries) is too small.
            self.assertEqual(topics.synthesize_large_topics(), ["big-new", "big-stale"])
            self.assertEqual(claude.call_count, 2)
            self.assertEqual(topics.synthesize_large_topics(), [])
            self.assertEqual(claude.call_count, 2)

            self.assertEqual(topics.synthesize_large_topics(min_entries=3), ["motor-safety"])
            self.assertEqual(
                topics.synthesize_large_topics(force=True), ["big-fresh", "big-new", "big-stale"]
            )
        self.assertEqual(topics.audit_topics()["synthesized"], 4)


if __name__ == "__main__":
    unittest.main()
