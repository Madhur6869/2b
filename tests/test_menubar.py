"""The menubar app's pure helpers, and the promise that it loads nothing heavy."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for _helpers, however this is run

import _helpers as h

from secondbrain import config

try:
    from menubar import app
except ImportError as exc:  # no AppKit / rumps: not a Mac, or not this project's venv
    app, _WHY = None, f"menubar.app cannot be imported here ({exc})"
else:
    _WHY = ""

HEAVY = {"lancedb", "fastembed", "torch", "pyannote", "mlx", "mlx_whisper", "faster_whisper", "onnxruntime"}
LAZY_ONLY = {
    f"secondbrain.{name}" for name in ("index", "ingest", "transcribe", "diarize", "distill", "query", "topics")
}


class FakeKeyEvent:
    """As much of an NSEvent key-down as _hotkey_matches looks at."""

    def __init__(self, chars, flags, repeat=False):
        self._chars, self._flags, self._repeat = chars, flags, repeat

    def isARepeat(self):
        return self._repeat

    def modifierFlags(self):
        return self._flags

    def charactersByApplyingModifiers_(self, modifiers):
        assert modifiers == 0, "the key must be read with no modifiers applied"
        return self._chars


@unittest.skipIf(app is None, _WHY)
class ParseThoughtTests(unittest.TestCase):
    def test_a_number_is_not_a_topic(self):
        self.assertEqual(app._parse_thought("check issue #42"), ("check issue #42", []))
        self.assertEqual(app._parse_thought("#42"), ("#42", []))
        self.assertEqual(app._parse_thought("#1-on-1 notes"), ("#1-on-1 notes", []))
        self.assertEqual(app._parse_thought("price is #1 #winner"), ("price is #1", ["winner"]))

    def test_a_tag_must_start_with_a_letter(self):
        self.assertEqual(app._parse_thought("#_private thing"), ("#_private thing", []))
        self.assertEqual(app._parse_thought("#-dash thing"), ("#-dash thing", []))
        self.assertEqual(app._parse_thought("# alone"), ("# alone", []))

    def test_trailing_and_leading_tags_are_labels(self):
        self.assertEqual(
            app._parse_thought("enforce the lock at the listener #motor-safety"),
            ("enforce the lock at the listener", ["motor-safety"]),
        )
        self.assertEqual(app._parse_thought("#v2-plan ship the new gripper"), ("ship the new gripper", ["v2-plan"]))
        self.assertEqual(
            app._parse_thought("  #a #b  two tags only around text  #c "),
            ("two tags only around text", ["a", "b", "c"]),
        )
        self.assertEqual(app._parse_thought("#motor_safety x"), ("x", ["motor_safety"]))

    def test_a_tag_inside_the_sentence_keeps_its_word(self):
        self.assertEqual(
            app._parse_thought("the #gripper needs work #motor-safety"),
            ("the gripper needs work", ["gripper", "motor-safety"]),
        )

    def test_tags_and_numbers_together(self):
        self.assertEqual(app._parse_thought("#v2-plan and issue #42"), ("and issue #42", ["v2-plan"]))
        self.assertEqual(app._parse_thought("#42 #motor-safety fix"), ("#42 motor-safety fix", ["motor-safety"]))
        # The number ends the thought, so the tag before it is mid-sentence.
        self.assertEqual(
            app._parse_thought("fix the thing #motor-safety #42"),
            ("fix the thing motor-safety #42", ["motor-safety"]),
        )

    def test_tags_are_lowercased_and_not_repeated(self):
        self.assertEqual(app._parse_thought("#Motor-Safety note #motor-safety"), ("note", ["motor-safety"]))

    def test_a_thought_that_is_only_tags_keeps_the_words(self):
        self.assertEqual(app._parse_thought("#motor-safety"), ("motor-safety", ["motor-safety"]))
        self.assertEqual(app._parse_thought("#a #b"), ("a b", ["a", "b"]))

    def test_a_hash_inside_a_word_is_not_a_tag(self):
        self.assertEqual(app._parse_thought("C# is fine and a#b too"), ("C# is fine and a#b too", []))

    def test_nothing_typed(self):
        self.assertEqual(app._parse_thought(""), ("", []))
        self.assertEqual(app._parse_thought("  \n "), ("", []))


@unittest.skipIf(app is None, _WHY)
class HotkeyTests(unittest.TestCase):
    def setUp(self):
        self.cmd = app.AppKit.NSEventModifierFlagCommand
        self.shift = app.AppKit.NSEventModifierFlagShift
        self.ctrl = app.AppKit.NSEventModifierFlagControl
        self.opt = app.AppKit.NSEventModifierFlagOption

    def test_parse(self):
        self.assertEqual(app._parse_hotkey("cmd+shift+r"), (self.cmd | self.shift, "r"))
        self.assertEqual(app._parse_hotkey("ctrl+opt+space"), (self.ctrl | self.opt, " "))
        self.assertEqual(app._parse_hotkey("cmd+1"), (self.cmd, "1"))
        self.assertEqual(app._parse_hotkey(" Cmd + Shift + R "), (self.cmd | self.shift, "r"))

    def test_modifier_aliases(self):
        self.assertEqual(app._parse_hotkey("command+control+option+x"), app._parse_hotkey("cmd+ctrl+opt+x"))
        self.assertEqual(app._parse_hotkey("alt+x"), (self.opt, "x"))

    def test_a_spec_that_would_fire_while_typing_is_refused(self):
        for spec in ("r", "shift+r", "space", ""):
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    app._parse_hotkey(spec)

    def test_a_spec_needs_exactly_one_key(self):
        for spec in ("cmd+shift", "cmd+a+b", "cmd+f12", "cmd+", "cmd+hyper+r"):
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    app._parse_hotkey(spec)

    def test_matches_exactly_these_modifiers_and_this_key(self):
        mask, key = app._parse_hotkey("cmd+shift+r")
        self.assertTrue(app._hotkey_matches(FakeKeyEvent("r", mask), mask, key))
        self.assertTrue(app._hotkey_matches(FakeKeyEvent("R", mask), mask, key))
        self.assertFalse(app._hotkey_matches(FakeKeyEvent("t", mask), mask, key))
        self.assertFalse(app._hotkey_matches(FakeKeyEvent("r", self.cmd), mask, key))  # shift missing
        self.assertFalse(app._hotkey_matches(FakeKeyEvent("r", mask | self.opt), mask, key))  # one too many
        self.assertFalse(app._hotkey_matches(FakeKeyEvent("r", 0), mask, key))

    def test_a_held_key_fires_once(self):
        mask, key = app._parse_hotkey("cmd+shift+r")
        self.assertFalse(app._hotkey_matches(FakeKeyEvent("r", mask, repeat=True), mask, key))

    def test_flags_that_are_not_modifiers_are_ignored(self):
        mask, key = app._parse_hotkey("cmd+shift+r")
        caps_lock, device_bits = 1 << 16, 0x108
        self.assertTrue(app._hotkey_matches(FakeKeyEvent("r", mask | caps_lock | device_bits), mask, key))

    def test_space_and_keys_with_no_character(self):
        mask, key = app._parse_hotkey("ctrl+space")
        self.assertTrue(app._hotkey_matches(FakeKeyEvent(" ", mask), mask, key))
        self.assertFalse(app._hotkey_matches(FakeKeyEvent(None, mask), mask, key))
        self.assertFalse(app._hotkey_matches(FakeKeyEvent("", mask), mask, key))


@unittest.skipIf(app is None, _WHY)
class RecentEntriesTests(h.BrainTestCase):
    def labels(self, count=8):
        return [label for label, _ in app._recent_entries(count)]

    def test_newest_first_with_date_and_title(self):
        old = h.write_conversation("2026-03-01_0900_planner", title="Planner budget", transcript="SPEAKER_00: a")
        new = h.write_thought("2026-04-10_1405_thought_lock", "Enforce the lock", title="Enforce the lock")
        self.assertEqual(
            app._recent_entries(8),
            [("04-10 14:05 — Enforce the lock", new), ("03-01 09:00 — Planner budget", old)],
        )

    def test_count(self):
        for i in range(5):
            h.write_conversation(f"2026-03-0{i + 1}_0900_note{i}", title=f"Note {i}", transcript="SPEAKER_00: a")
        self.assertEqual(self.labels(2), ["03-05 09:00 — Note 4", "03-04 09:00 — Note 3"])
        self.assertEqual(len(self.labels(50)), 5)
        self.assertEqual(self.labels(0), [])
        self.assertEqual(self.labels(-1), [])

    def test_no_conversations(self):
        self.assertEqual(app._recent_entries(8), [])

    def test_a_long_title_is_cut_to_fit_the_menu(self):
        h.write_conversation("2026-03-01_0900_long", title="A very long title that runs on and on and on", transcript="x")
        (label,) = self.labels()
        self.assertEqual(label, "03-01 09:00 — A very long title that runs on an…")
        self.assertEqual(len(label), app.RECENT_LABEL_CHARS)

    def test_untitled(self):
        h.write_conversation("2026-03-01_0900_untitled", title="", transcript="x")
        h.write_conversation("2026-03-02_0900_blank", title="   ", transcript="x")
        self.assertEqual(self.labels(), ["03-02 09:00 — (untitled)", "03-01 09:00 — (untitled)"])

    def test_the_time_comes_from_the_frontmatter_then_the_file_name(self):
        notes = config.CONVERSATIONS_DIR
        (notes / "2026-03-03_0900_parsed.md").write_text("---\ndate: 2026-03-03 17:45:00\ntitle: Parsed date\n---\nx\n")
        (notes / "2026-03-02_0830_nodate.md").write_text("---\ntitle: No date\n---\nx\n")
        (notes / "imported-notes.md").write_text("---\ntitle: No time anywhere\n---\nx\n")
        self.assertEqual(
            sorted(self.labels()),
            ["03-02 08:30 — No date", "03-03 17:45 — Parsed date", "No time anywhere"],
        )

    def test_an_unreadable_file_is_listed_by_its_name(self):
        notes = config.CONVERSATIONS_DIR
        (notes / "2026-03-01_0900_plain.md").write_text("no frontmatter at all\n")
        (notes / "2026-03-02_0900_empty.md").write_text("---\n---\nbody\n")
        (notes / "2026-03-03_0900_badyaml.md").write_text("---\ntitle: [unclosed\n---\nbody\n")
        good = h.write_conversation("2026-03-04_0900_good", title="Good one", transcript="x")
        self.assertEqual(
            self.labels(),
            [
                "03-04 09:00 — Good one",
                "03-03 09:00 — 2026-03-03_0900_badyaml",
                "03-02 09:00 — 2026-03-02_0900_empty",
                "03-01 09:00 — 2026-03-01_0900_plain",
            ],
        )
        self.assertEqual(app._recent_entries(1), [("03-04 09:00 — Good one", good)])
        self.assertEqual(self.brain.output.getvalue().count("unreadable frontmatter"), 3)  # and it says so


@unittest.skipIf(app is None, _WHY)
class NothingHeavyTests(unittest.TestCase):
    def test_importing_the_app_loads_no_model_or_database_library(self):
        # In a fresh interpreter: this process has already imported lancedb for other tests.
        code = "import sys; sys.path.insert(0, sys.argv[1]); import menubar.app; print(' '.join(sorted(sys.modules)))"
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [sys.executable, "-c", code, str(h.REPO_ROOT)],
                capture_output=True, text=True, cwd=cwd, timeout=120,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        loaded = set(proc.stdout.split())
        self.assertLessEqual({"menubar.app", "secondbrain.config", "rumps"}, loaded)  # the import did happen
        self.assertEqual({name for name in loaded if name.split(".")[0] in HEAVY}, set())
        # Nor the project modules that would pull those libraries in.
        self.assertEqual(loaded & LAZY_ONLY, set())


if __name__ == "__main__":
    unittest.main()
