"""macOS menubar app for the Second Brain.

Records the mic plus system audio and hands the WAV to the ingest pipeline (transcribe ->
store -> index), which runs as a child process. This process stays up for weeks and holds
the only copy of a recording in progress, so nothing heavy may load into it: run in-process,
Whisper, pyannote and the embedder left it holding 13 GB when idle (2026-11-06). Distilling,
saving a quick thought and re-indexing are child processes for the same reason.

Fail-hard philosophy adapted for a long-running UI: recording/ingest actions
CATCH exceptions so a single bad action doesn't kill the app, but they surface
the error to the user via rumps.alert(...) and re-raise on the worker thread /
log the traceback. There are no bare `except: pass` blocks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
import subprocess
import threading
import traceback

import AppKit
import rumps
import yaml
from PyObjCTools import AppHelper

from secondbrain import config, store, util
from secondbrain.capture import Recorder


def _on_main(func, *args):
    """Run an AppKit/UI call on the main thread (safe from worker threads)."""
    AppHelper.callAfter(func, *args)


def _run_bin(tool: str, *args: str) -> str:
    """Run a bin/ tool in its own process and return the last line of its stdout ("" if none).

    Its memory goes back to the OS when it exits, and its crash can't take this process
    down with it. Its stderr, where the logs go, is inherited into menubar.log.
    """
    proc = subprocess.run(
        [sys.executable, str(config.ROOT / "bin" / tool), *args],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        cwd=config.ROOT,
    )
    lines = proc.stdout.strip().splitlines()
    return lines[-1] if lines else ""


# Plain-text titles: emoji glyphs render as a "tofu" box on some menu-bar setups,
# making the item impossible to find. Text always renders and is unmistakable.
# The right-side menu bar is clear of the notch, so a widening REC timer is fine.
IDLE_TITLE = "2B"


# ---------------------------------------------------------------------- #
# Quick thoughts: "#topic-slug" tags typed inline
# ---------------------------------------------------------------------- #
# A tag starts with a letter: "#42" is an issue number, not a topic.
_SLUG = r"[A-Za-z][A-Za-z0-9_-]*"
_TAG_RE = re.compile(rf"(?:^|\s)#({_SLUG})")
_EDGE_TAGS_RE = re.compile(rf"^\s*(?:#{_SLUG}(?:\s+|$))+|(?:(?:^|\s+)#{_SLUG})+\s*$")


def _parse_thought(raw: str) -> tuple[str, list[str]]:
    """Split a typed thought into (text, topic slugs) using its #topic-slug tags.

    Tags that lead or trail the thought are labels and are dropped from the text. One
    inside the sentence keeps its word and loses only the '#', so the prose still reads.
    """
    topics = list(dict.fromkeys(tag.lower() for tag in _TAG_RE.findall(raw)))
    text = _EDGE_TAGS_RE.sub("", raw).strip() or raw.strip()  # nothing but tags: keep the words
    return re.sub(r"(^|\s)#(?=[A-Za-z])", r"\1", text), topics


# ---------------------------------------------------------------------- #
# Recent conversations
# ---------------------------------------------------------------------- #
RECENT_LABEL_CHARS = 48
_WHEN_RE = re.compile(r"\d{4}-(\d{2}-\d{2})[ T_](\d{2}):?(\d{2})")


def _recent_entries(count: int) -> list[tuple[str, Path]]:
    """(menu label, file) for the `count` newest conversations and thoughts.

    Labels read "MM-DD HH:MM — title". A file whose frontmatter can't be read is listed
    under its filename: one bad file must not take the menu, or app startup, down with it.
    """
    entries = []
    for path in store.list_conversations()[: max(count, 0)]:
        try:
            fm = store.parse_conversation(path)["frontmatter"]
            title, date = fm.get("title"), fm.get("date")
        except (ValueError, AttributeError, yaml.YAMLError) as exc:
            print(f"[menubar] unreadable frontmatter in {path.name}: {exc}", flush=True)
            title, date = path.stem, None
        when = _WHEN_RE.search(str(date or "")) or _WHEN_RE.search(path.name)
        prefix = f"{when[1]} {when[2]}:{when[3]} — " if when else ""
        label = prefix + (str(title or "").strip() or "(untitled)")
        if len(label) > RECENT_LABEL_CHARS:
            label = label[: RECENT_LABEL_CHARS - 1].rstrip() + "…"
        entries.append((label, path))
    return entries


# ---------------------------------------------------------------------- #
# Global hotkey
# ---------------------------------------------------------------------- #
_MODIFIERS = {
    "cmd": AppKit.NSEventModifierFlagCommand,
    "command": AppKit.NSEventModifierFlagCommand,
    "shift": AppKit.NSEventModifierFlagShift,
    "ctrl": AppKit.NSEventModifierFlagControl,
    "control": AppKit.NSEventModifierFlagControl,
    "opt": AppKit.NSEventModifierFlagOption,
    "option": AppKit.NSEventModifierFlagOption,
    "alt": AppKit.NSEventModifierFlagOption,
}
_ALL_MODIFIERS = (
    AppKit.NSEventModifierFlagCommand
    | AppKit.NSEventModifierFlagShift
    | AppKit.NSEventModifierFlagControl
    | AppKit.NSEventModifierFlagOption
)


def _parse_hotkey(spec: str) -> tuple[int, str]:
    """"cmd+shift+r" -> (NSEventModifierFlag mask, key character).

    Raises ValueError unless the spec is modifiers plus exactly one key ("space" or a
    single character) with at least one of cmd/ctrl/opt: a bare or shift-only key would
    fire while typing.
    """
    mask, keys = 0, []
    for token in (t.strip() for t in spec.lower().split("+")):
        if token in _MODIFIERS:
            mask |= _MODIFIERS[token]
        else:
            keys.append(token)
    if len(keys) != 1 or (len(keys[0]) != 1 and keys[0] != "space"):
        raise ValueError(f"hotkey {spec!r} needs exactly one key, e.g. cmd+shift+r")
    if not mask & ~AppKit.NSEventModifierFlagShift:
        raise ValueError(f"hotkey {spec!r} needs cmd, ctrl or opt")
    return mask, " " if keys[0] == "space" else keys[0]


def _hotkey_matches(event, mask: int, key: str) -> bool:
    """Whether a key-down NSEvent is the hotkey: exactly these modifiers, and this key."""
    if event.isARepeat() or event.modifierFlags() & _ALL_MODIFIERS != mask:
        return False
    # The key as typed with no modifiers held, so shift+1 compares as "1" and not "!".
    return (event.charactersByApplyingModifiers_(0) or "").lower() == key


def _accessibility_trusted() -> bool:
    """Whether macOS lets this process see key presses made in other apps."""
    import ctypes
    import ctypes.util

    lib = ctypes.cdll.LoadLibrary(ctypes.util.find_library("ApplicationServices"))
    lib.AXIsProcessTrusted.restype = ctypes.c_bool
    return bool(lib.AXIsProcessTrusted())


class SecondBrainApp(rumps.App):
    def __init__(self):
        super().__init__(IDLE_TITLE, quit_button="Quit")
        # Menu-bar-only app. Left as a regular (Dock) app, macOS 27 opens its menu on the
        # desktop behind another app's full-screen window, so a click seems to do nothing.
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(
            AppKit.NSApplicationActivationPolicyAccessory
        )

        self.recorder: Recorder | None = None
        self.started_at = None
        self.audio_path: Path | None = None
        self._timer: rumps.Timer | None = None
        # Background work in flight, oldest first: token -> the status line it wants.
        self._jobs: dict[object, str] = {}
        self._hotkey_monitors: list = []

        # --- status line (informational; timer shown here, not in the menu bar) ---
        self.status_item = rumps.MenuItem("Idle")  # no callback -> disabled/info

        # --- primary action ---
        self.record_item = rumps.MenuItem(
            "Start Recording", callback=self.on_toggle_record
        )
        self.distill_item = rumps.MenuItem("Distill Now", callback=self.on_distill_now)

        # --- recent conversations ---
        # A fixed pool of items, re-titled on every refresh. rumps keeps each MenuItem it
        # has ever been given a callback for in a class-level table, so building new ones
        # per refresh would grow this process for as long as it runs.
        self.recent_menu = rumps.MenuItem("Recent")
        self._recent_items = [
            rumps.MenuItem("") for _ in range(max(config.MENUBAR_RECENT_COUNT, 0))
        ]
        self._recent_empty = rumps.MenuItem("No conversations yet")

        self.menu = [
            self.status_item,
            self.record_item,
            rumps.MenuItem("Add Thought…", callback=self.on_add_thought),
            None,
            self.recent_menu,
            None,
            self.distill_item,
            rumps.MenuItem("Re-index", callback=self.on_reindex),
            rumps.MenuItem("Open Folder", callback=self.on_open_folder),
        ]
        self._refresh_recent()
        _on_main(self._install_hotkey)  # queued: runs once the event loop is up

    # ------------------------------------------------------------------ #
    # Status line
    # ------------------------------------------------------------------ #
    def _set_job(self, job, label: str | None):
        """Start or relabel a background job's status, or end it (label None). Main thread only."""
        if label is None:
            self._jobs.pop(job, None)
        else:
            self._jobs[job] = label
        self._show_status()

    def _show_status(self):
        """Status line: the newest background job, else Idle. A recording's timer owns it."""
        if self.recorder is not None and self.recorder.is_recording:
            return
        self.status_item.title = next(reversed(self._jobs.values()), "Idle")

    # ------------------------------------------------------------------ #
    # Recording
    # ------------------------------------------------------------------ #
    def on_toggle_record(self, _):
        if self.recorder is not None and self.recorder.is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if self.recorder is not None and self.recorder.is_recording:
            return  # already recording — ignore
        try:
            self.audio_path = config.AUDIO_DIR / (util.stamp(util.now()) + ".wav")
            self.started_at = util.now()
            self.recorder = Recorder(self.audio_path)
            self.recorder.start()
        except Exception as exc:
            self.recorder = None
            rumps.alert("Second Brain", f"Failed to start recording:\n{exc}")
            traceback.print_exc()
            raise

        self.record_item.title = "Stop Recording"
        self.title = "REC 0:00"  # plain text, ticks in the menu bar — unmistakable
        self.status_item.title = "Recording — 0:00"
        self._timer = rumps.Timer(self._tick, 1)
        self._timer.start()

    def _tick(self, _):
        if self.recorder is None or not self.recorder.is_recording:
            return
        failure = self.recorder.failure
        if failure:
            # Capture died: save what we have and say so now, rather than keep showing
            # REC over a recording that has stopped.
            self._stop_recording()
            rumps.alert(
                "Second Brain — recording stopped",
                f"Audio capture stopped unexpectedly:\n{failure}\n\n"
                "What was captured is being saved. Start a new recording to continue.",
            )
            return
        seconds = int(self.recorder.elapsed())
        m, s = divmod(seconds, 60)
        self.title = f"REC {m}:{s:02d}"
        self.status_item.title = f"Recording — {m}:{s:02d}"

    def _stop_recording(self):
        if self.recorder is None or not self.recorder.is_recording:
            return  # not recording — ignore

        if self._timer is not None:
            self._timer.stop()
            self._timer = None

        try:
            self.recorder.stop()
        except Exception as exc:
            rumps.alert("Second Brain", f"Failed to stop recording:\n{exc}")
            traceback.print_exc()
            self.title = IDLE_TITLE
            self.record_item.title = "Start Recording"
            self.recorder = None
            self._show_status()
            raise

        self.title = IDLE_TITLE
        self.record_item.title = "Start Recording"
        recorder, self.recorder = self.recorder, None
        started_at = self.started_at

        # No title/people prompt — save immediately. The timestamp id names the file and
        # the distiller sets a title from the content. Participants are added afterward
        # (the user tells us who was there and we relabel/re-distill).
        self._ingest_async(recorder, "", [], started_at)

    def _ingest_async(self, recorder, title, participants, started_at):
        job = object()
        self._set_job(job, "Processing…")

        def worker():
            try:
                # Mixing + echo removal take seconds per hour of audio: off the UI thread.
                audio_path = recorder.finish()
                if recorder.warnings:
                    # Warn loudly if a source dropped out (don't silently save junk).
                    _on_main(rumps.alert, "Second Brain — audio problem", "\n\n".join(recorder.warnings))
                md_path = Path(_run_bin(
                    "ingest", str(audio_path),
                    "--title", title,
                    "--participants", ",".join(participants),
                    "--at", started_at.isoformat(),
                ))
                labelled = store.parse_conversation(md_path)["frontmatter"]["diarized"]
            except Exception as exc:
                # AppKit UI (alerts/notifications/menu edits) MUST run on the main
                # thread — calling them from this worker crashes with NSWindow errors
                # and hides the real failure. Marshal via AppHelper.callAfter.
                _on_main(self._set_job, job, None)
                _on_main(rumps.alert, "Second Brain", f"Ingest failed:\n{exc}\n\nDetails in menubar.log.")
                traceback.print_exc()
                return
            if config.DIARIZE_ENABLED and not labelled:
                _on_main(
                    rumps.alert,
                    "Second Brain — no speaker labels",
                    f"{md_path.name} was saved without speaker labels because diarization "
                    "failed (reason in menubar.log). Its audio is kept; bin/rediarize --apply "
                    "recovers the labels once that is fixed.",
                )
            _on_main(self._refresh_recent)

            outcome, shown = "Saved", md_path.name
            if config.MENUBAR_AUTO_DISTILL:
                _on_main(self._set_job, job, "Distilling…")
                try:
                    _run_bin("distill", "--file", str(md_path))
                    shown = store.parse_conversation(md_path)["frontmatter"].get("title") or shown
                except Exception:
                    # The recording is saved and searchable either way; it only lacks its
                    # title and summary, which the scheduled distill job will retry.
                    traceback.print_exc()
                    outcome = "Saved (distill failed — will retry)"
                _on_main(self._refresh_recent)
            _on_main(rumps.notification, "Second Brain", outcome, shown)
            _on_main(self._set_job, job, None)

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Quick thought
    # ------------------------------------------------------------------ #
    def on_add_thought(self, _):
        # A menu-bar app has no Dock icon, so its window opens behind the frontmost app
        # and without keyboard focus unless it activates first.
        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
        response = rumps.Window(
            message="Capture a quick thought (optional #topic-slug tags inline):",
            title="Second Brain — Quick Thought",
            ok="Save",
            cancel="Cancel",
            dimensions=(380, 100),
        ).run()
        if not response.clicked:
            return
        text, topics = _parse_thought(str(response.text))
        if not text:
            return

        def worker():
            try:
                # "--" so a thought that starts with a dash isn't read as an option.
                _run_bin("think", "--topics", ",".join(topics), "--", text)
            except Exception as exc:
                _on_main(
                    rumps.alert,
                    "Second Brain",
                    f"The thought was not saved:\n{exc}\n\nDetails in menubar.log. It read:\n\n{text}",
                )
                traceback.print_exc()
                return
            filed = f"Filed under {', '.join(topics)}" if topics else text
            _on_main(rumps.notification, "Second Brain", "Thought saved", filed)
            _on_main(self._refresh_recent)

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Recent conversations
    # ------------------------------------------------------------------ #
    def _refresh_recent(self):
        """Rebuild the Recent submenu from the newest conversation files. Main thread only."""
        entries = _recent_entries(len(self._recent_items))
        # clear() fails on an item that has never had a child: it has no submenu yet.
        if len(self.recent_menu):
            self.recent_menu.clear()
        if not entries:
            self.recent_menu.add(self._recent_empty)
        for item, (label, path) in zip(self._recent_items, entries):
            item.title = label
            item.set_callback(lambda _, path=path: self._open_conversation(path))
            self.recent_menu.add(item)

    def _open_conversation(self, path: Path):
        try:
            subprocess.run(["open", str(path)], check=True)
        except subprocess.CalledProcessError:
            rumps.alert("Second Brain", f"Could not open {path.name}.")
            self._refresh_recent()  # it may have been moved or deleted since the menu was built
            raise

    # ------------------------------------------------------------------ #
    # Global hotkey
    # ------------------------------------------------------------------ #
    def _install_hotkey(self):
        """Toggle recording from any app with config.MENUBAR_HOTKEY. Best-effort: never fatal."""
        spec = config.MENUBAR_HOTKEY
        if not spec:
            return
        try:
            mask, key = _parse_hotkey(spec)
        except ValueError as exc:
            print(f"[menubar] hotkey disabled: {exc}", flush=True)
            return

        def fired(event) -> bool:
            try:
                hit = _hotkey_matches(event, mask, key)
            except Exception:
                # This runs for every key press in every app: fail once, not per keystroke.
                traceback.print_exc()
                self._remove_hotkey()
                return False
            if hit:
                _on_main(self._toggle_from_hotkey)
            return hit

        def on_global(event):  # key presses in other apps; needs Accessibility permission
            fired(event)

        def on_local(event):  # key presses in our own windows; None swallows the event
            return None if fired(event) else event

        key_down = AppKit.NSEventMaskKeyDown
        global_monitor = AppKit.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(key_down, on_global)
        local_monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(key_down, on_local)
        self._hotkey_monitors = [m for m in (global_monitor, local_monitor) if m is not None]
        # Without the permission macOS still hands back a monitor; it just never fires.
        if global_monitor is None or not _accessibility_trusted():
            print(
                f"[menubar] hotkey {spec} is inactive in other apps: allow Python under System "
                "Settings > Privacy & Security > Accessibility, then restart the menubar.",
                flush=True,
            )
        else:
            print(f"[menubar] hotkey {spec} toggles recording", flush=True)

    def _remove_hotkey(self):
        for monitor in self._hotkey_monitors:
            AppKit.NSEvent.removeMonitor_(monitor)
        self._hotkey_monitors = []

    def _toggle_from_hotkey(self):
        # As for a menu click, where rumps logs a raising callback and carries on. Left to
        # propagate from here it would reach the event loop's "unexpected error" panel.
        try:
            self.on_toggle_record(None)
        except Exception:
            traceback.print_exc()

    # ------------------------------------------------------------------ #
    # Distill / folder / index
    # ------------------------------------------------------------------ #
    def on_distill_now(self, _):
        job = object()
        self._set_job(job, "Distilling…")
        self.distill_item.set_callback(None)  # greyed out until this run ends: one at a time

        def finished():
            self._set_job(job, None)
            self.distill_item.set_callback(self.on_distill_now)
            self._refresh_recent()

        def worker():
            try:
                summary = _run_bin("distill")
            except Exception as exc:
                _on_main(finished)
                _on_main(rumps.alert, "Second Brain", f"Distill failed:\n{exc}\n\nDetails in menubar.log.")
                traceback.print_exc()
                return
            _on_main(finished)
            _on_main(rumps.notification, "Second Brain", "Distill complete", summary or "done")

        threading.Thread(target=worker, daemon=True).start()

    def on_open_folder(self, _):
        subprocess.run(["open", str(config.ROOT)], check=True)

    def on_reindex(self, _):
        def worker():
            try:
                total = _run_bin("reindex")
            except Exception as exc:
                _on_main(rumps.alert, "Second Brain", f"Re-index failed:\n{exc}")
                traceback.print_exc()
                return
            _on_main(
                rumps.notification, "Second Brain", "Re-index complete", f"{total} chunks indexed"
            )

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    SecondBrainApp().run()
