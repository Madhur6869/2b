# Second Brain

A private pipeline that records your desk conversations, transcribes them on-device, stores
them as searchable markdown, and makes them available to Claude Code as context. Audio stays
on your machine. Transcripts go to Claude only for distillation (see Privacy).

```
🎙️ capture  →  📝 transcribe (local Whisper)  →  🗂️ markdown  →  🔎 embeddings/RAG  →  🤖 Claude (via MCP)
```

## Layout

```
second-brain/
  config.yaml           # all settings (model, chunk size, dirs)
  people.example.yaml   # roster template (copy to people.yaml; people.yaml is gitignored)
  glossary.example.yaml # domain-term template (copy to glossary.yaml; gitignored, optional)
  requirements.txt
  setup.sh              # one-time install
  secondbrain/          # the package
    config.py           # shared paths/settings
    util.py             # slugify, timestamps
    capture.py          # mic + system audio -> WAV (via audiotap)
    echo.py             # removes the speaker echo of system audio from the mic
    transcribe.py       # WAV -> text (mlx-whisper on the Apple GPU, local)
    diarize.py          # who-said-what, plus one voice embedding per speaker (pyannote, local)
    voiceprints.py      # enrolled voices; names speakers by voice
    speakers.py         # renames speakers in a stored conversation
    store.py            # text -> markdown conversation file
    index.py            # markdown -> hybrid index in LanceDB (vectors + BM25 full-text)
    ingest.py           # orchestrates transcribe -> diarize -> store -> index
    distill.py          # transcript -> title, summary, topics, speakers + topic notes, via `claude -p`
    topics.py           # audits, merges and synthesizes topic notes
    query.py            # thoughts, topics, action items
    prune.py            # expires audio once it's transcribed, diarized and distilled
    search.py           # result formatting
  bin/
    record              # CLI: record until Ctrl-C, then transcribe+store+index
    ingest              # CLI: (re)ingest an existing WAV
    distill             # CLI: distill whatever isn't distilled yet
    think               # CLI: save a typed thought
    search              # CLI: hybrid search with filters
    voiceprint          # CLI: enroll voices, name speakers by voice
    consolidate-topics  # CLI: audit, merge and synthesize topic notes
    rediarize           # CLI: recover speaker labels on recordings saved without them
    reindex             # CLI: rebuild the search index
    menubar             # launch the macOS menubar app
  menubar/app.py        # rumps menubar app; ingest, distill and thoughts run as child processes
  audiotap/             # Swift helper: mic + system audio, follows device changes (build.sh)
  mcp_server.py         # MCP server exposing the brain to Claude Code and other agents
  conversations/        # one .md per conversation or thought  (your brain)
  topics/               # one living note per topic
  audio/                # raw WAV recordings
  embeddings/           # each recording's speaker voice embeddings
  voiceprints.json      # enrolled voices
  index/                # LanceDB index (vectors + full-text)
```

## Setup (one time)

```bash
git clone git@github.com:Madhur6869/2b.git second-brain
cd second-brain
./setup.sh
```

`setup.sh` creates `.venv`, installs everything, and pre-downloads the Whisper +
embedding models. The private data dirs (`conversations/`, `audio/`, `index/`,
`topics/`, `embeddings/`) are gitignored and created automatically on first run.

Then:

1. **Roster** — copy the template and fill in the people you talk to:
   ```bash
   cp people.example.yaml people.yaml   # people.yaml is gitignored (real names)
   ```
   Optionally do the same for project terms that speech-to-text gets wrong:
   ```bash
   cp glossary.example.yaml glossary.yaml   # gitignored
   ```
2. **HuggingFace token** (for speaker diarization) — put a token in `.hf_token`, and
   accept the model terms at
   <https://huggingface.co/pyannote/speaker-diarization-community-1>:
   ```bash
   echo "hf_xxxxxxxx" > .hf_token         # gitignored
   ```
   To skip diarization instead, set `diarize.enabled: false` in `config.yaml`.
3. **Optional integrations** — only if you enable them in `config.yaml`: Gmail sync needs
   an app password per account in `.gmail_work_app_password` / `.gmail_github_app_password`,
   and Notion sync needs `.notion_token`. All `.*token` / `*app_password*` files are
   gitignored.
4. **Microphone access** — grant your terminal (and/or Python)
   System Settings → Privacy & Security → Microphone.
5. **System audio** — 2B also records what the Mac plays (the other side of a call in
   AirPods), via `audiotap/` (built by `setup.sh`; rebuild with `audiotap/build.sh`). The
   first recording asks to record system audio: allow it, or enable Python later under
   System Settings → Privacy & Security → Screen & System Audio Recording → *System Audio
   Recording Only*. Without it that side is silent and 2B warns after the recording.
   With AirPods as the input, 2B records from the built-in mic instead (`capture.mic`).
   Devices are followed mid-recording (AirPods in/out, a mic unplugged), and on
   speakers the call's echo is removed from the mic so it isn't recorded twice.
6. **Hotkey** (optional) — ⌘⇧R starts and stops a recording from any app once Python is
   allowed under System Settings → Privacy & Security → Accessibility. Without that the
   menubar works as usual and only the hotkey is inactive. `menubar.hotkey` in
   `config.yaml` changes it; `""` turns it off.

> Secrets and private data never get committed — see `.gitignore`. Only the system
> code and the `*.example.yaml` templates live in the repo.

## Daily use

**Menubar (primary):**
```bash
./.venv/bin/python bin/menubar
```
Click **2B** → **Start Recording** (the title becomes a `REC` timer) → **Stop Recording** → it
transcribes, diarizes and indexes in the background, then distills. The "Saved" notification
carries the title the distiller gave it. The hotkey (⌘⇧R) does the same as the menu item.

The menu also has:
- **Add Thought…** — type a thought and save it. `#topic-slug` tags file it under those topics.
- **Recent** — the newest conversations and thoughts. Click one to open its file.
- **Distill Now** — distill whatever is still waiting.

**CLI (fallback):**
```bash
./.venv/bin/python bin/record          # records until Ctrl-C, then prompts title/participants
./.venv/bin/python bin/search "planner latency"
./.venv/bin/python bin/think --topics planner-latency "cache the route graph between replans"
./.venv/bin/python bin/ingest audio/2026-07-16_1430.wav --title "Some chat" --participants "Alex,Priya"
```

## Search

Search is hybrid. Each query runs as a vector search (meaning) and a BM25 full-text search
(exact words: names, part numbers, acronyms) over one LanceDB table, and the two rankings are
fused. It covers conversations (distilled summary and raw transcript), typed thoughts and the
living topic notes. Summaries, topic notes and thoughts rank slightly above raw transcript.

```bash
bin/search "planner latency"                    # hybrid, everything
bin/search "E-stop" --mode fts                  # exact keywords only (--mode vector: meaning only)
bin/search "gripper" --kind topic               # conversation | thought | topic
bin/search "budget" --since 2026-07-01 --participant Priya --topic planner-latency
```

`--until` is the other date bound and `-k` sets how many results come back. `bin/reindex`
rebuilds the index. An index from before hybrid search is rebuilt the next time anything is
indexed; until then, searches are vector-only.

## Speakers and voiceprints

Diarization labels speakers `SPEAKER_00`, `SPEAKER_01`, … and saves one voice embedding per
speaker in `embeddings/` for every recording. The embeddings come from the pyannote pipeline
that does the diarization, so there is no second model. Names get onto speakers three ways:

- **By voice.** Enroll a speaker once and later recordings name that person at ingest:
  ```bash
  bin/voiceprint enroll 2026-07-16_1430_untitled SPEAKER_01 "Priya"   # also relabels that conversation
  bin/voiceprint list                 # enrolled voices and their sample counts
  bin/voiceprint apply --all          # name still-anonymous speakers in past recordings
  bin/voiceprint remove "Priya"
  ```
  A match needs 15 s of speech, a cosine similarity of 0.65 and a 0.08 lead over the next
  closest voice (`voiceprints.*` in `config.yaml`). Short of that the speaker stays
  `SPEAKER_xx`. Enrolling the same person from more recordings steadies the match, and
  because the embeddings are saved it works after the audio has expired.
- **By context.** The distiller names a speaker when the transcript makes clear who it is.
- **By telling it.** The `name_speakers` MCP tool ("speaker 1 was Priya").

## Distillation and topics

Distilling a conversation (`claude -p`, on your subscription) puts a title and a summary at
the top of its file, records its `topics` in the frontmatter, and appends what it learned to
one living note per topic in `topics/`. The menubar distills each recording as soon as it is
ingested (`menubar.auto_distill`). A launchd job (`com.terran.secondbrain.distill`) picks up
anything missed every 15 minutes, and `bin/distill` does the same by hand. Only one distill
runs at a time; a second one waits.

The distiller is given:
- the **roster** (`people.yaml`), to spell names and to work out who each `SPEAKER_xx` is.
  Speakers it identifies join `participants`. Those it is sure of also replace their label
  in the transcript (`distill.auto_relabel_speakers`).
- the **glossary** (`glossary.yaml`, optional): the right spelling of project terms and how
  speech-to-text mishears them.

Topic notes only ever grow, so tidy them now and then:

```bash
bin/consolidate-topics --audit               # sizes, merge candidates, notes needing synthesis (read-only)
bin/consolidate-topics --sync-frontmatter    # copy topic backlinks into conversation frontmatter
bin/consolidate-topics --merge OLD TARGET    # fold one topic note into another
bin/consolidate-topics --synthesize-large    # write a current-state summary above each long note
```

`--synthesize SLUG` does one note. Synthesis also runs through `claude -p`. Run `bin/reindex`
after `--sync-frontmatter` so search sees the new topics.

## Wire it into Claude Code and other agents

Run ONE shared MCP server and point every Claude session at it. Don't register a stdio
server: that starts one copy per session (~160 MB each, because fastembed + lancedb load).
With 51 sessions open on 2026-10-27, that was 8 GB.

```bash
cp com.terran.secondbrain.mcp.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.terran.secondbrain.mcp.plist
claude mcp add --transport http --scope user second-brain http://127.0.0.1:8765/mcp
```

The server runs `mcp_server.py --http`, serves 127.0.0.1 only, and logs to `mcp.log`. After
pulling code changes, restart it with `launchctl kickstart -k gui/$(id -u)/com.terran.secondbrain.mcp`.

Other agents connect to the same URL, so every harness shares one server and one index:

- **Codex** — in `~/.codex/config.toml`:
  ```toml
  [mcp_servers.second-brain]
  url = "http://127.0.0.1:8765/mcp"
  ```
- **Antigravity** — in `~/.gemini/config/mcp_config.json`, under `mcpServers`:
  ```json
  "second-brain": { "serverUrl": "http://127.0.0.1:8765/mcp" }
  ```

The tools:

- `search_conversations` — hybrid search over conversations, thoughts and topic notes, with
  `mode`, `kind`, `since` / `until`, `participant` and `topic` filters.
- `get_conversation` — one conversation, in pages. `summary_only=True` returns only its
  metadata and distilled summary.
- `list_recent_conversations` — newest first, with `since`, `participant` and `topic` filters.
- `list_topics`, `get_topic` — the living topic notes. `list_topics(query)` filters by slug or title.
- `list_action_items` — action items recorded in conversations and thoughts.
- `add_thought` — save a typed thought, optionally filed under topics.
- `who_is` — look someone up in the roster; with no name, list the roster.
- `name_speakers` — put names on a conversation's speakers. `enroll_voiceprints=True` also
  saves their voices, so later recordings name them.

## Configuration

Edit `config.yaml`:
- `whisper.model` — `tiny`/`base`/`small`/`medium`/`large-v3`/`large-v3-turbo` (accuracy vs speed). Default `large-v3-turbo`.
- `embeddings.model` — fastembed model id. Default `BAAI/bge-small-en-v1.5`.
- `embeddings.chunk_size` / `chunk_overlap` — retrieval granularity.
- `voiceprints.match_threshold` / `margin` / `min_seconds` — how sure a voice match must be before a speaker is named.
- `distill.auto_relabel_speakers` — let the distiller replace `SPEAKER_xx` with a name it is sure of. Default `true`.
- `menubar.auto_distill` — distill each recording right after ingest. Default `true`.
- `menubar.hotkey` — global record toggle: modifiers (`cmd`, `shift`, `ctrl`, `opt`) plus one key, e.g. `cmd+shift+r` or `ctrl+opt+r`. `""` turns it off.
- `menubar.recent_count` — entries in the Recent submenu. Default `8`.

## Memory

The menu bar app runs for weeks and holds the only copy of a recording in progress, so it stays
small (~50 MB idle, plus ~800 MB per hour while recording) and never loads a model. Ingest,
distill, quick thoughts and re-index each run as a child process. Ingest (`bin/ingest`) peaks at
several GB and gives all of it back when it exits. Only one ingest runs at a time. To check a
process, use `footprint -p <pid>` or `top -stats pid,mem,cmprs`: `ps` RSS hides GPU and
compressed memory.

## When something breaks

Failures reach you as an alert (ingest, no speaker labels) or a notification at most once a day
(distill). Logs: `menubar.log`, `distill.log`, `prune.log`.

- **Recordings saved without speaker labels:** fix the cause, then `bin/rediarize` lists them and
  `--apply` redoes them. Their audio is kept until then.
- **"Saved (distill failed — will retry)":** the recording is saved and searchable but has no
  title or summary yet. The 15-minute distill job retries it.
- **Distill failing:** `bin/distill` from a shell shows the error. Under launchd, `claude` is found
  by searching nvm; set `distill.claude_bin` in `config.yaml` to pin it.
- **Hotkey does nothing:** `menubar.log` says why at startup. Usually Python lacks Accessibility
  permission: grant it, then restart the menubar
  (`launchctl kickstart -k gui/$(id -u)/com.terran.secondbrain.menubar`).

## Privacy

Audio, transcription, diarization, voiceprints and search all run locally, and voice embeddings
never leave the machine. Distillation sends each transcript, with your roster and glossary, to
Claude through the `claude` CLI on your subscription, and topic synthesis sends the topic note.
To stop that, set `menubar.auto_distill: false` and unload the `com.terran.secondbrain.distill`
agent. The hotkey's Accessibility permission lets the menubar see key presses made in other apps;
it compares each one with the hotkey and keeps nothing. You're in a one-party-consent state, but a
courtesy heads-up to colleagues is polite.
