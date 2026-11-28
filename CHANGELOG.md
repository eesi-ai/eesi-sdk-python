# Changelog

All notable changes to `eesi-sdk` for Python. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package
follows [Semantic Versioning](https://semver.org/). Before 1.0, a minor version
may change public APIs; such changes are listed under **Changed**.

## Unreleased

### Added

- Live translation: `nur.interpreter(language, source_language=..., audio=...)`
  opens an interpreter (someone speaks, Nur says it in `language` a beat
  later), with `send_audio`, `translate(text)`, `set_languages` and the usual
  events (`transcript.final` is what was heard, `response.completed` its
  translation). `nur.translation_secret(...)` mints a secret a browser or an
  app opens one interpreter with over WebRTC; its `join` carries ICE servers
  whose relay credentials end with the call when you pass `max_duration`.

- Remote MCP servers: `McpServer(url, label=..., allowed_tools=...,
  authorization=...)` in a character's `mcp_servers=`. EESI lists the
  server's tools, offers them to the character and runs every call itself;
  the session reports them as events (`mcp.tools.listed`, `mcp.tools.failed`,
  `mcp.call.started`, `mcp.call.completed`, `mcp.call.failed`,
  `mcp.approval.requested`). A tool that changes things waits for the
  player's yes, said out loud or sent with `session.approve_mcp(request_id)`.
  A saved character names its servers by label only; pass them again to
  `load_character(..., mcp_servers=[...])`.

### Removed

- The interaction-failure methods `list_failures`, `get_failure`,
  `update_failure` and `get_failure_scorecard`, with their models
  (`InteractionFailure`, `InteractionFailureList`, `InteractionFailureUpdate`,
  `ScorecardResponse`, `BundleScorecard`, `Notes`). EESI's rule-based failure
  queue was retired: what went wrong in a session is now its review.

### Changed

- With those models gone, the generated status enums are renumbered:
  `PhoneCall.status` is `Status` (was `Status1`), `PhoneNumber.status` is
  `Status1` (was `Status2`) and `VoiceResponse.status` is `Status2` (was
  `Status3`). Code that compares values is unaffected; code that imports these
  generated names must follow them.

### Fixed

- This computer's microphone (`nur.audio.local()`) reached characters and
  interpreters at 1.5 times its speed: its frames are 16 kHz, and they were
  resampled as if they were at its speaker's 24 kHz.

## 0.4.0

### Added

- Nur on the phone. `nur.call(number, instructions=..., greeting=...)` has
  Nur call a number and hold the conversation; `wait_for_call` returns its
  transcript. On the shared EESI line Nur calls only confirmed numbers:
  `verify_phone_number` has the carrier read a six-digit code,
  `confirm_phone_number` enters it, `phone_numbers` and
  `forget_phone_number` list and drop them. `send_text` texts a confirmed
  number from the code line.
- `eesi companion`: Nur phones you when Claude Code or Codex finishes, answers
  questions about the run (what was asked, what the agent said, files,
  commands, lines added and removed, commits today, languages), runs what you
  ask for in the same session and calls back with the result, or with why it
  could not run. `setup` keeps the number, name and key in
  `~/.eesi/companion.json` (readable by you only), `confirm` enters the code,
  `status` shows it all, `call` asks for an update now.
- The code line: `eesi companion listen` runs beside a repository and briefs
  the line with what is running (and its latest steps), what is queued and
  done. Call or text the line it prints to start work or check on it; tasks
  run one after another in one Claude Code or Codex session, and Nur calls or
  texts (`--notify call|text|both`) with each result.
- The `nur-companion` Claude Code plugin, in this repository's marketplace:
  `/plugin marketplace add eesi-ai/eesi-sdk-python`, then
  `/plugin install nur-companion@eesi`; hooks run through a launcher that finds
  the SDK (or fetches it with uv), with `/nur-companion:setup` and
  `/nur-companion:call-me`.

## 0.3.0

### Added

- `character.learn_from_session(event, player_id=...)`: learn a player's
  memories from a client-secret session's `session.ended` webhook, which now
  carries the whole transcript; `input.completed` posts what the player said.
- `MemoryPolicy(rules=...)`: what may be remembered, in your words.
- `eesi`, the Nur SDK, in the same wheel as the REST client:
  `from eesi import NurClient`.
- Characters: persona, traits, speaking style, goals, boundaries, knowledge,
  examples, language and voice; presets `npc`, `multiplayer_npc`, `companion`,
  `storyteller`, `support_agent` and `assistant`; save, load and clone as JSON.
- Voices by built-in name, by id, or described in words (`nur.voice_design`),
  created once in your library and reused by name.
- Realtime sessions on Nur: turn-taking modes (`natural`, `app`,
  `director`), barge-in, resume after a dropped connection, typed events,
  `ask()`, `cue()`, `moment()`, `say()`, `interrupt()` and hangup handling.
- Tools from plain functions, with schemas from type hints and docstrings,
  validation, `allow=` permissions, confirmation, timeouts and long-running
  work (`Started`).
- Live context in named, typed blocks with expiry, throttling and the
  gateway's limits checked before sending.
- Local memory in SQLite: per player, character and namespace; recall by
  relevance, importance and recency; learning after each session; preferences;
  inspection, correction, export, import and erasure.
- Multiplayer: a shared party log across players' sessions, and players bound
  to voices on a shared microphone.
- Client secrets (`character.client_secret`) so browsers and game engines
  connect without your API key, with `lock=` for what the client may not
  change.
- Traces that hold no words by default, per-reply latency, the `python -m eesi`
  command line, and `eesi.testing` scripted players for regression tests.
- `EESIClient.create_realtime_client_secret` in the REST client.
- A server control channel for client secrets (`control=True`,
  `character.control(secret)`): the server steers a session a client opened,
  without relaying audio. `secret.join` is what to send the client, in the
  form the TypeScript SDK's `joinSession` takes.
- `Room`: several microphones mixed into one conversation, each turn
  attributed to the player who was loudest.
- Languages: pin a character or a session to one language (greeting
  included), or answer each player in a group in their own.
- Speaking first: `when()` triggers on live state and `Proactive` idle
  check-ins, decided out of band and spoken only when worth it.
