"""Live translation: someone speaks, and a beat later Nur says it in another language.

::

    from eesi import NurClient

    nur = NurClient()

    # This computer's microphone in, Egyptian Arabic out of its headphones.
    async with nur.interpreter("ar-EG", source_language="en", audio=nur.audio.local(echo="off")) as interpreter:
        interpreter.on("transcript.final", lambda event: print("heard:", event.text))
        interpreter.on("response.completed", lambda event: print("said: ", event.text))
        await interpreter.run()

An interpreter never answers, greets or adds anything of its own. It keeps the
speaker's meaning, names and numbers. Languages are BCP 47 codes: ``es``,
``pt-BR``, ``ar`` for Modern Standard Arabic, ``ar-EG`` for Egyptian Arabic as
people there speak it. Leave ``source_language`` out to detect it sentence by
sentence. A sentence already in the target language is left alone, so two
interpreters on one microphone, one into each language, let two people talk.

With headphones, ``echo="off"`` keeps the microphone open while a
translation plays, so the speaker can go on talking. The default ``"auto"``
passes only speech louder than the translation while it plays, as it does for
a character, so quieter words are lost.

Without audio objects, send speech yourself with
:meth:`Interpreter.send_audio` (a phone line, a recording) and take the
translation from ``audio.output.chunk`` events. A browser or a phone should
call EESI over WebRTC with a secret from :meth:`NurClient.translation_secret`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from . import _protocol as wire
from .audio import AudioInput, AudioOutput, Resampler, capture_rate
from .errors import (
    AuthenticationError,
    ConfigurationError,
    RealtimeConnectionError,
    SessionClosedError,
)
from .events import (
    AudioOutputChunk,
    ErrorEvent,
    Event,
    EventBus,
    ResponseCompleted,
    ResponseStarted,
    ResponseTextDelta,
    SessionEnded,
    SessionStarted,
    TranscriptFinal,
)

if TYPE_CHECKING:
    from .client import NurClient

__all__ = ["Interpreter"]

log = logging.getLogger("eesi")

#: A language as the API takes it: a BCP 47 code such as ``es``, ``pt-BR`` or ``ar-EG``.
LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,8}){0,3}$")

#: How long :meth:`Interpreter.run` waits, once the input has run out, for the
#: last translation to finish and play.
FINISH_TIMEOUT_S = 30.0


def checked_language(code: str | None, name: str) -> str | None:
    """*code* if it is a language code, else a :class:`ConfigurationError`."""
    if code is None or (code == "auto" and name == "source_language"):
        return None
    if not isinstance(code, str) or not LANGUAGE_CODE.match(code):
        raise ConfigurationError(
            f"{name} is a language code such as 'es' or 'ar-EG', not {code!r}."
        )
    return code


class Interpreter:
    """A live translation session. Make one with :meth:`NurClient.interpreter`."""

    def __init__(
        self,
        client: NurClient,
        language: str,
        *,
        source_language: str | None = None,
        voice: str | None = None,
        instructions: str | None = None,
        text_only: bool = False,
        audio: Any = None,
        input: AudioInput | None = None,  # noqa: A002 - mirrors the audio pair
        output: AudioOutput | None = None,
        connect_timeout: float = 20.0,
    ) -> None:
        self.client = client
        self.language = checked_language(language, "language")
        self.source_language = checked_language(source_language, "source_language")
        self.voice = voice
        self.instructions = instructions
        self.text_only = text_only
        if audio is not None:
            input = audio if hasattr(audio, "frames") else input
            output = audio if hasattr(audio, "play") else output
        self.input = input
        self.output = output
        self.events = EventBus()
        #: Whether the organization records this session; show ``disclosure`` when it does.
        self.recorded = False
        self.disclosure: str | None = None
        self.session_id: str | None = None
        self._connect_timeout = connect_timeout
        self._session: dict[str, Any] = {}
        self._ws: Any = None
        self._reader: asyncio.Task[None] | None = None
        self._pump: asyncio.Task[None] | None = None
        self._ready = asyncio.Event()
        self._ended = asyncio.Event()
        self._started_at = time.monotonic()
        self._end: tuple[str, int | None, str | None] | None = None
        self._said: dict[str, str] = {}
        self._resamplers: dict[int, Resampler] = {}
        self._out_resampler = (
            Resampler(wire.OUTPUT_SAMPLE_RATE, output.sample_rate)
            if output is not None and output.sample_rate != wire.OUTPUT_SAMPLE_RATE
            else None
        )

    def __repr__(self) -> str:
        source = self.source_language or "auto"
        return f"Interpreter({source} -> {self.language})"

    async def __aenter__(self) -> Interpreter:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ── lifecycle ────────────────────────────────────────────────────────

    async def start(self) -> Interpreter:
        """Connect, and return once the interpreter is listening."""
        from websockets.asyncio.client import connect
        from websockets.exceptions import InvalidStatus

        voice = await self.client.resolve_voice(self.voice) if self.voice else None
        self._session = self._configuration(voice)
        try:
            self._ws = await connect(
                self._url(),
                additional_headers=self.client._auth_headers(),
                user_agent_header=self.client.user_agent,
                open_timeout=15,
                max_size=16 * 1024 * 1024,
                ping_interval=20,
                ping_timeout=20,
                close_timeout=3,
            )
        except InvalidStatus as error:
            status = error.response.status_code
            if status in (401, 403):
                raise AuthenticationError(
                    f"The gateway refused the API key (HTTP {status}). Check EESI_API_KEY and its organization."
                ) from None
            raise RealtimeConnectionError(
                f"The gateway refused the interpreter (HTTP {status}).",
                kind="unavailable",
            ) from None
        except (OSError, asyncio.TimeoutError) as error:
            raise RealtimeConnectionError(
                f"Could not reach {self.client.realtime_url}: {error}"
            ) from None
        self._started_at = time.monotonic()
        self._reader = asyncio.create_task(self._read(), name="eesi-interpreter")
        ended = asyncio.ensure_future(self._ended.wait())
        ready = asyncio.ensure_future(self._ready.wait())
        await asyncio.wait(
            {ready, ended},
            timeout=self._connect_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        ended.cancel()
        ready.cancel()
        if not self._ready.is_set():
            reason, code, message = self._end or ("timeout", None, None)
            await self.close()
            raise RealtimeConnectionError(
                f"The interpreter closed before it was ready ({message or reason}).",
                code=code,
                kind="at-limit" if code == 1008 else "dropped",
            )
        if self.input is not None:
            self._pump = asyncio.create_task(
                self._listen(), name="eesi-interpreter-mic"
            )
        return self

    async def run(self) -> None:
        """Interpret until the input runs out (and its last translation has
        played) or the session ends. Without an input, until you close it."""
        if self._reader is None:
            await self.start()
        if self._pump is not None:
            ended = asyncio.ensure_future(self._ended.wait())
            await asyncio.wait({self._pump, ended}, return_when=asyncio.FIRST_COMPLETED)
            ended.cancel()
            if not self._ended.is_set():
                await self._finish_speaking()
                await self.close()
        await self._ended.wait()

    async def close(self) -> None:
        """Hang up and end every event stream."""
        if self._pump is not None and not self._pump.done():
            self._pump.cancel()
        self._end = self._end or ("closed", None, None)
        ws = self._ws
        if ws is not None:
            await ws.close(1000, "closed")
        if self._reader is not None:
            await asyncio.gather(self._reader, return_exceptions=True)
        else:
            self._finish()
        for device in {
            id(d): d for d in (self.output, self.input) if d is not None
        }.values():
            close = getattr(device, "close", None)
            if callable(close):
                close()

    # ── what you send ────────────────────────────────────────────────────

    async def send_audio(
        self, pcm: bytes, *, sample_rate: int = wire.INPUT_SAMPLE_RATE
    ) -> None:
        """Speech you capture yourself: PCM16 mono, sent at the pace it was recorded."""
        self._require_live()
        if sample_rate != wire.INPUT_SAMPLE_RATE:
            resampler = self._resamplers.setdefault(
                sample_rate, Resampler(sample_rate, wire.INPUT_SAMPLE_RATE)
            )
            pcm = resampler.process(pcm)
        if pcm:
            await self._send(wire.append_audio(pcm))

    async def translate(self, text: str) -> None:
        """Have *text* interpreted and spoken, as if someone had said it."""
        self._require_live()
        await self._send(wire.user_text(text))
        await self._send({"type": "response.create"})

    async def set_languages(
        self, language: str | None = None, *, source_language: str | None = None
    ) -> None:
        """Interpret into another language, or from another, from the next sentence on.
        ``source_language="auto"`` goes back to detecting it."""
        self._require_live()
        audio: dict[str, Any] = {}
        if language is not None:
            self.language = checked_language(language, "language")
            audio["output"] = {"language": self.language}
        if source_language is not None:
            self.source_language = checked_language(source_language, "source_language")
            audio["input"] = {"language": self.source_language or "auto"}
        if audio:
            await self._send(
                {
                    "type": "session.update",
                    "session": {"type": "translation", "audio": audio},
                }
            )

    # ── what you get ─────────────────────────────────────────────────────

    def on(self, kind: Any = "*", handler: Any = None) -> Any:
        """Subscribe to this interpreter's events; see :class:`eesi.events.EventBus`.

        ``transcript.final`` is what was heard, in the speaker's language;
        ``response.text.delta`` and ``response.completed`` are its translation;
        ``audio.output.chunk`` is the translation spoken, PCM16 at 24 kHz.
        """
        return self.events.on(kind, handler)

    async def wait(
        self,
        kind: str,
        timeout: float | None = None,
        predicate: Callable[[Event], bool] | None = None,
    ) -> Event:
        """The next event of *kind* (``"response.completed"``)."""
        future: asyncio.Future[Event] = asyncio.get_running_loop().create_future()

        def check(event: Event) -> None:
            if not future.done() and (predicate is None or predicate(event)):
                future.set_result(event)

        self.events.on(kind, check)
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            self.events.off(check)

    def __aiter__(self) -> AsyncIterator[Event]:
        return self.events.stream()

    # ── the wire ─────────────────────────────────────────────────────────

    def _url(self) -> str:
        query = {"model": self.client.model, "language": self.language, "source": "sdk"}
        if self.source_language:
            query["source_language"] = self.source_language
        return f"{self.client.realtime_url}/translations?{urlencode(query)}"

    def _configuration(self, voice: str | None) -> dict[str, Any]:
        output: dict[str, Any] = {
            "language": self.language,
            "format": {"type": "audio/pcm", "rate": wire.OUTPUT_SAMPLE_RATE},
        }
        if voice:
            output["voice"] = voice
        session: dict[str, Any] = {
            "type": "translation",
            "audio": {
                "input": {"language": self.source_language or "auto"},
                "output": output,
            },
        }
        if self.instructions:
            session["instructions"] = self.instructions
        if self.text_only:
            session["output_modalities"] = ["text"]
        return session

    async def _read(self) -> None:
        from websockets.exceptions import ConnectionClosed

        ws = self._ws
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    try:
                        await self._handle(event)
                    except Exception:
                        log.exception("handling %s failed", event.get("type"))
        except ConnectionClosed:
            pass
        finally:
            self._finish(ws.close_code, ws.close_reason or None)

    async def _handle(self, event: dict[str, Any]) -> None:
        kind = wire.canonical_type(str(event.get("type") or ""))
        if kind == "session.created":
            await self._send({"type": "session.update", "session": self._session})
        elif kind == "session.updated" and not self._ready.is_set():
            self._ready.set()
            self._emit(
                SessionStarted(
                    model=self.client.model,
                    recorded=self.recorded,
                    disclosure=self.disclosure,
                )
            )
        elif kind == "eesi.recording_disclosure":
            disclosure = event.get("disclosure")
            disclosure = disclosure if isinstance(disclosure, dict) else {}
            self.recorded = disclosure.get("recorded") is True
            self.disclosure = disclosure.get("text") if self.recorded else None
        elif kind == "eesi.session":
            if isinstance(event.get("session_id"), str):
                self.session_id = event["session_id"]
        elif kind == "conversation.item.input_audio_transcription.completed":
            text = event.get("transcript")
            if isinstance(text, str) and text.strip():
                self._emit(
                    TranscriptFinal(text=text.strip(), item_id=event.get("item_id"))
                )
        elif kind == "response.created":
            self._said[wire.response_id_of(event)] = ""
            self._emit(ResponseStarted(response_id=wire.response_id_of(event)))
        elif kind in (
            "response.output_audio_transcript.delta",
            "response.output_text.delta",
        ):
            delta, rid = event.get("delta"), wire.response_id_of(event)
            if isinstance(delta, str) and delta:
                self._said[rid] = self._said.get(rid, "") + delta
                self._emit(ResponseTextDelta(response_id=rid, text=delta))
        elif kind == "response.output_audio.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                pcm = base64.b64decode(delta)
                if self.output is not None:
                    self.output.play(
                        self._out_resampler.process(pcm) if self._out_resampler else pcm
                    )
                self._emit(
                    AudioOutputChunk(
                        response_id=wire.response_id_of(event),
                        pcm=pcm,
                        sample_rate=wire.OUTPUT_SAMPLE_RATE,
                    )
                )
        elif kind == "response.done":
            rid = wire.response_id_of(event)
            text = self._said.pop(rid, "").strip()
            if text:
                self._emit(ResponseCompleted(response_id=rid, text=text))
        elif kind == "error":
            message, code = wire.error_of(event)
            self._emit(ErrorEvent(message=message, code=code))

    async def _listen(self) -> None:
        assert self.input is not None
        rate = capture_rate(self.input)
        resampler = (
            Resampler(rate, wire.INPUT_SAMPLE_RATE)
            if rate != wire.INPUT_SAMPLE_RATE
            else None
        )
        async for frame in self.input.frames():
            if self._ended.is_set():
                return
            if resampler is not None:
                frame = resampler.process(frame)
            if frame:
                await self._send(wire.append_audio(frame))

    async def _finish_speaking(self) -> None:
        """Wait for a translation still being made, then for it to play."""
        deadline = time.monotonic() + FINISH_TIMEOUT_S
        while time.monotonic() < deadline and not self._ended.is_set():
            playing = self.output is not None and self.output.buffered_seconds() > 0
            if not self._said and not playing:
                return
            await asyncio.sleep(0.1)

    async def _send(self, event: dict[str, Any]) -> None:
        from websockets.exceptions import ConnectionClosed

        if self._ws is None:
            return
        try:
            await self._ws.send(json.dumps(event, ensure_ascii=False))
        except ConnectionClosed:
            pass

    def _require_live(self) -> None:
        if self._ended.is_set() or not self._ready.is_set():
            raise SessionClosedError(
                "The interpreter is not running: start() it first, or open another."
            )

    def _emit(self, event: Event) -> None:
        at = round(time.monotonic() - self._started_at, 3)
        self.events.emit(replace(event, at=at, session_id=self.session_id))

    def _finish(self, code: int | None = None, message: str | None = None) -> None:
        if self._ended.is_set():
            return
        reason, _, _ = self._end or (
            "server_closed" if code in (1000, None) else "connection_lost",
            None,
            None,
        )
        self._end = (reason, code, message)
        self._ended.set()
        self._emit(SessionEnded(reason=reason, code=code, message=message))
        self.events.close()
