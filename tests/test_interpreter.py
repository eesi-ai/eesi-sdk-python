"""Live translation against the fake gateway: what the interpreter sends, and
what it makes of the gateway's events. Nothing here hears or speaks."""

from __future__ import annotations

import asyncio
import base64
import json
import wave
from urllib.parse import parse_qs, urlsplit

import pytest
from conftest import FakeAPI, SpeakerAndMicrophone, run_async
from eesi import ConfigurationError, NurClient, WavInput
from eesi.audio import PlayoutClock
from fake_gateway import FakeGateway


class Speaker:
    sample_rate = 24_000

    def __init__(self) -> None:
        self.played = b""
        self.clock = PlayoutClock(self.sample_rate)

    def play(self, pcm: bytes) -> None:
        self.played += pcm

    def flush(self) -> None:
        pass

    def buffered_seconds(self) -> float:
        return 0.0


def client(gateway: FakeGateway, api: FakeAPI) -> NurClient:
    return NurClient(
        api_key="sk-eesi-test", base_url=gateway.base_url, transport=api.transport
    )


@run_async
async def test_an_interpreter_says_what_it_heard_in_another_language(api):
    speaker = Speaker()
    async with FakeGateway() as gateway:
        nur = client(gateway, api)
        async with nur.interpreter(
            "ar-EG", source_language="en", voice="Atlas", output=speaker
        ) as interpreter:
            heard = []
            interpreter.on("transcript.final", lambda event: heard.append(event.text))
            path = urlsplit(gateway.paths[0])
            assert path.path == "/v1/realtime/translations"
            assert parse_qs(path.query) == {
                "model": ["nur-v1"],
                "language": ["ar-EG"],
                "source": ["sdk"],
                "source_language": ["en"],
            }
            session = gateway.of_type("session.update")[0]["session"]
            assert session["type"] == "translation"
            assert session["audio"]["input"] == {"language": "en"}
            assert session["audio"]["output"]["language"] == "ar-EG"
            assert session["audio"]["output"]["voice"] == "ev_atlas001"

            await gateway.send(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "item_1",
                    "transcript": " Good morning. ",
                }
            )
            said = asyncio.ensure_future(interpreter.wait("response.completed", 5))
            await gateway.send(
                {"type": "response.created", "response": {"id": "resp_1"}}
            )
            # As Nur sends a translation: its words as they come, and one
            # `done` for each sentence, never for the whole reply.
            for kind, text in (
                ("delta", "صباح الخير،"),
                ("done", "صباح الخير،"),
                ("delta", " نشوفك بكرة."),
                ("done", " نشوفك بكرة."),
            ):
                await gateway.send(
                    {
                        "type": f"response.output_audio_transcript.{kind}",
                        "response_id": "resp_1",
                        "delta" if kind == "delta" else "transcript": text,
                    }
                )
            await gateway.send(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "resp_1",
                    "delta": base64.b64encode(b"\x01\x00" * 480).decode(),
                }
            )
            await gateway.send({"type": "response.done", "response": {"id": "resp_1"}})
            assert (await said).text == "صباح الخير، نشوفك بكرة."
            assert heard == ["Good morning."]
            assert speaker.played == b"\x01\x00" * 480

            await interpreter.send_audio(b"\x00\x00" * 320)
            await interpreter.translate("See you tomorrow.")
            await interpreter.set_languages("fr", source_language="auto")
            changed = await gateway.wait_for(
                lambda frame: (
                    frame["type"] == "session.update"
                    and "format" not in frame["session"]["audio"].get("output", {})
                )
            )
        assert changed["session"] == {
            "type": "translation",
            "audio": {"output": {"language": "fr"}, "input": {"language": "auto"}},
        }
        kinds = [frame["type"] for frame in gateway.frames]
        assert kinds[1:5] == [
            "input_audio_buffer.append",
            "conversation.item.create",
            "response.create",
            "session.update",
        ]


@run_async
async def test_run_interprets_a_recording_and_hangs_up_when_it_ends(api, tmp_path):
    recording = tmp_path / "talk.wav"
    with wave.open(str(recording), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(b"\x10\x00" * 3_200)
    async with FakeGateway() as gateway:
        interpreter = client(gateway, api).interpreter(
            "es", input=WavInput(recording, tail=0.1)
        )
        ended = []
        interpreter.on("session.ended", lambda event: ended.append(event.reason))
        await asyncio.wait_for(interpreter.run(), 10)
        assert gateway.of_type("input_audio_buffer.append")
        assert ended == ["closed"]


@run_async
async def test_a_local_microphone_is_sent_at_its_own_rate(api):
    """Read at the speaker's 24 kHz, a 16 kHz microphone went out 1.5 times fast."""
    device = SpeakerAndMicrophone(chunks=10)
    async with FakeGateway() as gateway:
        await client(gateway, api).interpreter("es", audio=device).run()
        assert gateway.sent_audio() == device.captured


def test_languages_are_codes():
    nur = NurClient(api_key="sk-eesi-test")
    with pytest.raises(ConfigurationError, match="language code"):
        nur.interpreter("Spanish")
    with pytest.raises(ConfigurationError, match="language code"):
        nur.interpreter("es", source_language="English, mostly")
    assert nur.interpreter("es", source_language="auto").source_language is None


@run_async
async def test_a_translation_secret_opens_the_interpreter_on_a_device(api):
    nur = NurClient(
        api_key="sk-eesi-test", base_url="https://api.example", transport=api.transport
    )
    secret = await nur.translation_secret(
        "ar-SA",
        source_language="en",
        voice="Nur",
        lock=["instructions", "voice"],
        max_duration=1800,
        train=False,
    )
    body = api.secrets[-1]
    assert body["session"] == {
        "type": "translation",
        "audio": {
            "input": {"language": "en"},
            "output": {"language": "ar-SA", "voice": "ev_nur00001"},
        },
    }
    assert body["eesi_lock"] == ["instructions", "voice"]
    assert body["eesi_limits"] == {"max_duration_seconds": 1800}
    assert body["eesi_data"] == {"train": False, "record": True}
    assert (
        secret.join["callsUrl"] == "https://api.example/v1/realtime/translations/calls"
    )
    assert secret.join["token"] == secret.value == "rt_secret"
    assert secret.join["iceServers"] == [{"urls": ["turn:turn.example:3478"]}]
    ice = next(r for r in api.requests if r.url.path == "/v1/realtime/ice-servers")
    assert ice.url.params["seconds"] == "1860", "the secret's wait, then its call"
    assert json.loads(json.dumps(secret.join))  # sent to the device as it is
    assert secret.url.startswith("wss://api.example/v1/realtime/translations?")
