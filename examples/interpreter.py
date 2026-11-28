"""Live translation on this computer: speak, and hear it in another language.

    pip install "eesi-sdk[audio] @ git+https://github.com/eesi-ai/eesi-sdk-python"
    export EESI_API_KEY=sk-eesi-...
    python examples/interpreter.py ar-EG                 # into Egyptian Arabic, from whatever you speak
    python examples/interpreter.py es --from en          # English into Spanish
    python examples/interpreter.py fr --wav talk.wav     # a recording, spoken into talk.fr.wav

Use headphones: the microphone stays open while a translation plays, so you
can keep talking. Press Ctrl+C to stop.
"""

import argparse
import asyncio
from pathlib import Path

from eesi import NurClient, WavInput, WavOutput


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interpret speech into another language, live."
    )
    parser.add_argument(
        "language", help="the language to interpret into, such as es or ar-EG"
    )
    parser.add_argument(
        "--from", dest="source", help="the language spoken; detected when left out"
    )
    parser.add_argument(
        "--wav", type=Path, help="interpret this recording instead of the microphone"
    )
    parser.add_argument("--voice", help="a voice from your library, such as Nur")
    args = parser.parse_args()

    async with NurClient() as nur:
        if args.wav:
            microphone = WavInput(args.wav, tail=8)
            speaker = WavOutput(args.wav.with_suffix(f".{args.language}.wav"))
        else:
            microphone = speaker = nur.audio.local(echo="off")
        async with nur.interpreter(
            args.language,
            source_language=args.source,
            voice=args.voice,
            input=microphone,
            output=speaker,
        ) as interpreter:
            interpreter.on(
                "transcript.final", lambda event: print(f"heard: {event.text}")
            )
            interpreter.on(
                "response.completed", lambda event: print(f" said: {event.text}\n")
            )
            print(
                f"Interpreting {args.wav or 'the microphone'} into {args.language}.\n"
            )
            await interpreter.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
