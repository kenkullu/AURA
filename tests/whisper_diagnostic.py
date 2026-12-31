import numpy as np

from audio.stt import SpeechToText


def main():
    stt = SpeechToText()

    print("Loading Whisper Base...")
    stt.load_model()

    print("\nSpeak normally for 5 seconds.")
    input("Press ENTER when ready...")

    audio = stt.record_audio(duration=5)

    segments, info = stt.model.transcribe(
        audio,
        language="en",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    print("\nWhisper segment diagnostics:")
    for segment in segments:
        print({
            "text": segment.text.strip(),
            "no_speech_prob": segment.no_speech_prob,
            "avg_logprob": segment.avg_logprob,
            "compression_ratio": segment.compression_ratio,
        })


if __name__ == "__main__":
    main()
