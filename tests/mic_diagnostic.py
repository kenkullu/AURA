import numpy as np
import sounddevice as sd

from core.config import load_config


def measure_audio(label, duration, config):
    print(f"\n{label}")
    input("Press ENTER to start recording...")

    audio = sd.rec(
        int(duration * config.audio.sample_rate),
        samplerate=config.audio.sample_rate,
        channels=config.audio.channels,
        dtype="float32",
        device=config.audio.input_device,
    )

    sd.wait()

    audio = np.asarray(audio, dtype=np.float32).flatten()

    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))
    clipping = int(np.sum(np.abs(audio) >= 0.99))

    print(f"RMS: {rms:.6f}")
    print(f"Peak: {peak:.6f}")
    print(f"Clipped samples: {clipping}")


def main():
    config = load_config()

    print("AURA Microphone Diagnostic")
    print("Keep the room quiet for the first recording.")

    measure_audio("1. Background noise (5 seconds)", 5, config)

    print("\nNow speak normally at your usual distance from the microphone.")

    measure_audio("2. Normal speech (5 seconds)", 5, config)


if __name__ == "__main__":
    main()
