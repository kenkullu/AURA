
"""WAV helpers shared by the audit, training and evaluation tools."""

from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


SAMPLE_RATE = 16000

SPLITS = (
    "positive_train",
    "positive_test",
    "negative_train",
    "negative_test",
)


def list_wavs(folder) -> list:
    """Recursively find WAV files in a directory."""

    folder = Path(folder)

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".wav"
    )


def read_wav(path) -> tuple:
    """Return float32 audio shaped [samples, channels] and sample rate."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {path}"
        )

    rate, data = wavfile.read(path)

    if rate <= 0:
        raise ValueError(
            f"Invalid sample rate in {path}: {rate}"
        )

    if data.size == 0:
        raise ValueError(
            f"Empty WAV file: {path}"
        )

    if data.dtype == np.uint8:

        audio = (
            data.astype(np.float32) - 128.0
        ) / 128.0

    elif np.issubdtype(data.dtype, np.signedinteger):

        info = np.iinfo(data.dtype)

        scale = max(abs(info.min), abs(info.max))

        audio = data.astype(np.float32) / float(scale)

    elif np.issubdtype(data.dtype, np.unsignedinteger):

        info = np.iinfo(data.dtype)

        midpoint = (info.max + 1) / 2

        audio = (
            data.astype(np.float32) - midpoint
        ) / midpoint

    elif np.issubdtype(data.dtype, np.floating):

        audio = data.astype(np.float32)

    else:
        raise TypeError(
            f"Unsupported WAV data type: {data.dtype}"
        )

    if not np.all(np.isfinite(audio)):
        raise ValueError(
            f"Audio contains NaN or infinite values: {path}"
        )

    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)

    elif audio.ndim != 2:
        raise ValueError(
            f"Unsupported audio dimensions: {audio.shape}"
        )

    return audio, rate


def load_mono16k(path) -> np.ndarray:
    """Load audio, convert to mono and resample to 16 kHz."""

    audio, rate = read_wav(path)

    # Convert multichannel audio to mono.
    mono = audio.mean(axis=1)

    # Resample using polyphase filtering.
    if rate != SAMPLE_RATE:

        divisor = gcd(rate, SAMPLE_RATE)

        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            rate // divisor,
        )

    mono = mono.astype(np.float32)

    return mono


def trim_silence(
    audio: np.ndarray,
    threshold_db: float = -35.0,
) -> np.ndarray:
    """Remove leading and trailing audio below peak-relative threshold."""

    audio = np.asarray(
        audio,
        dtype=np.float32,
    )

    if audio.size == 0:
        return audio

    if not np.all(np.isfinite(audio)):
        raise ValueError(
            "Audio contains NaN or infinite values."
        )

    if threshold_db >= 0:
        raise ValueError(
            "threshold_db must be negative."
        )

    peak = float(
        np.max(np.abs(audio))
    )

    if peak < 1e-9:
        return audio[:0]

    limit = (
        peak * 10 ** (threshold_db / 20)
    )

    loud = np.flatnonzero(
        np.abs(audio) > limit
    )

    if loud.size == 0:
        return audio[:0]

    return audio[
        loud[0]:loud[-1] + 1
    ]


def calculate_snr_db(
    speech: np.ndarray,
    noise: np.ndarray,
) -> float:
    """Calculate the actual RMS signal-to-noise ratio."""

    speech = np.asarray(
        speech,
        dtype=np.float64,
    )

    noise = np.asarray(
        noise,
        dtype=np.float64,
    )

    if speech.size == 0 or noise.size == 0:
        raise ValueError(
            "Speech and noise must not be empty."
        )

    if speech.shape != noise.shape:
        raise ValueError(
            "Speech and noise must have identical shapes."
        )

    speech_rms = np.sqrt(
        np.mean(speech ** 2)
    )

    noise_rms = np.sqrt(
        np.mean(noise ** 2)
    )

    if speech_rms < 1e-12:
        return float("-inf")

    if noise_rms < 1e-12:
        return float("inf")

    return float(
        20 * np.log10(
            speech_rms / noise_rms
        )
    )


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng,
) -> np.ndarray:
    """Mix speech and noise at a specified SNR.

    The output is float32. Global peak scaling is applied only
    when necessary to prevent clipping. This preserves the SNR.
    """

    speech = np.asarray(
        speech,
        dtype=np.float32,
    )

    noise = np.asarray(
        noise,
        dtype=np.float32,
    )

    if speech.size == 0:
        return speech.copy()

    if noise.size == 0:
        return speech.copy()

    if not np.all(np.isfinite(speech)):
        raise ValueError(
            "Speech contains NaN or infinite values."
        )

    if not np.all(np.isfinite(noise)):
        raise ValueError(
            "Noise contains NaN or infinite values."
        )

    if not np.isfinite(snr_db):
        raise ValueError(
            "SNR must be a finite number."
        )

    if speech.ndim != 1 or noise.ndim != 1:
        raise ValueError(
            "Speech and noise must be mono audio."
        )

    if noise.size < speech.size:

        repeats = (
            speech.size // noise.size
        ) + 1

        noise = np.tile(
            noise,
            repeats,
        )

    # Select a random continuous noise segment.
    start = int(
        rng.integers(
            0,
            noise.size - speech.size + 1,
        )
    )

    noise_segment = noise[
        start:start + speech.size
    ].copy()

    # Calculate RMS levels.
    speech_rms = float(
        np.sqrt(
            np.mean(
                speech.astype(np.float64) ** 2
            )
        )
    )

    noise_rms = float(
        np.sqrt(
            np.mean(
                noise_segment.astype(np.float64) ** 2
            )
        )
    )

    if speech_rms < 1e-9:
        return speech.copy()

    if noise_rms < 1e-9:
        return speech.copy()

    # Calculate the required noise amplitude.
    target_noise_rms = (
        speech_rms / (10 ** (snr_db / 20))
    )

    noise_scale = (
        target_noise_rms / noise_rms
    )

    scaled_noise = (
        noise_segment * noise_scale
    )

    mixed = speech + scaled_noise

    # Preserve SNR while avoiding clipping.
    peak = float(
        np.max(np.abs(mixed))
    )

    if peak > 0.999:

        scale = 0.999 / peak

        mixed = mixed * scale

    return mixed.astype(np.float32)


def verify_snr_mixing(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_values=(20, 10, 5),
    seed=42,
) -> dict:
    """Verify that generated mixtures achieve the requested SNR."""

    rng = np.random.default_rng(seed)

    results = {}

    for target_snr in snr_values:

        mixed = mix_at_snr(
            speech,
            noise,
            target_snr,
            rng,
        )

        # Recover the added noise from the mixture.
        actual_noise = mixed - speech

        actual_snr = calculate_snr_db(
            speech,
            actual_noise,
        )

        results[target_snr] = {
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr,
            "difference_db": abs(
                actual_snr - target_snr
            ),
            "peak": float(
                np.max(np.abs(mixed))
            ),
        }

    return results
