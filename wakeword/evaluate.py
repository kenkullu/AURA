"""Evaluate an openWakeWord model using AURA's streaming inference path.

This evaluator deliberately keeps short negative clips separate. It only
reports false activations per hour from the explicit --long-negative folder,
so unrelated WAV files are never concatenated into a fake continuous stream.

Example:
python -m wakeword.evaluate \
    --model models/wakeword/aura.onnx \
    --positive-test PATH_TO_POSITIVE_TEST \
    --negative-test PATH_TO_NEGATIVE_TEST \
    --long-negative PATH_TO_LONG_CONTINUOUS_NEGATIVES \
    --output reports/aura_evaluation

Noise conditions use contiguous segments assembled from whole negative-source
WAV clips. This is a speech-interference stress test, not a substitute for
real environmental recordings such as fans, traffic, and room ambience.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil

from audio.wakeword import (
    FRAME_SAMPLES,
    FRAME_SECONDS,
    SAMPLE_RATE,
    DetectionLogic,
    float_to_pcm16,
)
from wakeword.audio_io import list_wavs, load_mono16k, trim_silence


THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
CONDITIONS = {
    "clean": None,
    "snr_100db": 100,
    "snr_20db": 20,
    "snr_10db": 10,
    "snr_5db": 5,
}

LEAD = 2 * SAMPLE_RATE
TAIL = SAMPLE_RATE
MIN_SPEECH_SECONDS = 0.2
NOISE_CROSSFADE_SAMPLES = int(0.01 * SAMPLE_RATE)  # 10 ms


def _rms(audio: np.ndarray) -> float:
    audio64 = np.asarray(audio, dtype=np.float64)
    if audio64.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio64 * audio64)))


def _crossfade_join(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Join two clips with a short linear crossfade to reduce hard clicks."""
    if left.size == 0:
        return right.astype(np.float32, copy=True)
    if right.size == 0:
        return left.astype(np.float32, copy=True)

    # Never consume an entire tiny clip as the overlap, which would prevent
    # the bed from growing if a malformed source WAV is extremely short.
    fade = min(NOISE_CROSSFADE_SAMPLES, len(left) // 2, len(right) // 2)
    if fade <= 1:
        return np.concatenate((left, right)).astype(np.float32, copy=False)

    ramp = np.linspace(0.0, 1.0, fade, endpoint=True, dtype=np.float32)
    overlap = left[-fade:] * (1.0 - ramp) + right[:fade] * ramp
    return np.concatenate((left[:-fade], overlap, right[fade:])).astype(
        np.float32, copy=False
    )


def make_contiguous_noise_bed(
    noise_clips: list[np.ndarray],
    required_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build a contiguous noise bed from whole clips, never random single samples."""
    usable = [
        np.asarray(clip, dtype=np.float32).reshape(-1)
        for clip in noise_clips
        if clip is not None and np.asarray(clip).size > 1
    ]
    if not usable:
        raise ValueError("No usable noise-source clips were supplied.")
    if required_samples <= 0:
        return np.empty(0, dtype=np.float32)

    bed = np.empty(0, dtype=np.float32)
    # The loop adds whole speech clips and crossfades their joins. The source
    # WAVs are short speech negatives, so the resulting bed is labelled as
    # synthetic concatenated speech interference in the report.
    while len(bed) < required_samples + NOISE_CROSSFADE_SAMPLES:
        index = int(rng.integers(0, len(usable)))
        bed = _crossfade_join(bed, usable[index])

    start_max = len(bed) - required_samples
    start = int(rng.integers(0, start_max + 1)) if start_max > 0 else 0
    segment = bed[start:start + required_samples]
    if len(segment) != required_samples:
        raise RuntimeError("Failed to construct a full-length contiguous noise bed.")
    return segment.astype(np.float32, copy=False)


def mix_full_clip_at_snr(
    clean_clip: np.ndarray,
    speech: np.ndarray,
    noise_bed: np.ndarray,
    snr_db: float,
) -> tuple[np.ndarray, float]:
    """Add a continuous noise bed, setting SNR over the speech interval.

    Any peak-protection gain is applied equally to speech and noise, preserving
    the requested SNR. Returns the mixed waveform and measured float-domain SNR.
    """
    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite.")
    if len(noise_bed) != len(clean_clip):
        raise ValueError("Noise bed and evaluation clip must have equal lengths.")
    if len(speech) == 0:
        raise ValueError("Speech segment must not be empty.")

    speech_start = LEAD
    speech_end = speech_start + len(speech)
    noise_during_speech = noise_bed[speech_start:speech_end]
    if len(noise_during_speech) != len(speech):
        raise ValueError("Noise bed does not cover the complete speech interval.")

    speech_rms = _rms(speech)
    noise_rms = _rms(noise_during_speech)
    if speech_rms < 1e-12:
        raise ValueError("Speech RMS is too low to establish an SNR.")
    if noise_rms < 1e-12:
        raise ValueError("Selected noise segment has effectively zero RMS.")

    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_bed.astype(np.float32, copy=True) * np.float32(
        target_noise_rms / noise_rms
    )
    mixed = clean_clip.astype(np.float32, copy=True) + scaled_noise

    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    common_gain = 1.0
    if peak > 0.999:
        common_gain = 0.999 / peak
        mixed *= np.float32(common_gain)
        scaled_noise *= np.float32(common_gain)

    actual_noise_during_speech = scaled_noise[speech_start:speech_end]
    actual_noise_rms = _rms(actual_noise_during_speech)
    actual_speech_rms = speech_rms * common_gain
    actual_snr_db = (
        float(20.0 * np.log10(actual_speech_rms / actual_noise_rms))
        if actual_noise_rms > 0.0
        else float("inf")
    )
    return mixed.astype(np.float32, copy=False), actual_snr_db


def stream_scores(model, audio: np.ndarray) -> np.ndarray:
    """Generate one openWakeWord score per 80 ms streaming frame."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < FRAME_SAMPLES:
        return np.empty(0, dtype=np.float32)

    pcm = float_to_pcm16(audio)
    scores: list[float] = []
    for offset in range(0, len(pcm) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        prediction = model.predict(pcm[offset:offset + FRAME_SAMPLES])
        scores.append(max((float(value) for value in prediction.values()), default=0.0))
    return np.asarray(scores, dtype=np.float32)


def detections(
    scores: np.ndarray,
    threshold: float,
    patience: int = 2,
    smoothing: int = 1,
    cooldown: float = 2.0,
) -> list[int]:
    """Apply the same threshold/patience/cooldown logic as the live detector."""
    logic = DetectionLogic(threshold, patience, smoothing, cooldown)
    fired = []
    for index, score in enumerate(scores):
        if logic.update(float(score)):
            fired.append(index)
    return fired


def positive_scores(
    model,
    positive_paths: list[Path],
    noise_clips: list[np.ndarray],
    snr: float | None,
    seed: int = 0,
) -> list[dict]:
    """Evaluate positives with clean audio or continuous speech interference."""
    rng = np.random.default_rng(seed)
    results = []

    for path in positive_paths:
        speech = trim_silence(load_mono16k(path))
        if speech.size == 0:
            continue

        clean_clip = np.concatenate((
            np.zeros(LEAD, dtype=np.float32),
            speech,
            np.zeros(TAIL, dtype=np.float32),
        ))

        actual_snr_db = None
        clip = clean_clip
        if snr is not None:
            noise_bed = make_contiguous_noise_bed(noise_clips, len(clean_clip), rng)
            clip, actual_snr_db = mix_full_clip_at_snr(
                clean_clip, speech, noise_bed, snr
            )

        model.reset()
        scores = stream_scores(model, clip)
        results.append({
            "scores": scores,
            "speech_start": LEAD / SAMPLE_RATE,
            "speech_end": (LEAD + len(speech)) / SAMPLE_RATE,
            "group": Path(path).parent.name,
            "actual_snr_db": actual_snr_db,
        })

    return results


def true_positive_stats(
    results: list[dict],
    threshold: float,
    patience: int = 2,
    smoothing: int = 1,
    cooldown: float = 2.0,
) -> dict:
    """Measure recall, pre-speech triggers and detection latency separately."""
    latencies = []
    groups: dict[str, list[bool]] = {}
    early_activation_count = 0
    pre_speech_activation_count = 0
    strict_success_count = 0
    success_count = 0

    for item in results:
        frame_indices = detections(
            item["scores"], threshold, patience, smoothing, cooldown
        )
        times = [(index + 1) * FRAME_SECONDS for index in frame_indices]
        speech_start = item["speech_start"]
        speech_end = item["speech_end"]
        valid_after = speech_start + MIN_SPEECH_SECONDS

        pre_speech = [timestamp for timestamp in times if timestamp < speech_start]
        early = [timestamp for timestamp in times if timestamp < valid_after]
        valid = [timestamp for timestamp in times if timestamp >= valid_after]

        has_valid = bool(valid)
        has_early = bool(early)
        has_pre_speech = bool(pre_speech)
        success_count += int(has_valid)
        early_activation_count += int(has_early)
        pre_speech_activation_count += int(has_pre_speech)
        strict_success_count += int(has_valid and not has_pre_speech)

        if valid:
            latencies.append(valid[0] - speech_end)

        groups.setdefault(item["group"], []).append(has_valid)

    count = len(results)
    snrs = [
        float(item["actual_snr_db"])
        for item in results
        if item["actual_snr_db"] is not None
        and np.isfinite(item["actual_snr_db"])
    ]
    return {
        "sample_count": count,
        "true_positive_rate": success_count / count if count else 0.0,
        "strict_true_positive_rate_no_pre_speech_trigger": (
            strict_success_count / count if count else 0.0
        ),
        "early_false_detection_rate": (
            early_activation_count / count if count else 0.0
        ),
        "pre_speech_false_activation_rate": (
            pre_speech_activation_count / count if count else 0.0
        ),
        "true_positive_rate_by_group": {
            group: sum(values) / len(values)
            for group, values in sorted(groups.items())
        },
        "false_rejection_rate": 1.0 - (success_count / count) if count else 1.0,
        "median_latency_ms": (
            float(np.median(latencies) * 1000.0) if latencies else None
        ),
        "p95_latency_ms": (
            float(np.percentile(latencies, 95) * 1000.0) if latencies else None
        ),
        "actual_snr_db_mean": float(np.mean(snrs)) if snrs else None,
        "actual_snr_db_min": float(np.min(snrs)) if snrs else None,
        "actual_snr_db_max": float(np.max(snrs)) if snrs else None,
    }


def evaluate(
    model_path: Path,
    positive_paths: list[Path],
    negative_paths: list[Path],
    long_negative_paths: list[Path] | None = None,
    patience: int = 2,
    smoothing: int = 1,
    noise_source_paths: list[Path] | None = None,
) -> dict:
    """Run positive, short-negative and genuine long-recording evaluation."""
    from openwakeword.model import Model

    if not positive_paths:
        raise ValueError("No positive test WAV files found.")
    if not negative_paths:
        raise ValueError("No negative test WAV files found.")
    if patience < 1 or smoothing < 1:
        raise ValueError("Patience and smoothing must both be at least 1.")

    long_negative_paths = list(long_negative_paths or [])
    noise_source_paths = list(noise_source_paths or negative_paths)

    process = psutil.Process()
    rss_before = process.memory_info().rss
    load_started = time.perf_counter()
    model = Model(wakeword_models=[str(model_path)], inference_framework="onnx")
    load_seconds = time.perf_counter() - load_started
    rss_loaded = process.memory_info().rss

    negative_clips = [load_mono16k(path) for path in negative_paths]
    negative_clips = [audio for audio in negative_clips if audio.size > 0]
    noise_clips = [load_mono16k(path) for path in noise_source_paths]
    noise_clips = [audio for audio in noise_clips if audio.size > 1]

    logic_args = {"patience": patience, "smoothing": smoothing}
    negative_clip_scores = []
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    processed_frames = 0

    # Independent negative clips: reset at every file boundary.
    for audio in negative_clips:
        model.reset()
        padded = np.concatenate((
            np.zeros(LEAD, dtype=np.float32), audio,
            np.zeros(TAIL, dtype=np.float32),
        ))
        scores = stream_scores(model, padded)
        negative_clip_scores.append(scores)
        processed_frames += len(scores)

    # Long recordings are measured one by one. We never join unrelated files.
    long_negative_scores: list[np.ndarray] = []
    long_recording_seconds = 0.0
    long_recordings_used = 0
    for path in long_negative_paths:
        audio = load_mono16k(path)
        if audio.size < FRAME_SAMPLES:
            continue
        model.reset()
        scores = stream_scores(model, audio)
        long_negative_scores.append(scores)
        processed_frames += len(scores)
        long_recording_seconds += len(audio) / SAMPLE_RATE
        long_recordings_used += 1

    cpu_seconds = time.process_time() - cpu_start
    wall_seconds = time.perf_counter() - wall_start
    long_hours = long_recording_seconds / 3600.0

    conditions = {
        name: positive_scores(
            model,
            positive_paths,
            noise_clips,
            snr,
            seed=1000 + index,
        )
        for index, (name, snr) in enumerate(CONDITIONS.items())
    }

    sweep = []
    for threshold in THRESHOLDS:
        false_clips = sum(
            bool(detections(scores, threshold, **logic_args))
            for scores in negative_clip_scores
        )

        # The rate uses cached scores from each separate long recording.
        long_false_activations = sum(
            len(detections(scores, threshold, **logic_args))
            for scores in long_negative_scores
        )

        fa_per_hour = (
            long_false_activations / long_hours if long_hours > 0 else None
        )
        sweep.append({
            "threshold": threshold,
            "false_positive_rate": (
                false_clips / len(negative_clip_scores)
                if negative_clip_scores else None
            ),
            "false_activations_per_hour": fa_per_hour,
            "long_negative_false_activations": (
                long_false_activations if long_hours > 0 else None
            ),
            "conditions": {
                name: true_positive_stats(
                    results, threshold, **logic_args
                )
                for name, results in conditions.items()
            },
        })

    return {
        "positive_clips": len(positive_paths),
        "negative_clips": len(negative_clip_scores),
        "noise_source_clips": len(noise_clips),
        "noise_source_description": (
            "Negative-test WAVs used as speech-interference sources; "
            "not representative environmental noise recordings."
        ),
        "long_negative_recordings_used": long_recordings_used,
        "long_negative_hours": long_hours,
        "false_activations_per_hour_note": (
            "Calculated only from --long-negative recordings. It is null when "
            "no qualifying long recordings are supplied. Each WAV is treated "
            "as an independent recording; unrelated files are never joined."
        ),
        "patience": patience,
        "smoothing": smoothing,
        "sweep": sweep,
        "resources": {
            "model_load_seconds": load_seconds,
            "rss_increase_mb": (rss_loaded - rss_before) / 1e6,
            "negative_audio_cpu_percent_of_one_core": (
                100.0 * cpu_seconds / (processed_frames * FRAME_SECONDS)
                if processed_frames else None
            ),
            "negative_audio_compute_ms_per_80ms_frame": (
                1000.0 * wall_seconds / processed_frames
                if processed_frames else None
            ),
        },
    }


def pick_threshold(
    report: dict,
    max_false_per_hour: float = 0.5,
    min_true_positive: float = 0.8,
) -> float | None:
    """Choose the lowest tested threshold meeting clean TPR and measured FA/h."""
    for row in report["sweep"]:
        false_rate = row["false_activations_per_hour"]
        clean_recall = row["conditions"]["clean"]["true_positive_rate"]
        if (
            false_rate is not None
            and false_rate <= max_false_per_hour
            and clean_recall >= min_true_positive
        ):
            return row["threshold"]
    return None


def to_markdown(report: dict, threshold: float | None) -> str:
    condition_names = list(CONDITIONS)
    labels = {
        "clean": "Clean",
        "snr_100db": "100 dB",
        "snr_20db": "20 dB",
        "snr_10db": "10 dB",
        "snr_5db": "5 dB",
    }
    header = [
        "Threshold", "Clip FPR", "FA/hour",
        *[f"TPR {labels[name]}" for name in condition_names],
        "Early trigger clean", "Pre-speech trigger clean",
        "Strict clean TPR", "Clean latency ms",
    ]
    lines = [
        "# Wake-word evaluation",
        "",
        (
            f"Positive clips: {report['positive_clips']}, "
            f"negative clips: {report['negative_clips']}, "
            f"long negative recordings: {report['long_negative_recordings_used']}, "
            f"long negative audio: {report['long_negative_hours']:.2f} h."
        ),
        (
            "Selected threshold: "
            f"{'NONE (targets not met or no long recordings supplied)' if threshold is None else threshold}"
        ),
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]

    for row in report["sweep"]:
        cond = row["conditions"]
        values = [
            str(row["threshold"]),
            "n/a" if row["false_positive_rate"] is None else f"{row['false_positive_rate']:.4f}",
            "n/a" if row["false_activations_per_hour"] is None else f"{row['false_activations_per_hour']:.2f}",
        ]
        values.extend(f"{cond[name]['true_positive_rate']:.3f}" for name in condition_names)
        clean = cond["clean"]
        values.extend([
            f"{clean['early_false_detection_rate']:.3f}",
            f"{clean['pre_speech_false_activation_rate']:.3f}",
            f"{clean['strict_true_positive_rate_no_pre_speech_trigger']:.3f}",
            "n/a" if clean["median_latency_ms"] is None else f"{clean['median_latency_ms']:.2f}",
        ])
        lines.append("| " + " | ".join(values) + " |")

    lines.extend([
        "",
        "## Noise-source limitations",
        "",
        report["noise_source_description"],
        "",
        report["false_activations_per_hour_note"],
        "",
        "## Resources",
        "",
    ])
    for key, value in report["resources"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--positive-test", required=True)
    parser.add_argument("--negative-test", required=True)
    parser.add_argument(
        "--noise-source",
        help=(
            "Folder of WAVs used as speech-interference sources. Defaults to "
            "--negative-test; provide a separate folder for independent testing."
        ),
    )
    parser.add_argument(
        "--long-negative",
        help="Folder of genuine long recordings without the wake word.",
    )
    parser.add_argument("--output", default="reports/wakeword_eval")
    parser.add_argument("--max-false-per-hour", type=float, default=0.5)
    parser.add_argument("--min-true-positive", type=float, default=0.8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--smoothing", type=int, default=1)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}")

    positive_paths = list_wavs(args.positive_test)
    negative_paths = list_wavs(args.negative_test)
    noise_source_paths = list_wavs(args.noise_source) if args.noise_source else negative_paths
    long_negative_paths = list_wavs(args.long_negative) if args.long_negative else []

    print("Starting wake-word evaluation...")
    print(f"Positive clips: {len(positive_paths)}")
    print(f"Negative clips: {len(negative_paths)}")
    print(f"Noise-source clips: {len(noise_source_paths)}")
    print(f"Long-negative recordings: {len(long_negative_paths)}")
    if not long_negative_paths:
        print("NOTE: FA/hour will be n/a until genuine long recordings are supplied.")

    report = evaluate(
        model_path=model_path,
        positive_paths=positive_paths,
        negative_paths=negative_paths,
        long_negative_paths=long_negative_paths,
        patience=args.patience,
        smoothing=args.smoothing,
        noise_source_paths=noise_source_paths,
    )
    threshold = pick_threshold(
        report,
        max_false_per_hour=args.max_false_per_hour,
        min_true_positive=args.min_true_positive,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "evaluation.json"
    markdown_path = output / "evaluation.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = to_markdown(report, threshold)
    markdown_path.write_text(markdown, encoding="utf-8")

    print("\n" + markdown)
    print("Evaluation completed.")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")


if __name__ == "__main__":
    main()
