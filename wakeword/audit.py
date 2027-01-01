"""Audit a wake-word dataset without modifying it.

python -m wakeword.audit --positive-train DIR --positive-test DIR \
    --negative-train DIR --negative-test DIR [--rir-dir DIR] [--transcribe 50]
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from wakeword.audio_io import SPLITS, list_wavs, read_wav

WAKE_WORDS = ("aura", "ora", "aroa", "ahura")


def inspect_file(path) -> dict:
    audio, rate = read_wav(path)
    if audio.size == 0:
        return {"empty": True, "rate": rate, "channels": audio.shape[1], "duration": 0.0}
    mono = audio.mean(axis=1)
    frames = mono[: len(mono) // 320 * 320].reshape(-1, 320)
    rms = np.sqrt(np.mean(frames ** 2, axis=1)) if len(frames) else np.array([np.abs(mono).mean()])
    pcm = (np.clip(mono, -1, 1) * 32767).astype(np.int16)
    return {
        "empty": False,
        "rate": rate,
        "channels": audio.shape[1],
        "duration": len(mono) / rate,
        "silent": bool(np.max(np.abs(mono)) < 0.005),
        "clipped": bool(np.mean(np.abs(mono) > 0.999) > 0.001),
        "noise_floor_db": float(20 * np.log10(np.percentile(rms, 10) + 1e-6)),
        "hash": hashlib.sha256(pcm.tobytes()).hexdigest(),
    }


def audit(folders: dict) -> dict:
    report = {"splits": {}}
    seen = {}  # hash -> [(split, path)]
    for split, folder in folders.items():
        rates, channels, durations, floors = Counter(), Counter(), [], []
        problems = {"corrupt": [], "empty": [], "silent": [], "clipped": []}
        files = list_wavs(folder)
        for path in files:
            try:
                info = inspect_file(path)
            except Exception as error:
                problems["corrupt"].append(f"{path}: {error}")
                continue
            rates[info["rate"]] += 1
            channels[info["channels"]] += 1
            if info["empty"]:
                problems["empty"].append(str(path))
                continue
            durations.append(info["duration"])
            floors.append(info["noise_floor_db"])
            for key in ("silent", "clipped"):
                if info[key]:
                    problems[key].append(str(path))
            seen.setdefault(info["hash"], []).append((split, str(path)))
        report["splits"][split] = {
            "folder": str(folder),
            "files": len(files),
            "sample_rates": dict(rates),
            "channels": dict(channels),
            "duration_s": _spread(durations),
            "noise_floor_db": _spread(floors),
            "hours": sum(durations) / 3600,
            "problems": problems,
        }
    groups = [g for g in seen.values() if len(g) > 1]
    report["duplicate_groups"] = len(groups)
    report["train_test_leakage"] = [
        g for g in groups if len({s.split("_")[1] for s, _ in g}) > 1
    ]
    report["label_conflicts"] = [
        g for g in groups if len({s.split("_")[0] for s, _ in g}) > 1
    ]
    return report


def _spread(values) -> dict:
    if not values:
        return {}
    low, mid, high = np.percentile(values, [0, 50, 100])
    return {"min": round(float(low), 2), "median": round(float(mid), 2), "max": round(float(high), 2)}


def transcribe_sample(folders: dict, count: int) -> dict:
    """Spot-check labels and discover which phrase was really recorded."""
    from faster_whisper import WhisperModel

    model = WhisperModel("base", device="cpu", compute_type="int8")
    results = {}
    for split, folder in folders.items():
        files = list_wavs(folder)
        sample = random.Random(0).sample(files, min(count, len(files)))
        rows = []
        for path in sample:
            segments, _ = model.transcribe(str(path), language="en")
            rows.append({"file": str(path), "text": " ".join(s.text.strip() for s in segments)})
        words = Counter(w for r in rows for w in re.findall(r"[a-z]+", r["text"].lower()))
        hits = [r for r in rows if set(re.findall(r"[a-z]+", r["text"].lower())) & set(WAKE_WORDS)]
        results[split] = {
            "checked": len(rows),
            "contains_wake_word": len(hits),
            "common_words": words.most_common(10),
            "transcripts": rows,
        }
    return results


def to_markdown(report: dict) -> str:
    lines = ["# Wake-word dataset audit", "",
             "| Split | Files | Hours | Rates | Channels | Corrupt | Empty | Silent | Clipped |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in report["splits"].items():
        p = s["problems"]
        lines.append(f"| {name} | {s['files']} | {s['hours']:.2f} | {s['sample_rates']} | {s['channels']} | "
                     f"{len(p['corrupt'])} | {len(p['empty'])} | {len(p['silent'])} | {len(p['clipped'])} |")
    lines += ["", f"- Exact duplicate groups: {report['duplicate_groups']}",
              f"- Train/test leakage groups: {len(report['train_test_leakage'])}",
              f"- Positive/negative label conflicts: {len(report['label_conflicts'])}"]
    if "rir_files" in report:
        lines.append(f"- Room impulse responses: {report['rir_files']}")
    for name, s in report["splits"].items():
        lines.append(f"- {name}: duration {s['duration_s']}, noise floor dB {s['noise_floor_db']}")
    for name, t in report.get("transcripts", {}).items():
        lines.append(f"- {name}: wake word heard in {t['contains_wake_word']}/{t['checked']} "
                     f"sampled clips; common words {t['common_words']}")
    lines += ["", "Exact hashing does not find near-duplicates or the same speaker in both splits.",
              "Whisper is unreliable on single short words, so confirm labels by listening."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in SPLITS:
        parser.add_argument("--" + split.replace("_", "-"), required=True)
    parser.add_argument("--rir-dir")
    parser.add_argument("--transcribe", type=int, default=0, metavar="N")
    parser.add_argument("--output", default="reports/wakeword_audit")
    args = parser.parse_args()
    folders = {split: getattr(args, split) for split in SPLITS}
    report = audit(folders)
    if args.rir_dir:
        report["rir_files"] = len(list_wavs(args.rir_dir))
    if args.transcribe:
        report["transcripts"] = transcribe_sample(folders, args.transcribe)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "audit.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))


if __name__ == "__main__":
    main()
