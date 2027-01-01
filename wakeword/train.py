"""Train the custom wake-word head on openWakeWord's frozen audio embeddings.

The existing clips are read, never modified. The test folders are used only for
the final report: threshold selection uses a validation split of the train data.

python -m wakeword.train --phrase AURA --positive-train DIR --positive-test DIR \
    --negative-train DIR --negative-test DIR --rir-dir DIR --dataset-version colab-v1 \
    --long-negative-validation DIR --long-negative DIR --labels-verified

Exit code 2 means the model was saved but no threshold met the targets.
"""
import argparse
import hashlib
import json
import platform
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from wakeword.audio_io import SPLITS, list_wavs, load_mono16k, mix_at_snr, trim_silence
from wakeword.evaluate import evaluate, pick_threshold, to_markdown

PHRASES = ("AURA", "Ora", "Aroa", "Ahura", "Hey AURA")
WINDOW = 32000  # 2 s gives the 16 embedding frames the model sees
EMBEDDING_SHAPE = (16, 96)


def is_validation(path: Path, percent: int = 15) -> bool:
    """Stable split by file name."""
    return int(hashlib.sha256(path.name.encode()).hexdigest(), 16) % 100 < percent


def place_at_end(speech: np.ndarray, rng) -> np.ndarray:
    """Put the word at the end of the window, as it is when detection should fire."""
    gap = int(rng.integers(0, 3200))
    speech = speech[-(WINDOW - gap):]
    window = np.zeros(WINDOW, np.float32)
    window[WINDOW - gap - len(speech):WINDOW - gap] = speech
    return window


def augment(window, noises, rirs, rng) -> np.ndarray:
    out = window
    if rirs and rng.random() < 0.6:
        rir = rirs[rng.integers(len(rirs))]
        rir = rir[int(np.argmax(np.abs(rir))):][:8000]  # keep timing aligned
        out = fftconvolve(out, rir)[:WINDOW].astype(np.float32)
        out *= np.max(np.abs(window)) / (np.max(np.abs(out)) + 1e-9)
    if noises and rng.random() < 0.8:
        out = mix_at_snr(out, noises[rng.integers(len(noises))], rng.uniform(0, 25), rng)
    return (out * rng.uniform(0.3, 1.0)).astype(np.float32)


def positive_windows(paths, noises, rirs, copies, rng):
    for path in paths:
        speech = trim_silence(load_mono16k(path))
        if speech.size == 0:
            continue
        for copy in range(1 + copies):
            window = place_at_end(speech, rng)
            yield augment(window, noises, rirs, rng) if copy else window


def negative_windows(paths, noises, rirs, rng, hop=8000):
    for path in paths:
        audio = load_mono16k(path)
        if audio.size == 0:
            continue
        padded = np.concatenate([np.zeros(WINDOW // 2, np.float32), audio,
                                 np.zeros(max(0, WINDOW // 2 - len(audio)), np.float32)])
        for start in range(0, max(1, len(padded) - WINDOW + 1), hop):
            window = np.zeros(WINDOW, np.float32)
            part = padded[start:start + WINDOW]
            window[:len(part)] = part
            yield window
            if rng.random() < 0.5:
                yield augment(window, noises, rirs, rng)


def embed(features, windows, batch=256) -> np.ndarray:
    output, pending = [], []

    def flush():
        pcm = (np.clip(np.stack(pending), -1, 1) * 32767).astype(np.int16)
        output.append(features.embed_clips(pcm, batch_size=batch).astype(np.float32))
        pending.clear()

    for window in windows:
        pending.append(window)
        if len(pending) == batch:
            flush()
    if pending:
        flush()
    if not output:
        raise ValueError("No usable audio found.")
    result = np.concatenate(output)
    assert result.shape[1:] == EMBEDDING_SHAPE, result.shape
    return result.reshape(len(result), -1)


def export_onnx(classifier, mean, scale, path: Path):
    """Write the scaler and MLP as an ONNX graph with input [batch, 16, 96]."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def tensor(name, value):
        return numpy_helper.from_array(np.asarray(value, np.float32), name)

    nodes = [
        helper.make_node("Flatten", ["input"], ["flat"], axis=1),
        helper.make_node("Sub", ["flat", "mean"], ["centred"]),
        helper.make_node("Div", ["centred", "scale"], ["h0"]),
    ]
    weights = [tensor("mean", mean), tensor("scale", scale)]
    last = len(classifier.coefs_) - 1
    for i, (w, b) in enumerate(zip(classifier.coefs_, classifier.intercepts_)):
        weights += [tensor(f"w{i}", w), tensor(f"b{i}", b)]
        nodes.append(helper.make_node("Gemm", [f"h{i}", f"w{i}", f"b{i}"], [f"z{i}"]))
        nodes.append(helper.make_node("Sigmoid" if i == last else "Relu", [f"z{i}"],
                                      ["output" if i == last else f"h{i + 1}"]))
    graph = helper.make_graph(
        nodes, "aura_wakeword",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, *EMBEDDING_SHAPE])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 1])],
        weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def fit(positives, negatives, seed):
    from sklearn.neural_network import MLPClassifier

    x = np.concatenate([positives, negatives])
    y = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))])
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-3
    classifier = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256,
                               max_iter=60, early_stopping=True, n_iter_no_change=6,
                               random_state=seed)
    classifier.fit((x - mean) / scale, y)
    return classifier, mean, scale


def audio_hashes(paths) -> set:
    return {hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def calibrate(report: dict, max_false_per_hour: float, min_true_positive: float) -> dict:
    """Choose a threshold and say plainly how trustworthy the choice is."""
    threshold = pick_threshold(report, max_false_per_hour, min_true_positive)
    hours = report["continuous_negative_hours"]
    needed = 1 / max_false_per_hour if max_false_per_hour > 0 else float("inf")
    return {
        "threshold": threshold,
        "calibrated": threshold is not None,
        "max_false_per_hour": max_false_per_hour,
        "min_true_positive": min_true_positive,
        "validation_negative_hours": hours,
        # With less audio than this, one false wake alone would exceed the target.
        "enough_audio": hours >= needed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in SPLITS:
        parser.add_argument("--" + split.replace("_", "-"), required=True)
    parser.add_argument("--phrase", required=True, nargs="+", choices=PHRASES,
                        help="every phrase actually spoken in the positive clips")
    parser.add_argument("--labels-verified", action="store_true",
                        help="confirm you listened to samples and the labels are right")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--rir-dir")
    parser.add_argument("--long-negative", help="long recordings for the final test")
    parser.add_argument("--long-negative-validation",
                        help="different long recordings, used only to choose the threshold")
    parser.add_argument("--output", default="models/wakeword/custom/aura_wakeword.onnx")
    parser.add_argument("--augment-copies", type=int, default=3)
    parser.add_argument("--max-false-per-hour", type=float, default=0.5)
    parser.add_argument("--min-true-positive", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.labels_verified:
        parser.error("Check the labels first (run wakeword.audit and listen to samples), "
                     "then pass --labels-verified.")
    long_validation = list_wavs(args.long_negative_validation) if args.long_negative_validation else []
    long_test = list_wavs(args.long_negative) if args.long_negative else []
    if audio_hashes(long_validation) & audio_hashes(long_test):
        parser.error("Long validation and long test recordings must be different files.")

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        parser.error(f"{output} exists; pass --overwrite or choose another --output")

    from openwakeword.utils import AudioFeatures

    rng = np.random.default_rng(args.seed)
    positives = list_wavs(args.positive_train)
    negatives = list_wavs(args.negative_train)
    train_pos = [p for p in positives if not is_validation(p)]
    valid_pos = [p for p in positives if is_validation(p)]
    train_neg = [p for p in negatives if not is_validation(p)]
    valid_neg = [p for p in negatives if is_validation(p)]
    if not all((train_pos, valid_pos, train_neg, valid_neg)):
        parser.error("Not enough training files for a train/validation split.")
    rirs = [load_mono16k(p) for p in list_wavs(args.rir_dir)] if args.rir_dir else []
    noises = [load_mono16k(p) for p in train_neg[:500]]

    features = AudioFeatures(inference_framework="onnx")
    print("Extracting features...")
    x_pos = embed(features, positive_windows(train_pos, noises, rirs, args.augment_copies, rng))
    x_neg = embed(features, negative_windows(train_neg, noises, rirs, rng))
    print(f"Training on {len(x_pos)} positive and {len(x_neg)} negative windows...")
    classifier, mean, scale = fit(x_pos, x_neg, args.seed)

    # One round of hard-negative mining, on training negatives only.
    scores = classifier.predict_proba((x_neg - mean) / scale)[:, 1]
    hard = x_neg[scores > 0.2]
    if len(hard):
        print(f"Retraining with {len(hard)} hard negatives...")
        classifier, mean, scale = fit(x_pos, np.concatenate([x_neg] + [hard] * 4), args.seed)
    export_onnx(classifier, mean, scale, output)

    print("Choosing the threshold on validation data...")
    validation = evaluate(output, valid_pos, valid_neg, long_validation)
    calibration = calibrate(validation, args.max_false_per_hour, args.min_true_positive)
    threshold = calibration["threshold"]
    print("Evaluating on the held-out test set...")
    test = evaluate(output, list_wavs(args.positive_test), list_wavs(args.negative_test),
                    long_test)

    metadata = {
        "model_version": "1",
        "training_date": date.today().isoformat(),
        "target_phrase": args.phrase,
        "dataset_version": args.dataset_version,
        "framework": {"openwakeword": version("openwakeword"), "scikit-learn": version("scikit-learn"),
                      "python": platform.python_version()},
        "sample_rate": 16000,
        "audio_format": "mono int16 PCM, 1280-sample frames",
        "threshold": threshold,
        "calibrated": calibration["calibrated"],
        "calibration": calibration,
        "training": {
            "augment_copies": args.augment_copies, "seed": args.seed, "rir_files": len(rirs),
            "train_files": {"positive": len(train_pos), "negative": len(train_neg)},
            "validation_files": {"positive": len(valid_pos), "negative": len(valid_neg)},
        },
        "evaluation": {"validation": validation, "test": test},
    }
    (output.parent / "model_metadata.json").write_text(json.dumps(metadata, indent=2),
                                                       encoding="utf-8")
    report_dir = Path("reports/wakeword_eval")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "evaluation.md").write_text(to_markdown(test, threshold), encoding="utf-8")
    print(to_markdown(test, threshold))
    print(f"Saved {output}")
    if not calibration["enough_audio"]:
        print(f"WARNING: only {calibration['validation_negative_hours']:.2f} h of validation "
              "negatives; the false-activation target cannot be judged reliably.")
    if not calibration["calibrated"]:
        print(f"CALIBRATION FAILED: no threshold gave <= {args.max_false_per_hour} false wakes/hour "
              f"with >= {args.min_true_positive:.0%} true positives. The detector will not start "
              "with this model unless you set wakeword.threshold.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
