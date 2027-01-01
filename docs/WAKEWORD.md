# Wake-word activation

**Status: runtime integrated, custom model not yet trained. Disabled by default.**

## Architecture

    AudioRecorder (the only microphone stream)
      -> listener queue -> "AURA-wakeword" thread (audio/wakeword.py)
      -> openWakeWord score -> threshold, patience, cooldown
      -> VoiceController.activate_from_wake_word()
      -> Silero VAD finds the end of the command
      -> existing Faster-Whisper -> router/LLM -> Piper

- Detector states: stopped, starting, listening, wake_detected, activating, suppressed, error.
- Detection is suppressed while AURA records, thinks or speaks, then resumes after
  `resume_delay_seconds` with cleared model buffers.
- From standby, the wake word wakes AURA and records the command.
- F8 during a hands-free recording takes it over (release ends it). F9 discards it.
- A leading "Aura", "Ora", "Aroa" or "Ahura" is removed from hands-free transcripts.
- The pet shows a green dot while monitoring, a red dot on error, and a tooltip.
  Its right-click menu enables or disables the wake word for the current session.
- No audio is written to disk. `debug: true` logs scores only.

## Setup (PowerShell, from the project folder, venv active)

    pip install -r requirements-dev.txt
    python -m wakeword.download_models     # once, needs internet

Runtime is offline after this.

## Dataset location and validation

The dataset is not in the repository. Copy it from Colab/Drive to a folder outside Git, then:

    $D = "C:\path\to\dataset"
    python -m wakeword.audit --positive-train $D\positive_train --positive-test $D\positive_test `
      --negative-train $D\negative_train --negative-test $D\negative_test `
      --rir-dir $D\mit_rirs --transcribe 50

Folder names above are placeholders. The report goes to `reports/wakeword_audit/`.
It checks rate, channels, duration, corrupt/empty/silent/clipped files, exact duplicates,
train/test leakage, label conflicts and noise floor. It cannot detect the same speaker or
near-duplicates across splits, so listen to samples too.

## Training

Set `--phrase` to what is really spoken in the positive clips.

    python -m wakeword.train --phrase AURA --dataset-version colab-v1 --rir-dir $D\mit_rirs `
      --positive-train $D\positive_train --positive-test $D\positive_test `
      --negative-train $D\negative_train --negative-test $D\negative_test `
      --long-negative-validation C:\ambient_validation --long-negative C:\ambient_test `
      --labels-verified

`--labels-verified` is your confirmation that you ran the audit and listened to samples.
Pass every phrase that is really in the positives, for example `--phrase AURA Ora`.

openWakeWord's frozen mel and embedding models supply features (16 frames of 96 values).
A small scikit-learn MLP is trained on them and exported to ONNX. This is AURA's own
trainer, not openWakeWord's `train.py`, so it needs no PyTorch. It runs on the CPU.

15% of each training folder, plus `--long-negative-validation`, is used to choose the
threshold: the lowest one with at most `--max-false-per-hour` (0.5) false wakes and at least
`--min-true-positive` (0.8) detection. If none qualifies, training saves the model as
uncalibrated, exits with code 2, and the detector refuses to start unless you set
`wakeword.threshold`. Record at least a few hours of validation audio: below 2 h the 0.5/h
target cannot be judged. Test folders are only used for the final report. Training refuses to overwrite a model without `--overwrite`.

## Model storage

    models/wakeword/custom/aura_wakeword.onnx
    models/wakeword/custom/model_metadata.json

`models/*` is already ignored by Git. Back these files up separately.

## Evaluation

    python -m wakeword.evaluate --model models\wakeword\custom\aura_wakeword.onnx `
      --positive-test $D\positive_test --negative-test $D\negative_test --long-negative C:\ambient

`--long-negative` matters: short clips give a very coarse false-activations-per-hour figure.
Record several hours of ordinary room audio without the wake word (TV, calls, music).
Noise conditions use negative test audio mixed at 20, 10 and 5 dB SNR.
A detection counts as a hit only 0.2 s or more after the speech starts; earlier ones are
reported as `early_false_detection_rate`. If the positive test folder has sub-folders,
detection is also reported for each one.

## Phrases: one classifier or several?

Undecided until the recordings are checked. One classifier can be trained on several phrases.
To compare, sort positive test clips into one sub-folder per phrase and check the per-folder
rates. If a phrase is weak, record more of it or train a separate model. The runtime loads
one model, so running several would need more code.

## Configuration

Enable with `assistant.wake_word_enabled: true` in `config.yaml`. Tuning lives in the
`wakeword:` section (see `config.example.yaml`). Existing config files work unchanged.
`assistant.wake_word` does not select the model; `wakeword.model_path` does.

## Testing

    pytest

No microphone or model is needed. Manual checks:

1. F8 still works with the wake word off.
2. Enable it. The pet shows a green dot.
3. Say the phrase 20 times at 1 m and 3 m and count the hits.
4. Leave TV or conversation running for an hour and count false wakes.
5. Ask for a long reply containing "Aura". AURA must not wake itself.
6. Press F9 while AURA is listening. The recording is discarded.
7. Unplug the microphone, wait 10 s, reconnect. Check `logs/aura.log`. If audio does not
   return, restart AURA (see Limitations).
8. Exit with the shortcut while listening.

## Common problems

| Symptom | Action |
|---|---|
| Red dot, "model not found" | Train a model or fix `wakeword.model_path` |
| Error loading melspectrogram or VAD | Run `python -m wakeword.download_models` |
| Frequent false wakes | Raise `threshold` or `patience`; retrain with those sounds as negatives |
| Misses | Lower `threshold`; check `debug: true` scores |
| Command cut off / never ends | Adjust `silence_seconds` / `vad_threshold` |

## Disabling

Set `wake_word_enabled: false`, or use the pet menu. No wake-word inference then runs.
The microphone stream itself stays open, as before, for the F8 pre-roll.

## Retraining or replacing

Train to a new `--output` path and point `wakeword.model_path` at it. Each model needs
its own folder, because the metadata file sits beside it. Restart voice mode.

## Limitations

- One model and phrase at a time. "Ora", "Aroa" and "Ahura" are not covered unless trained.
- A stalled stream is reopened, but PortAudio's device list is not rescanned. A re-plugged
  or newly selected microphone may need an AURA restart.
- No echo cancellation: media from other apps or meme videos can trigger it.
- The command follows the wake word; there is no spoken or audible acknowledgement.
