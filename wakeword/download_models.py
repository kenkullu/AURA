"""One-time download of openWakeWord's feature and VAD models (needs internet).

python -m wakeword.download_models
"""
from openwakeword.utils import download_models

if __name__ == "__main__":
    # A named pretrained model stops the helper downloading every official one.
    download_models(["hey_jarvis"])
