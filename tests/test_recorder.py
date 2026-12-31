import logging

import numpy as np

from audio.recorder import AudioRecorder
from core.config import load_config


class FakeInputStream:
    instances = []

    def __init__(self, *args, **kwargs):
        self.callback = kwargs["callback"]
        self.started = False
        self.stopped = False
        self.closed = False
        self.__class__.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def test_persistent_stream_captures_preroll_before_first_f8(monkeypatch):
    import audio.recorder as recorder_module

    FakeInputStream.instances.clear()
    monkeypatch.setattr(recorder_module.sd, "InputStream", FakeInputStream)

    recorder = AudioRecorder(logging.getLogger("test"), config=load_config())
    recorder.start()

    assert len(FakeInputStream.instances) == 1
    stream = FakeInputStream.instances[0]
    assert stream.started is True

    # Simulate microphone audio arriving before F8 is pressed.
    preroll = np.full((1000, 1), 0.1, dtype=np.float32)
    stream.callback(preroll, len(preroll), None, None)

    recorder.start_recording()
    spoken = np.full((500, 1), 0.2, dtype=np.float32)
    stream.callback(spoken, len(spoken), None, None)
    captured = recorder.stop_recording()

    assert captured.size == 1500
    assert np.allclose(captured[:1000], 0.1)
    assert np.allclose(captured[1000:], 0.2)
    assert len(FakeInputStream.instances) == 1

    recorder.close()
    assert stream.closed is True
