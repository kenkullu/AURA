"""Independent image, GIF, video and optional sound player for AURA memes.

Supported files:
- Images: PNG, JPG, JPEG, WEBP
- Animated images: GIF
- Videos: MP4, MOV, MKV, AVI, WEBM (Qt backend dependent)
- Optional paired audio for images/GIFs: MP3, WAV, OGG, M4A

Video files use their own embedded audio. For image/GIF memes, a same-named
audio file is played when present.
"""

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QMovie, QPixmap
from PySide6.QtMultimedia import (
    QAudioOutput,
    QMediaPlayer,
    QVideoFrame,
    QVideoSink,
)


class MemePlayer(QObject):
    """Loads and plays a meme, emitting frames for the avatar window to paint."""

    frame_changed = Signal(QPixmap)
    finished = Signal()
    playback_error = Signal(str)

    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
    VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
    AUDIO_EXTENSIONS = (".mp3", ".wav", ".ogg", ".m4a")

    def __init__(self, meme_dir=None, static_duration_ms=5000, parent=None):
        super().__init__(parent)
        self.meme_dir = Path(meme_dir) if meme_dir else (
            Path(__file__).resolve().parent.parent / "assets" / "memes"
        )
        self.static_duration_ms = max(500, int(static_duration_ms))

        self._movie = None
        self._current_file = None
        self._has_audio = False
        self._finished_emitted = True
        self._mode = None

        self._audio_output = QAudioOutput(self)
        self._media = QMediaPlayer(self)
        self._media.setAudioOutput(self._audio_output)
        self._media.mediaStatusChanged.connect(self._on_media_status)
        self._media.errorOccurred.connect(self._on_media_error)

        self._video_sink = QVideoSink(self)
        self._video_sink.videoFrameChanged.connect(self._on_video_frame)
        self._media.setVideoOutput(self._video_sink)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.stop)

    def available_memes(self):
        """Return unique meme names found in the meme directory."""
        if not self.meme_dir.exists():
            return []
        supported = self.IMAGE_EXTENSIONS + self.VIDEO_EXTENSIONS
        names = {
            path.stem
            for path in self.meme_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported
        }
        return sorted(names, key=str.casefold)

    def _find_media_file(self, name):
        requested = str(name).strip()
        if not requested:
            return None
        requested_path = Path(requested)
        supported = self.IMAGE_EXTENSIONS + self.VIDEO_EXTENSIONS
        if requested_path.suffix.lower() in supported:
            candidates = [self.meme_dir / requested_path.name]
        else:
            candidates = [
                self.meme_dir / f"{requested_path.stem}{ext}"
                for ext in supported
            ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _find_audio(self, stem):
        for ext in self.AUDIO_EXTENSIONS:
            path = self.meme_dir / f"{stem}{ext}"
            if path.is_file():
                return path
        return None

    def play(self, name):
        """Play a meme by filename stem. Returns True if a supported file is found."""
        self.stop(emit_finished=False)
        media_path = self._find_media_file(name)
        if media_path is None:
            self.playback_error.emit(
                f"Meme '{name}' was not found in {self.meme_dir}"
            )
            return False

        self._finished_emitted = False
        self._current_file = media_path
        suffix = media_path.suffix.lower()

        if suffix in self.VIDEO_EXTENSIONS:
            self._mode = "video"
            self._has_audio = True  # video playback ends at EndOfMedia
            self._media.setSource(QUrl.fromLocalFile(str(media_path.resolve())))
            self._media.play()
            return True

        if suffix == ".gif":
            self._mode = "gif"
            movie = QMovie(str(media_path))
            if not movie.isValid():
                self._finished_emitted = True
                self._mode = None
                self.playback_error.emit(f"Could not load GIF: {media_path.name}")
                return False
            self._movie = movie
            movie.frameChanged.connect(
                lambda _frame, active_movie=movie:
                    self.frame_changed.emit(active_movie.currentPixmap())
            )
            movie.finished.connect(self._on_movie_finished)
            movie.start()
            self.frame_changed.emit(movie.currentPixmap())
        else:
            self._mode = "image"
            pixmap = QPixmap(str(media_path))
            if pixmap.isNull():
                self._finished_emitted = True
                self._mode = None
                self.playback_error.emit(f"Could not load image: {media_path.name}")
                return False
            self.frame_changed.emit(pixmap)

        audio_path = self._find_audio(media_path.stem)
        if audio_path:
            self._has_audio = True
            self._media.setSource(QUrl.fromLocalFile(str(audio_path.resolve())))
            self._media.play()
        elif suffix != ".gif":
            self._timer.start(self.static_duration_ms)

        return True

    def _on_video_frame(self, frame: QVideoFrame):
        if self._mode != "video" or not frame.isValid():
            return
        image = frame.toImage()
        if not image.isNull():
            self.frame_changed.emit(QPixmap.fromImage(image))

    def _on_movie_finished(self):
        if not self._has_audio:
            self.stop()

    def _on_media_status(self, status):
        if status == QMediaPlayer.EndOfMedia:
            if self._mode == "video" or self._has_audio:
                self.stop()

    def _on_media_error(self, error, message):
        if error != QMediaPlayer.NoError:
            self.playback_error.emit(f"Meme media error: {message}")
            self.stop()

    def stop(self, emit_finished=True):
        """Stop current playback and notify the UI to restore AURA."""
        self._timer.stop()
        if self._movie is not None:
            self._movie.stop()
            self._movie.deleteLater()
            self._movie = None
        self._media.stop()
        self._current_file = None
        self._has_audio = False
        self._mode = None
        if emit_finished and not self._finished_emitted:
            self._finished_emitted = True
            self.finished.emit()
        elif not emit_finished:
            self._finished_emitted = True
