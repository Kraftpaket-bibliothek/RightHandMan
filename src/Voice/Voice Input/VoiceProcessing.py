import json
from pathlib import Path
import sys
from typing import Any, Callable, Optional

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from Voice.VoiceDataTransferProtocol.VDTProtocol import (
    AudioPacket,
    AudioQueue,
    ServerReceiverWorker,
    TCPServer,
)


# ================== Standalone Verb Functions ==================
def create_voice_receiver(
    audio_queue: Optional[AudioQueue] = None,
    on_receive_callback: Optional[Callable[[AudioPacket], None]] = None,
) -> ServerReceiverWorker:
    """Creates a ServerReceiverWorker wired to an AudioQueue and receive callback."""
    if audio_queue is None:
        audio_queue = AudioQueue()
    return ServerReceiverWorker(
        on_receive=on_receive_callback,
        audio_queue=audio_queue,
    )


def decode_pcm_bytes(raw_bytes: bytes, sample_width: int = 2) -> np.ndarray:
    """Converts raw PCM audio bytes into a normalized float32 1D numpy array."""
    if not raw_bytes:
        return np.array([], dtype=np.float32)
    if sample_width == 2:
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
        return pcm / 32768.0
    if sample_width == 4:
        return np.frombuffer(raw_bytes, dtype=np.float32)
    raise ValueError(f"Unsupported sample_width: {sample_width}")


def detect_speech_activity(audio: np.ndarray, threshold: float = 0.01) -> bool:
    """Returns True if the audio chunk's RMS energy exceeds the speech threshold."""
    if audio.size == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(audio))))
    return rms >= threshold


def append_transcript(current_text: str, new_text: str) -> str:
    """Appends a newly transcribed segment to the accumulated transcript."""
    cleaned = new_text.strip()
    if not cleaned:
        return current_text
    if not current_text:
        return cleaned
    return f"{current_text} {cleaned}"


# ================== Speech-to-Text Engine Hierarchy ==================
class BaseSpeechToTextEngine:
    """Base parent class for swappable live speech-to-text engines."""

    def __init__(self, sample_rate: int = 16000, language: str = "en"):
        self.sample_rate = sample_rate
        self.language = language
        self._buffer = np.array([], dtype=np.float32)

    def load_model(self) -> None:
        """Loads the underlying STT model into memory."""
        raise NotImplementedError("Subclasses must implement load_model().")

    def transcribe_chunk(self, audio: np.ndarray) -> Optional[str]:
        """Processes an incoming audio chunk and returns transcribed text if ready."""
        raise NotImplementedError("Subclasses must implement transcribe_chunk().")

    def flush(self) -> Optional[str]:
        """Flushes any remaining buffered audio and returns final text."""
        return None

    def reset(self) -> None:
        """Clears internal audio buffers."""
        self._buffer = np.array([], dtype=np.float32)


class VoskSpeechToTextEngine(BaseSpeechToTextEngine):
    """Streaming STT wrapper using Vosk for low-lag chunk-by-chunk recognition."""

    def __init__(self, model_path: str, sample_rate: int = 16000, language: str = "en"):
        super().__init__(sample_rate=sample_rate, language=language)
        self.model_path = model_path
        self._model: Any = None
        self._recognizer: Any = None

    def load_model(self) -> None:
        from vosk import KaldiRecognizer, Model  # type: ignore

        self._model = Model(self.model_path)
        self._recognizer = KaldiRecognizer(self._model, self.sample_rate)

    def transcribe_chunk(self, audio: np.ndarray) -> Optional[str]:
        if self._recognizer is None:
            self.load_model()
        pcm_int16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        assert self._recognizer is not None
        if self._recognizer.AcceptWaveform(pcm_int16):
            result = json.loads(self._recognizer.Result())
            return result.get("text") or None
        return None

    def flush(self) -> Optional[str]:
        if self._recognizer is None:
            return None
        result = json.loads(self._recognizer.FinalResult())
        return result.get("text") or None


class FasterWhisperSpeechToTextEngine(BaseSpeechToTextEngine):
    """Buffered STT wrapper using faster-whisper for higher-accuracy transcription."""

    def __init__(
        self,
        model_size: str = "tiny",
        sample_rate: int = 16000,
        language: str = "en",
        min_chunk_seconds: float = 1.5,
        vad_threshold: float = 0.01,
    ):
        super().__init__(sample_rate=sample_rate, language=language)
        self.model_size = model_size
        self.min_chunk_samples = int(min_chunk_seconds * sample_rate)
        self.vad_threshold = vad_threshold
        self._model: Any = None

    def load_model(self) -> None:
        from faster_whisper import WhisperModel  # type: ignore

        self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")

    def transcribe_chunk(self, audio: np.ndarray) -> Optional[str]:
        if audio.size == 0:
            return None
        self._buffer = np.concatenate([self._buffer, audio])
        if len(self._buffer) < self.min_chunk_samples:
            return None
        return self.flush()

    def flush(self) -> Optional[str]:
        if self._buffer.size == 0:
            return None
        segment_audio = self._buffer
        self.reset()
        if not detect_speech_activity(segment_audio, threshold=self.vad_threshold):
            return None
        if self._model is None:
            self.load_model()
        assert self._model is not None
        segments, _ = self._model.transcribe(segment_audio, language=self.language)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text or None


# ================== Live Pipeline Connector ==================
class LiveSpeechProcessor:
    """Connects ServerReceiverWorker / TCPServer to a BaseSpeechToTextEngine."""

    def __init__(
        self,
        engine: BaseSpeechToTextEngine,
        on_text: Optional[Callable[[str], None]] = None,
    ):
        self.engine = engine
        self.on_text = on_text
        self.transcript = ""
        self.receiver = create_voice_receiver(on_receive_callback=self._handle_packet)

    def _handle_packet(self, packet: AudioPacket) -> None:
        audio = (
            decode_pcm_bytes(packet.chunk) # type: ignore
            if isinstance(packet.chunk, (bytes, bytearray))
            else np.asarray(packet.chunk, dtype=np.float32)
        )
        text = self.engine.transcribe_chunk(audio)
        if text:
            self.transcript = append_transcript(self.transcript, text)
            if self.on_text is not None:
                self.on_text(text)

    def start_server(self, host: str, port: int = 0) -> TCPServer:
        """Starts the receiver worker and TCPServer to accept chunks from VoiceInput.py."""
        self.receiver.start()
        server = TCPServer(self.receiver, host=host, port=port)
        server.start()
        return server

    def stop(self, server: Optional[TCPServer] = None) -> None:
        """Flushes remaining audio and stops the receiver and optional TCPServer."""
        final_text = self.engine.flush()
        if final_text:
            self.transcript = append_transcript(self.transcript, final_text)
            if self.on_text is not None:
                self.on_text(final_text)
        if server is not None:
            server.stop()
            server.join()
        self.receiver.stop()
        self.receiver.join()
