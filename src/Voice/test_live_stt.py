import os
from pathlib import Path
import sys
import time

import sounddevice as sd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.Voice.VoiceProcessing import LiveSpeechProcessor, VoskSpeechToTextEngine # type: ignore
from src.VoiceDataTransferProtocol.VDTProtocol import ( # type: ignore
    AudioQueue,
    LocalTransport,
    SenderWorker,
)


def run_live_microphone_test(model_path: str, sample_rate: int = 16000) -> None:
    """Streams live microphone audio through SenderWorker -> LiveSpeechProcessor (Vosk)."""
    engine = VoskSpeechToTextEngine(model_path=model_path, sample_rate=sample_rate)
    engine.load_model()

    processor = LiveSpeechProcessor(
        engine=engine,
        on_text=lambda text: print(f"[Transcript] {text}"),
    )
    processor.receiver.start()

    sender = SenderWorker(
        send_fn=LocalTransport(processor.receiver),
        audio_queue=AudioQueue(),
    )
    sender.start()

    print("Listening... Speak into your microphone. Press Ctrl+C to stop.")
    try:
        with sd.RawInputStream(
            samplerate=sample_rate,
            blocksize=4000,
            dtype="int16",
            channels=1,
            callback=lambda indata, frames, time_info, status: sender.enqueue_chunk(bytes(indata)),
        ):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        sender.stop()
        sender.join()
        processor.stop()


if __name__ == "__main__":
    model_path = os.environ.get("VOSK_MODEL_PATH", "")
    if not model_path:
        print("Set VOSK_MODEL_PATH to your downloaded Vosk model directory (e.g. vosk-model-small-en-us-0.15).")
        sys.exit(1)
    run_live_microphone_test(model_path=model_path)
