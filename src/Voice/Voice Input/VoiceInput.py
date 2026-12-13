import os
import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from Voice.VoiceDataTransferProtocol.VDTProtocol import (
    AudioQueue,
    SenderWorker,
    TCPTransport,
)


def create_voice_sender(
    host: str,
    port: int,
    retry_limit: int = 3,
    retry_delay: float = 0.5,
) -> tuple[SenderWorker, TCPTransport]:
    audio_queue = AudioQueue()
    transport = TCPTransport(host=host, port=port)
    sender = SenderWorker(
        send_fn=transport,
        audio_queue=audio_queue,
        retry_limit=retry_limit,
        retry_delay=retry_delay,
    )
    return sender, transport


"""if __name__ == "__main__":
    host = os.environ["VDT_HOST"]
    port = int(os.environ["VDT_PORT"])

    sender, transport = create_voice_sender(host=host, port=port)
    sender.start()

    try:
        # Example: feed audio chunks one by one into the sender's queue
        for i in range(5):
            sender.enqueue_chunk(f"voice_chunk_{i}".encode("utf-8"))
    finally:
        sender.stop()
        sender.join()
        transport.close()"""
