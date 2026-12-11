from dataclasses import dataclass, field
import pickle
import queue
import socket
import struct
import threading
import time
from typing import Any, Callable, Optional, Set


@dataclass
class AudioPacket:
    seq_num: int
    chunk: Any
    timestamp: float = field(default_factory=time.time)


class AudioQueue:
    def __init__(self, maxsize: int = 0):
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)

    def put(self, item: Any, block: bool = True, timeout: Optional[float] = None) -> None:
        self._queue.put(item, block=block, timeout=timeout)

    def get(self, block: bool = True, timeout: Optional[float] = None) -> Any:
        return self._queue.get(block=block, timeout=timeout)

    def qsize(self) -> int:
        return self._queue.qsize()

    def empty(self) -> bool:
        return self._queue.empty()

    def task_done(self) -> None:
        self._queue.task_done()

    def join(self) -> None:
        self._queue.join()


class BaseVoiceWorker(threading.Thread):
    def __init__(self, audio_queue: Optional[AudioQueue] = None, retry_limit: int = 3):
        super().__init__()
        self.audio_queue = audio_queue if audio_queue is not None else AudioQueue()
        self.retry_limit = retry_limit
        self._running = True

    def push_item(self, item: Any) -> None:
        self.audio_queue.put(item)

    def pop_item(self, timeout: float = 0.5) -> Optional[Any]:
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def process_item(self, item: Any) -> None:
        raise NotImplementedError("Subclasses must implement process_item().")

    def run(self) -> None:
        while self._running or not self.audio_queue.empty():
            item = self.pop_item(timeout=0.5)
            if item is None:
                continue
            try:
                self.process_item(item)
            finally:
                self.audio_queue.task_done()

    def stop(self) -> None:
        self._running = False

    def join(self, timeout: Optional[float] = None) -> None:
        super().join(timeout=timeout)


class SenderWorker(BaseVoiceWorker):
    def __init__(
        self,
        send_fn: Callable[[AudioPacket], int],
        audio_queue: Optional[AudioQueue] = None,
        retry_limit: int = 3,
        retry_delay: float = 0.5,
    ):
        super().__init__(audio_queue=audio_queue, retry_limit=retry_limit)
        self.send_fn = send_fn
        self.retry_delay = retry_delay
        self._seq_counter = 0

    def enqueue_chunk(self, chunk: Any) -> None:
        self.push_item(chunk)

    def process_item(self, item: Any) -> None:
        packet = AudioPacket(seq_num=self._seq_counter, chunk=item)
        self._seq_counter += 1
        self._send_with_retry(packet)

    def _send_with_retry(self, packet: AudioPacket) -> bool:
        for attempt in range(1, self.retry_limit + 1):
            try:
                ack_seq = self.send_fn(packet)
                if ack_seq == packet.seq_num:
                    return True
                raise ValueError(f"Mismatched ACK: expected {packet.seq_num}, got {ack_seq}")
            except Exception as e:
                print(f"[Sender] Attempt {attempt}/{self.retry_limit} failed for seq={packet.seq_num}: {e}")
                if attempt < self.retry_limit:
                    time.sleep(self.retry_delay)

        print(f"[Sender] FAILURE: Max retries reached for seq={packet.seq_num}. Dropping packet.")
        return False


class ServerReceiverWorker(BaseVoiceWorker):
    def __init__(
        self,
        on_receive: Optional[Callable[[AudioPacket], None]] = None,
        audio_queue: Optional[AudioQueue] = None,
    ):
        super().__init__(audio_queue=audio_queue)
        self.on_receive = on_receive
        self._seen_seqs: Set[int] = set()
        self._seq_lock = threading.Lock()

    def receive_packet(self, packet: AudioPacket) -> int:
        with self._seq_lock:
            if packet.seq_num not in self._seen_seqs:
                self._seen_seqs.add(packet.seq_num)
                self.push_item(packet)
        return packet.seq_num

    def process_item(self, item: AudioPacket) -> None:
        """Handles a validated packet from the server queue."""
        if self.on_receive is not None:
            self.on_receive(item)
        else:
            print(f"[Server] Processed seq={item.seq_num}, chunk={item.chunk}")


class BaseTransport:
    def send(self, packet: AudioPacket) -> int:
        raise NotImplementedError("Subclasses must implement send().")

    def __call__(self, packet: AudioPacket) -> int:
        return self.send(packet)

    def close(self) -> None:
        pass


class LocalTransport(BaseTransport):
    def __init__(self, receiver: ServerReceiverWorker):
        self.receiver = receiver

    def send(self, packet: AudioPacket) -> int:
        return self.receiver.receive_packet(packet)


def _send_framed(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed before receiving expected bytes.")
        buf.extend(chunk)
    return bytes(buf)


def _recv_framed(sock: socket.socket) -> bytes:
    (length,) = struct.unpack("!I", _recv_exact(sock, 4))
    return _recv_exact(sock, length)


class TCPTransport(BaseTransport):
    def __init__(self, host: str, port: int, timeout: float = 1.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None

    def _ensure_connected(self) -> socket.socket:
        if self._sock is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(self.timeout)
            self._sock = sock
        return self._sock

    def send(self, packet: AudioPacket) -> int:
        try:
            sock = self._ensure_connected()
            _send_framed(sock, pickle.dumps(packet))
            (ack_seq,) = struct.unpack("!I", _recv_exact(sock, 4))
            return ack_seq
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


class TCPServer(threading.Thread):
    def __init__(self, receiver: ServerReceiverWorker, host: str = "127.0.0.1", port: int = 0):
        super().__init__(daemon=True)
        self.receiver = receiver
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen()
        self._sock.settimeout(0.5)
        self.host, self.port = self._sock.getsockname()
        self._running = True

    def run(self) -> None:
        while self._running:
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                while self._running:
                    try:
                        packet: AudioPacket = pickle.loads(_recv_framed(conn))
                        ack_seq = self.receiver.receive_packet(packet)
                        conn.sendall(struct.pack("!I", ack_seq))
                    except ConnectionError:
                        break
                    except Exception as e:
                        print(f"[TCPServer] Error handling connection: {e}")
                        break

    def stop(self) -> None:
        self._running = False
        self._sock.close()