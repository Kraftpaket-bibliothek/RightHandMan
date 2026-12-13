import os
import sys
from pathlib import Path
from typing import Callable, Optional
import numpy as np
#Need to import CTC Decoder Python.
from dataclasses import dataclass, field
from scipy.signal import windows, dct # type: ignore
from typing import List,Any
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.VoiceDataTransferProtocol.VDTProtocol import (
    AudioPacket,
    AudioQueue,
    ServerReceiverWorker,
)
WORDS=""
FINAL_TEXT=""
#==================All Data classes===============
@dataclass
class SpectrogramData:
    frame_index: int
    time_start: float  
    frame_duration: float 
    raw_fft_magnitude: np.ndarray  
    log_mel_energies: np.ndarray 
    sample_rate: int
    frame_size: int

@dataclass
class PhonemeSequence:
    sequence_id: int  
    phonemes: List[str]  
    confidence_score: float  
    processing_time_ms: float 
    acoustic_features_ref: Any 
    language_context: str = "Unknown"

#===========Functions for the Math==================
def create_voice_receiver(
    audio_queue: Optional[AudioQueue] = None,
    on_receive_callback: Optional[Callable[[AudioPacket], None]] = None,
) -> ServerReceiverWorker:
    if audio_queue is None:
        audio_queue = AudioQueue()

    receiver = ServerReceiverWorker(
        on_receive=on_receive_callback,
        audio_queue=audio_queue
    )
    return receiver


def calculate_mfccs(
    audio_chunk: np.ndarray, 
    n_mfcc: int = 13,
    frame_size: int = 400,  # Standard frame size (e.g., 20-30ms frames)
    hop_length: int = 160,  # Standard hop size (e.g., 10ms overlap)
) -> np.ndarray:
    if audio_chunk.ndim != 1:
        raise ValueError("Input audio_chunk must be a 1D array.")
    num_frames = (len(audio_chunk) - frame_size) // hop_length + 1
    if num_frames <= 0:
        return np.array([])
    mfccs_list = []
    for i in range(num_frames):
        start = i * hop_length
        end = start + frame_size
        if end > len(audio_chunk):
            break
        frame = audio_chunk[start:end]
        window = windows.hamming(frame.shape[0])
        windowed_signal = frame * window
        fft_result = np.fft.rfft(windowed_signal)
        magnitude = np.abs(fft_result)
        log_mel_spectrum = np.log(magnitude + 1e-9) 
        mfccs = dct(log_mel_spectrum, type=2)
        if len(mfccs) > n_mfcc:
            mfccs = mfccs[:n_mfcc]
        elif len(mfccs) < n_mfcc:
            mfccs = np.pad(mfccs, (0, n_mfcc - len(mfccs)), 'constant')
        mfccs_list.append(mfccs)
    return np.array(mfccs_list)

def short_time_fourier_transform(audio_chunk: np.ndarray, sample_rate: int) -> np.ndarray:
    N = len(audio_chunk)
    window = windows.hamming(N)
    windowed_signal = audio_chunk * window
    fft_result = np.fft.rfft(windowed_signal)
    return fft_result

#============Language Model====================
