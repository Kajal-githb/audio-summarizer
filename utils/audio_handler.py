# utils/audio_handler.py
import os
import base64
from pathlib import Path
from pydub import AudioSegment
import io
import soundfile as sf

DATA_DIR = Path("data")
RECORDINGS_DIR = DATA_DIR / "recordings"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
SUMMARIES_DIR = DATA_DIR / "summaries"

for d in (RECORDINGS_DIR, TRANSCRIPTS_DIR, SUMMARIES_DIR):
    d.mkdir(parents=True, exist_ok=True)

def save_audio_bytes(filename: str, audio_bytes: bytes) -> str:
    """
    Save raw audio bytes to a wav file (filename relative to data/recordings).
    audio_bytes expected to be raw bytes of a file (e.g., webm/wav/mp3 from browser).
    Returns the full path to saved file.
    """
    filepath = RECORDINGS_DIR / filename
    with open(filepath, "wb") as f:
        f.write(audio_bytes)
    return str(filepath)

def convert_to_wav(input_path: str, output_path: str = None) -> str:
    """
    Convert input audio to 16kHz WAV mono using pydub.
    Returns path to WAV file.
    """
    input_path = str(input_path)
    if output_path is None:
        output_path = str(Path(input_path).with_suffix(".wav"))
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    audio.export(output_path, format="wav")
    return output_path

def bytes_from_base64(base64_str: str) -> bytes:
    """If you receive a data:audio/...;base64,strip header and return bytes."""
    if "," in base64_str:
        base64_str = base64_str.split(",", 1)[1]
    return base64.b64decode(base64_str)

def write_text_file(relpath: str, text: str) -> str:
    path = Path(relpath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return str(path)
