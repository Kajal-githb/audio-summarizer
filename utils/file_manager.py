# utils/file_manager.py
from pathlib import Path
import datetime
from .audio_handler import SUMMARIES_DIR, TRANSCRIPTS_DIR, RECORDINGS_DIR

def save_transcript(name: str, text: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_transcript_{ts}.txt"
    path = TRANSCRIPTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return str(path)

def save_summary(name: str, text: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{name}_summary_{ts}.txt"
    path = SUMMARIES_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return str(path)

def prepare_download_bytes(text: str, suggested_filename: str = "summary.txt"):
    b = text.encode("utf-8")
    return b, suggested_filename
