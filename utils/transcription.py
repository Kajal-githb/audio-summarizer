# utils/transcription.py
import os
from pathlib import Path
from typing import Optional
import logging

# Attempt to import local whisper
try:
    import whisper
    HAS_WHISPER = True
except Exception:
    HAS_WHISPER = False

import openai
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

MODEL_CACHE = {}

def load_whisper_model(size: str = "small"):
    """
    Load whisper local model once.
    size: tiny, base, small, medium, large
    """
    if not HAS_WHISPER:
        raise RuntimeError("Local whisper package not available. Install from github.com/openai/whisper or set OPENAI_API_KEY for API transcription.")
    if size not in MODEL_CACHE:
        MODEL_CACHE[size] = whisper.load_model(size)
    return MODEL_CACHE[size]

def transcribe_local(audio_path: str, model_size: str = "small", language: Optional[str] = None) -> str:
    """
    Transcribe using local Whisper.
    """
    model = load_whisper_model(model_size)
    options = {}
    if language:
        options["language"] = language
    result = model.transcribe(audio_path, **options)
    text = result.get("text", "").strip()
    return text

def transcribe_openai(audio_path: str, model: str = "whisper-1") -> str:
    """
    Transcribe using OpenAI Whisper API. Requires OPENAI_API_KEY env var.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set for OpenAI transcription.")
    # openai expects a file-like object
    with open(audio_path, "rb") as f:
        # For newer openai library versions the method might be openai.Audio.transcribe
        try:
            resp = openai.Audio.transcriptions.create(model=model, file=f)
            # resp format may vary; commonly resp["text"]
            text = resp.get("text") or resp.get("transcript") or ""
            return text.strip()
        except AttributeError:
            # older usage
            resp = openai.Audio.transcribe(model=model, file=f)
            return resp.get("text", "").strip()

def transcribe(audio_path: str, prefer: str = "local", whisper_model_size: str = "small", language: Optional[str] = None) -> str:
    """
    High-level transcription function.
    prefer: 'local' or 'openai' (if local not available, tries fallback)
    """
    audio_path = str(audio_path)
    if prefer == "local" and HAS_WHISPER:
        try:
            return transcribe_local(audio_path, whisper_model_size, language)
        except Exception as e:
            logging.exception("Local whisper failed, trying OpenAI API fallback.")
            if OPENAI_API_KEY:
                return transcribe_openai(audio_path)
            raise
    elif prefer == "openai":
        if OPENAI_API_KEY:
            return transcribe_openai(audio_path)
        elif HAS_WHISPER:
            return transcribe_local(audio_path, whisper_model_size, language)
        else:
            raise RuntimeError("No transcription backend available (no local whisper and no OPENAI_API_KEY).")
    else:
        # default attempt: try local then openai
        if HAS_WHISPER:
            return transcribe_local(audio_path, whisper_model_size, language)
        if OPENAI_API_KEY:
            return transcribe_openai(audio_path)
        raise RuntimeError("No transcription backend available (no local whisper and no OPENAI_API_KEY).")
