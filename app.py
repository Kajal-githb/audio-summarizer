# app.py
import streamlit as st
from pathlib import Path
import os
import tempfile
import time

from utils.audio_handler import bytes_from_base64, save_audio_bytes, convert_to_wav, RECORDINGS_DIR
from utils.transcription import transcribe
from utils.summarizer import summarize
from utils.file_manager import save_transcript, save_summary, prepare_download_bytes

# Use the audiorecorder component
from audiorecorder import audiorecorder

st.set_page_config(page_title="Audio → Transcript → Summary", layout="wide")

# Load CSS
css_path = Path("assets/styles.css")
if css_path.exists():
    with open(css_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("🎙️ Audio → Transcription → Summarizer")

st.markdown(
    """
Instructions:
- Record audio in-browser with Start / Stop, or upload an audio file.
- Click **Transcribe** to convert audio to text (Whisper local or OpenAI API).
- Click **Summarize** to create a concise summary. Download or save summaries to server.
"""
)

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1) Record audio (browser)")
    st.write("Start and Stop to record. The recording will appear below when you stop.")
    audio_bytes = audiorecorder("Click to record", "Stop recording")

    if isinstance(audio_bytes, bytes) and len(audio_bytes) > 0:
        st.success("Recording captured.")
        # Save raw bytes as webm (audiorecorder returns webm)
        tmp_name = f"recording_{int(time.time())}.webm"
        recorded_path = save_audio_bytes(tmp_name, audio_bytes)
        st.audio(audio_bytes)
        st.session_state["last_audio_path"] = recorded_path
    else:
        st.info("No recording yet.")

with col2:
    st.header("2) Or upload audio file")
    uploaded = st.file_uploader("Upload file (wav, mp3, m4a, webm)", type=["wav", "mp3", "m4a", "webm", "ogg"])
    if uploaded is not None:
        # Save uploaded file
        save_path = RECORDINGS_DIR / f"upload_{int(time.time())}_{uploaded.name}"
        with open(save_path, "wb") as f:
            f.write(uploaded.read())
        st.success(f"Saved upload to {save_path}")
        st.audio(save_path)
        st.session_state["last_audio_path"] = str(save_path)

st.markdown("---")
st.header("Transcription & Summarization")

# Options
col3, col4, col5 = st.columns([1, 1, 1])
with col3:
    backend_choice = st.selectbox("Transcription backend preference", options=["local", "openai"], index=0)
    whisper_size = st.selectbox("Whisper model size (if using local)", options=["tiny", "base", "small", "medium", "large"], index=2)
    language = st.text_input("Language code (optional, e.g., en)", value="")

with col4:
    summarize_backend = st.selectbox("Summarization backend preference", options=["transformers", "openai"], index=0)
    max_len = st.number_input("Summary max length (tokens approx)", min_value=50, max_value=512, value=150)

with col5:
    st.write("Server-side save options")
    save_summaries_on_server = st.checkbox("Save transcripts & summaries on server (data/)", value=True)

# Transcribe button
if st.button("🔊 Transcribe"):
    audio_path = st.session_state.get("last_audio_path")
    if not audio_path:
        st.error("No audio found. Record or upload audio first.")
    else:
        # Convert to WAV for better compatibility
        wav_path = convert_to_wav(audio_path)
        st.info(f"Converted audio to WAV: {wav_path}")
        try:
            transcription = transcribe(wav_path, prefer=backend_choice, whisper_model_size=whisper_size, language=(language or None))
            st.session_state["transcription"] = transcription
            st.success("Transcription complete.")
            if save_summaries_on_server:
                tpath = save_transcript(Path(wav_path).stem, transcription)
                st.write(f"Transcript saved: `{tpath}`")
        except Exception as e:
            st.exception(e)

# Show transcription
if "transcription" in st.session_state:
    st.subheader("Transcribed Text")
    st.text_area("Transcript", value=st.session_state["transcription"], height=200)
    # Download transcript
    tbytes, tfname = prepare_download_bytes(st.session_state["transcription"], suggested_filename="transcript.txt")
    st.download_button("Download Transcript", data=tbytes, file_name=tfname)

# Summarize
if st.button("✂️ Summarize"):
    if "transcription" not in st.session_state:
        st.error("No transcript available. Transcribe first.")
    else:
        try:
            summary = summarize(st.session_state["transcription"], prefer=summarize_backend, max_length=int(max_len))
            st.session_state["summary"] = summary
            st.success("Summary generated.")
            if save_summaries_on_server:
                spath = save_summary("session", summary)
                st.write(f"Summary saved: `{spath}`")
        except Exception as e:
            st.exception(e)

if "summary" in st.session_state:
    st.subheader("Summary")
    st.text_area("Summary", value=st.session_state["summary"], height=160)
    sbytes, sfname = prepare_download_bytes(st.session_state["summary"], suggested_filename="summary.txt")
    st.download_button("Download Summary", data=sbytes, file_name=sfname)

st.markdown("---")
st.markdown("**Notes / Troubleshooting**")
st.markdown(
"""
- If you want to use the OpenAI API for transcription/summarization set environment variable `OPENAI_API_KEY` before launching Streamlit.
- Local Whisper will download models the first time you run it (large files!). Choose smaller model sizes if you want speed over accuracy.
- If you run into errors about `ffmpeg`, install FFmpeg on your system (required by pydub).
"""
)
