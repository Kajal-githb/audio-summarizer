# utils/summarizer.py
from typing import Optional
import os
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
import logging

# Try transformers pipeline
try:
    from transformers import pipeline
    _summ_pipeline = pipeline("summarization", model="facebook/bart-large-cnn")
    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False

# openai fallback
import openai

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

def summarize_transformers(text: str, max_length: int = 150, min_length: int = 30) -> str:
    if not HAS_TRANSFORMERS:
        raise RuntimeError("Transformers summarization pipeline not available.")
    # long texts should be chunked; for brevity, this naive method will summarize directly.
    # For long inputs consider chunking and combining summaries.
    summary_list = _summ_pipeline(text, max_length=max_length, min_length=min_length, truncation=True)
    if isinstance(summary_list, list) and len(summary_list) > 0:
        return summary_list[0].get("summary_text", "").strip()
    return ""

def summarize_openai(text: str, engine: str = "gpt-4o-mini", max_tokens: int = 256) -> str:
    """
    Use OpenAI (chat completions) to create a concise summary. This requires OPENAI_API_KEY.
    Adjust engine/model name as per availability/your account.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set for OpenAI summarization.")
    prompt = (
        "Summarize the following text in a concise, readable paragraph (3-6 sentences):\n\n"
        f"{text}\n\nSummary:"
    )
    # Use Chat Completions if available; fall back to text completion
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",  # change if not available in your account
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.2,
        )
        choices = resp.get("choices", [])
        if choices:
            return choices[0]["message"]["content"].strip()
    except Exception as e:
        logging.exception("OpenAI chat completion failed; trying completion endpoint")
        try:
            resp = openai.Completion.create(
                engine="text-davinci-003",
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.2,
            )
            return resp["choices"][0]["text"].strip()
        except Exception:
            raise
    return ""

def summarize(text: str, prefer: str = "transformers", **kwargs) -> str:
    """
    prefer: 'transformers' or 'openai'. Will fallback if the preferred engine is missing.
    """
    if prefer == "transformers" and HAS_TRANSFORMERS:
        try:
            return summarize_transformers(text, **kwargs)
        except Exception:
            if OPENAI_API_KEY:
                return summarize_openai(text, **kwargs)
            raise
    elif prefer == "openai" and OPENAI_API_KEY:
        return summarize_openai(text, **kwargs)
    else:
        # fallback order: transformers -> openai
        if HAS_TRANSFORMERS:
            return summarize_transformers(text, **kwargs)
        if OPENAI_API_KEY:
            return summarize_openai(text, **kwargs)
        raise RuntimeError("No summarization backend available (no transformers & no OPENAI_API_KEY).")
