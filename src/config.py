import os

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


def get_setting(name):
    """Read configuration from environment variables or Streamlit secrets."""

    value = os.getenv(name)

    if value:
        return value.strip()

    try:
        value = st.secrets.get(name)
        return str(value).strip() if value else None
    except Exception:
        return None


def get_chat_model():
    """Create and return the configured Gemini chat model."""

    api_key = (
        get_setting("GEMINI_API_KEY")
        or get_setting("GOOGLE_API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. "
            "Configure GEMINI_API_KEY in your environment "
            "or Streamlit secrets."
        )

    model_name = (
        get_setting("GEMINI_MODEL")
        or "gemini-3.1-flash-lite"
    )

    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        temperature=0,
        max_retries=2,
    )