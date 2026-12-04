
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Load environment variables from the root .env file.
load_dotenv()


def get_chat_model():
    """Create and return the configured Gemini chat model."""

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. "
            "Please configure GEMINI_API_KEY in your .env file."
        )

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.1-flash-lite"
    )

    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        temperature=0,
        max_retries=2
    )
