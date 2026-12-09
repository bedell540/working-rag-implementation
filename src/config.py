import os
from pathlib import Path


def load_env(env_path: str | Path | None = None) -> None:
    """Load key-value pairs from a .env file into os.environ if not already present."""
    if env_path is None:
        # Search current working directory, then repo root (parent of src)
        candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
        target = next((p for p in candidates if p.is_file()), None)
    else:
        target = Path(env_path) if Path(env_path).is_file() else None

    if not target:
        return

    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("'\"")
            # Do not overwrite existing environment variables
            if key not in os.environ:
                os.environ[key] = val


# Load .env automatically upon import
load_env()


def get_embedding_provider() -> str:
    """Detect whether to use Google (Vertex AI / Gemini) or local Ollama.

    Auto-detection priority:
    1. Explicit EMBEDDING_PROVIDER environment variable ('google', 'vertexai', 'gemini', 'ollama').
    2. Google Vertex AI flag: GOOGLE_GENAI_USE_VERTEXAI in ('true', '1', 'yes').
    3. Gemini API key: GEMINI_API_KEY is non-empty and not the placeholder 'change-me'.
    4. Google Application Credentials: GOOGLE_APPLICATION_CREDENTIALS is set and exists.
    5. Fallback: 'ollama'.
    """
    explicit = os.environ.get("EMBEDDING_PROVIDER", "").strip().lower()
    if explicit in ("google", "vertexai", "gemini", "vertex"):
        return "google"
    if explicit == "ollama":
        return "ollama"

    vertex_flag = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
    if vertex_flag in ("true", "1", "yes"):
        return "google"

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key and gemini_key != "change-me":
        return "google"

    google_creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if google_creds and Path(google_creds).exists():
        return "google"

    return "ollama"


def get_default_model(provider: str) -> str:
    """Return default embedding model name for the given provider."""
    if provider in ("google", "vertexai", "gemini", "vertex"):
        return os.environ.get("GOOGLE_EMBEDDING_MODEL", "text-embedding-004")
    return os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
