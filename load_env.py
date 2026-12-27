"""Load project .env before Hugging Face or API clients read os.environ."""

from __future__ import annotations

from pathlib import Path

ENV_LOADED_FROM: Path | None = None
_initialized = False


def load_project_env() -> Path | None:
    """Load .env from the project root if present. Idempotent."""
    global ENV_LOADED_FROM, _initialized
    if _initialized:
        return ENV_LOADED_FROM
    _initialized = True

    try:
        from dotenv import load_dotenv
    except ImportError:
        return None

    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
        ENV_LOADED_FROM = env_path
        return env_path

    return None


load_project_env()
