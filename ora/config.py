import os
from pathlib import Path
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Model & Provider Configuration
DEFAULT_PROVIDER: str = "groq"
HOSTED_MODEL: str = "openai/gpt-oss-20b"
LOCAL_MODEL: str = "qwen2.5:1.5b"
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

TEMPERATURE: float = 0.0
MAX_OUTPUT_TOKENS: int = 1024
REQUEST_TIMEOUT: float = 120.0
MAX_RETRIES: int = 1
RATE_LIMIT_MAX_RETRIES: int = 3
MAX_TOTAL_RATE_LIMIT_WAIT_SECONDS: float = 120.0

OLLAMA_TIMEOUT_SECONDS: float = 180.0
OLLAMA_MAX_RETRIES: int = 1
OLLAMA_NUM_CTX: int = 8192
OLLAMA_NUM_GPU: int = 0

# Extraction Configuration
CONTEXT_WINDOW: int = 6
DEFAULT_PROMPT_VERSION: str = "v1"
APP_TIMEZONE_NAME: str = "Asia/Kolkata"
APP_TIMEZONE: ZoneInfo = ZoneInfo(APP_TIMEZONE_NAME)
CACHE_ENABLED: bool = True
CACHE_VERSION: int = 1

# Project Paths
DATA_DIR: Path = PROJECT_ROOT / "data"
MESSAGES_PATH: Path = DATA_DIR / "messages.json"
SPLITS_PATH: Path = DATA_DIR / "split.json"
GOLD_PROMISES_PATH: Path = DATA_DIR / "gold_promises.json"
GOLD_EVENTS_PATH: Path = DATA_DIR / "gold_events.json"

CACHE_DIR: Path = PROJECT_ROOT / "cache"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()

def get_default_model(provider: str | None = None) -> str:
    active_provider = (provider or DEFAULT_PROVIDER).strip().lower()
    if active_provider == "groq":
        return HOSTED_MODEL
    if active_provider == "ollama":
        return LOCAL_MODEL
    raise ValueError(f"Unsupported provider '{active_provider}'. Expected 'groq' or 'ollama'.")

def validate_provider_config(provider: str | None = None) -> None:
    active_provider = (provider or DEFAULT_PROVIDER).strip().lower()
    if active_provider == "groq" and not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in .env before running the hosted Groq provider."
        )
    if active_provider not in {"groq", "ollama"}:
        raise ValueError(f"Unsupported provider '{active_provider}'. Expected 'groq' or 'ollama'.")