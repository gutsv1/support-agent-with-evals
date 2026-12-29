"""Settings from environment variables or a .env file. Every setting has a working default."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    company: str = "a booking software product"
    model: str = ""              # empty: the offline stand-in
    base_url: str = ""           # any OpenAI-compatible API, for example Ollama
    api_key: str = ""
    timeout: float = 60
    kb_dir: Path = ROOT / "kb"
    min_score: float = 0.3264    # chosen in evals/ for the bundled articles
    accounts_url: str = ""
    accounts_token: str = ""
    ticket_webhook: str = ""
    ticket_file: Path = ROOT / "data" / "tickets.jsonl"
    log_file: Path | None = None
    login_secret: str = ""

    @classmethod
    def load(cls) -> "Settings":
        load_dotenv(ROOT / ".env")

        def env(name, default=""):
            return os.environ.get(name, "").strip() or default

        def path(name, default):
            return (ROOT / env(name)).resolve() if env(name) else default

        return cls(
            company=env("COMPANY", cls.company),
            model=env("AGENT_MODEL"),
            base_url=env("AGENT_BASE_URL"),
            api_key=env("AGENT_API_KEY"),
            timeout=float(env("AGENT_TIMEOUT", cls.timeout)),
            kb_dir=path("KB_DIR", cls.kb_dir),
            min_score=float(env("MIN_SCORE", cls.min_score)),
            accounts_url=env("ACCOUNTS_URL"),
            accounts_token=env("ACCOUNTS_TOKEN"),
            ticket_webhook=env("TICKET_WEBHOOK_URL"),
            ticket_file=path("TICKET_FILE", cls.ticket_file),
            log_file=path("LOG_FILE", None),
            login_secret=env("LOGIN_SECRET"),
        )
