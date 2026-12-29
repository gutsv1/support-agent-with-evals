"""Chat page, website widget and API.

  python -m support_agent.server        # http://127.0.0.1:8000
"""
from __future__ import annotations

import os
import re
import secrets
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .accounts import DEMO
from .agent import SupportAgent
from .auth import read_token
from .config import Settings

WEB = Path(__file__).parent / "web"
MAX_CONVERSATIONS = 1000
MESSAGES_PER_MINUTE = 20
IDEAS = ["How do I cancel my plan?", "Are text reminders included?", "I want to talk to a person"]


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation: str = ""
    customer_token: str = ""
    demo_customer: str = ""


class ContactIn(BaseModel):
    conversation: str
    ticket: str
    email: str = Field(max_length=200, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def create_app(agent: SupportAgent, login_secret: str = "", title: str = "Support", demo: bool = False) -> FastAPI:
    """demo: show the made-up accounts and example questions that go with the bundled articles."""
    app = FastAPI(title="Support agent")
    conversations: OrderedDict[str, dict] = OrderedDict()
    recent: dict[str, deque] = defaultdict(deque)
    lock = threading.Lock()

    def customer_of(body: ChatIn) -> str | None:
        if body.customer_token:
            customer = read_token(login_secret, body.customer_token)
            if not customer:
                raise HTTPException(401, "That sign-in is not valid or has expired.")
            return customer
        # Choosing an account from a list is only for the made-up ones.
        return body.demo_customer if demo and body.demo_customer in DEMO else None

    def limit(address: str) -> None:
        now = time.monotonic()
        with lock:
            if len(recent) > 10_000:
                recent.clear()
            q = recent[address]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= MESSAGES_PER_MINUTE:
                raise HTTPException(429, "Too many messages. Please wait a minute.")
            q.append(now)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(WEB / "chat.html")

    @app.get("/widget.js", include_in_schema=False)
    def widget():
        return FileResponse(WEB / "widget.js", media_type="text/javascript")

    @app.get("/config")
    def config():
        return {"title": title, "real_model": type(agent.model).__name__ != "OfflineModel",
                "ideas": IDEAS if demo else [],
                "demo_customers": {k: v["name"] for k, v in DEMO.items()} if demo else {}}

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/chat")
    def chat(body: ChatIn, request: Request):
        limit(request.client.host if request.client else "")
        customer = customer_of(body)
        with lock:
            conv = conversations.get(body.conversation)
            # A new sign-in starts a new conversation, so one customer's answers never reach another.
            if conv is None or conv["customer"] != customer:
                key = secrets.token_urlsafe(18)
                conv = conversations[key] = {"key": key, "customer": customer, "turns": [], "tickets": set()}
                if len(conversations) > MAX_CONVERSATIONS:
                    conversations.popitem(last=False)
            conversations.move_to_end(conv["key"])
            history = list(conv["turns"])
        out = agent.ask(body.message, customer, history)
        with lock:
            conv["turns"] = [*conv["turns"], {"question": body.message, "answer": out["answer"],
                                              "sources": out["sources"]}][-10:]
            if out["ticket"]:
                conv["tickets"].add(out["ticket"])
        return {"conversation": conv["key"], "answer": re.sub(r"\s*\[[a-z0-9-]+\]", "", out["answer"]),
                "sources": out["sources"], "ticket": out["ticket"], "needs_email": bool(out["ticket"] and not customer),
                "handed_off": out["handed_off"]}

    @app.post("/contact")
    def contact(body: ContactIn):
        """An anonymous visitor leaves an email so a person can answer the ticket."""
        with lock:
            conv = conversations.get(body.conversation)
            if not conv or body.ticket not in conv["tickets"]:
                raise HTTPException(404, "No such ticket in this conversation.")
        if not agent.desk.submit({"type": "contact", "id": body.ticket, "email": body.email}):
            raise HTTPException(503, "Could not save that. Please try again.")
        return {"ok": True}

    return app


def main() -> None:
    import uvicorn

    s = Settings.load()
    demo = s.kb_dir == Settings.kb_dir and not s.accounts_url
    app = create_app(SupportAgent.from_settings(s), s.login_secret, os.environ.get("TITLE") or "Support", demo)
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
