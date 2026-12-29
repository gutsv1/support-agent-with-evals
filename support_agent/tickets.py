"""Tickets for a person: saved to a file first, then posted to a helpdesk or chat webhook."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import httpx

log = logging.getLogger(__name__)


class TicketDesk:
    def __init__(self, path: Path | None = None, webhook: str = ""):
        self.path, self.webhook = path, webhook
        self.lock = threading.Lock()

    def submit(self, event: dict) -> bool:
        """True if at least one place has the ticket. With nowhere configured it is kept in memory only."""
        if not self.path and not self.webhook:
            return True
        return any([self._save(event), self._post(event)])

    def _save(self, event: dict) -> bool:
        if not self.path:
            return False
        try:
            with self.lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            return True
        except OSError as exc:
            log.error("ticket %s not saved to file: %s", event["id"], exc)
            return False

    def _post(self, event: dict) -> bool:
        if not self.webhook:
            return False
        if event["type"] == "ticket":
            summary = f"New ticket {event['id']}: {event['question']} (reason: {event['reason']})"
        else:
            summary = f"Ticket {event['id']}: the customer left {event['email']}"
        # Slack and Google Chat read "text", Discord reads "content"; a helpdesk can use every field.
        body = {"text": summary, "content": summary[:1900], **event}
        for _ in range(2):
            try:
                httpx.post(self.webhook, json=body, timeout=5).raise_for_status()
                return True
            except httpx.HTTPError as exc:
                error = type(exc).__name__  # the URL is a secret, so it is never logged
        log.error("ticket %s not delivered to the webhook: %s", event["id"], error)
        return False
