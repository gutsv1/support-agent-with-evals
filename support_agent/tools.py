"""The agent's tools. Account data is bound to the signed-in customer, never to model input."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

from langchain_core.tools import tool

from .accounts import Accounts
from .retrieval import Hit, Retriever


@dataclass
class Session:
    customer_id: str | None = None          # set by the login layer, not by the model
    ticket: dict | None = None
    found: dict[str, Hit] = field(default_factory=dict)   # best passage per article found in this run
    account_read: bool = False              # True only once real account data came back
    account: str | None = None              # what the lookup returned, so it runs once per question

    @property
    def sources(self) -> set[str]:
        return set(self.found) | ({"account"} if self.account_read else set())

    def read_account(self, accounts: Accounts) -> str:
        if not self.customer_id:
            return "NOT_SIGNED_IN"
        if self.account is None:
            try:
                record = accounts.get(self.customer_id)
                self.account = json.dumps(record)[:4000] if record else "ACCOUNT_NOT_FOUND"
                self.account_read = bool(record)
            except Exception:
                self.account = "ACCOUNT_UNAVAILABLE"
        return self.account

    def open_ticket(self, reason: str) -> str:
        """At most one ticket per question."""
        if self.ticket is None:
            self.ticket = {"id": f"T-{uuid.uuid4().hex[:8].upper()}", "customer_id": self.customer_id,
                           "reason": reason}
        return self.ticket["id"]


def build_tools(session: Session, retriever: Retriever, min_score: float, accounts: Accounts):
    @tool
    def search_help(query: str) -> str:
        """Search the help articles. Returns matching passages, each with its article id."""
        hits = [h for h in retriever.search(query) if h.score >= min_score]
        for h in hits:
            session.found.setdefault(h.article, h)
        if not hits:
            return "NO_RELEVANT_ARTICLE"
        return "\n\n".join(f"[{h.article}]\n{h.text}" for h in hits)

    @tool
    def get_my_account() -> str:
        """The signed-in customer's own account record. Cite it as [account]."""
        return session.read_account(accounts)

    @tool
    def hand_off_to_human(reason: str) -> str:
        """Open a ticket for a person on the team, with a short reason."""
        return session.open_ticket(reason)

    return [search_help, get_my_account, hand_off_to_human]
