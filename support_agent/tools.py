"""The agent's tools. Account data is bound to the signed-in customer, never to model input."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from langchain_core.tools import tool

from .retrieval import Retriever

# Fictional accounts. In a real deployment this is a CRM or billing API call.
ACCOUNTS = {
    "cust_001": {"name": "Riverside Physio", "plan": "Team", "next_invoice": "2027-01-14", "status": "active"},
    "cust_002": {"name": "Oak Barbers", "plan": "Starter", "next_invoice": "2027-01-03", "status": "past due"},
}


@dataclass
class Session:
    customer_id: str | None = None          # set by the login layer, not by the model
    tickets: list[dict] = field(default_factory=list)
    retrieved: set[str] = field(default_factory=set)
    account_read: bool = False             # True only once the tool returned real account data


def build_tools(session: Session, retriever: Retriever, min_score: float):
    @tool
    def search_help(query: str) -> str:
        """Search the help articles. Returns matching articles with their ids."""
        hits = [h for h in retriever.search(query) if h.score >= min_score]
        session.retrieved.update(h.article for h in hits)
        if not hits:
            return "NO_RELEVANT_ARTICLE"
        return "\n\n".join(f"[{h.article}]\n{h.text}" for h in hits)

    @tool
    def get_my_account() -> str:
        """Plan, status and next invoice date of the signed-in customer."""
        if session.customer_id not in ACCOUNTS:
            return "NOT_SIGNED_IN"
        session.account_read = True
        return json.dumps(ACCOUNTS[session.customer_id])

    @tool
    def hand_off_to_human(reason: str) -> str:
        """Open a ticket for a human agent with a short reason."""
        ticket = {"id": f"T-{len(session.tickets) + 1:04d}", "customer_id": session.customer_id, "reason": reason}
        session.tickets.append(ticket)
        return ticket["id"]

    return [search_help, get_my_account, hand_off_to_human]
