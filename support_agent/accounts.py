"""Where account data comes from: made-up demo accounts, or your own API if ACCOUNTS_URL is set."""
from __future__ import annotations

from urllib.parse import quote

import httpx

# Fictional accounts.
DEMO = {
    "cust_001": {"name": "Riverside Physio", "plan": "Team", "next_invoice": "2027-01-14", "status": "active"},
    "cust_002": {"name": "Oak Barbers", "plan": "Starter", "next_invoice": "2027-01-03", "status": "past due"},
}


class Accounts:
    def __init__(self, url: str = "", token: str = ""):
        self.url, self.token = url.rstrip("/"), token

    @property
    def is_demo(self) -> bool:
        return not self.url

    def get(self, customer_id: str) -> dict | None:
        """The customer's record, or None if there is none. Raises if the API is down."""
        if self.is_demo:
            return DEMO.get(customer_id)
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = httpx.get(f"{self.url}/{quote(customer_id, safe='')}", headers=headers, timeout=5)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
