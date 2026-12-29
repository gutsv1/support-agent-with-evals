import json

import pytest
from fastapi.testclient import TestClient

from support_agent.agent import SupportAgent
from support_agent.auth import make_token, read_token
from support_agent.models import OfflineModel
from support_agent.retrieval import Retriever
from support_agent.server import MESSAGES_PER_MINUTE, create_app
from support_agent.tickets import TicketDesk


@pytest.fixture
def desk(tmp_path):
    return TicketDesk(tmp_path / "tickets.jsonl")


@pytest.fixture
def web(desk):
    return TestClient(create_app(SupportAgent(OfflineModel(), Retriever(), desk=desk), "s3cret", demo=True))


def chat(web, message, **extra):
    return web.post("/chat", json={"message": message, **extra})


def test_answer_with_its_source_in_one_conversation(web):
    first = chat(web, "How do I cancel my plan?").json()
    assert first["sources"][0]["id"] == "cancel" and "[" not in first["answer"] and not first["ticket"]
    again = chat(web, "How do I export my data?", conversation=first["conversation"]).json()
    assert again["conversation"] == first["conversation"]


def test_visitor_ticket_collects_an_email(web, desk):
    r = chat(web, "I want to talk to a real person").json()
    assert r["needs_email"]
    ask = {"conversation": r["conversation"], "ticket": r["ticket"], "email": "sam@northwind.example"}
    assert web.post("/contact", json=ask).status_code == 200
    assert json.loads(desk.path.read_text().splitlines()[-1])["email"] == "sam@northwind.example"
    assert web.post("/contact", json={**ask, "conversation": "someone-else"}).status_code == 404
    assert web.post("/contact", json={**ask, "email": "nope"}).status_code == 422


def test_only_a_signed_token_opens_an_account(web):
    good = make_token("s3cret", "cust_002")
    assert "Oak Barbers" in chat(web, "what is my plan", customer_token=good).json()["answer"]
    assert chat(web, "what is my plan", customer_token=good.replace("cust_002", "cust_001")).status_code == 401
    assert read_token("s3cret", make_token("s3cret", "a.b")) == "a.b"
    assert read_token("s3cret", make_token("s3cret", "a", ttl=-1)) is None
    assert read_token("", make_token("", "a")) is None and read_token("s3cret", "junk") is None


def test_picking_a_demo_account_is_off_with_your_own_data(desk):
    web = TestClient(create_app(SupportAgent(OfflineModel(), Retriever(), desk=desk)))
    assert web.get("/config").json()["demo_customers"] == {}
    assert chat(web, "what is my plan", demo_customer="cust_001").json()["handed_off"]


def test_changing_customer_starts_a_new_conversation(web):
    a = chat(web, "what is my plan", demo_customer="cust_001").json()
    b = chat(web, "hello", demo_customer="cust_002", conversation=a["conversation"]).json()
    assert b["conversation"] != a["conversation"]


def test_too_many_messages_are_refused(web):
    codes = [chat(web, "hello").status_code for _ in range(MESSAGES_PER_MINUTE + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {200}


def test_pages_are_served(web):
    assert "<main>" in web.get("/").text and "iframe" in web.get("/widget.js").text
