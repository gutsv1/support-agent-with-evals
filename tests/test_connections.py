"""Your own documents, model, account API and ticket webhook, checked over real HTTP on this machine."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from support_agent.accounts import Accounts
from support_agent.agent import NO_TICKET_REPLY, SupportAgent
from support_agent.config import Settings
from support_agent.documents import MAX_CHARS, load
from support_agent.models import OfflineModel, load_model
from support_agent.retrieval import Retriever
from support_agent.tickets import TicketDesk


@pytest.fixture
def site():
    """A local web server: site.replies maps a path to (status, body), site.seen records requests."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_any(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.server.seen.append((self.path, {k.title(): v for k, v in self.headers.items()}, json.loads(body) if body else None))
            reply = self.server.replies.get(self.path, (404, {}))
            status, data = reply(self.server.seen[-1][2]) if callable(reply) else reply
            data = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = handle_any

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.replies, server.url = [], {}, f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET".encode()
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
               b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
               b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
               b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (i, o)
    xref = b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"xref\n0 6\n0000000000 65535 f \n" + xref + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % len(out)


def test_own_documents_in_three_formats(tmp_path):
    (tmp_path / "Shipping Rules.md").write_text(
        "# Shipping\n\n## Europe\nParcels to Spain take four working days.\n\n## Returns\nReturn labels are free.")
    (tmp_path / "hours.txt").write_text("The workshop is open from nine to five on weekdays.")
    (tmp_path / "warranty.pdf").write_bytes(pdf("Every bicycle frame has a ten year warranty."))
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    r = Retriever(kb_dir=tmp_path)
    assert {p.article for p in load(tmp_path)} == {"shipping-rules", "hours", "warranty"}
    assert r.search("How long does delivery to Spain take?")[0].text.startswith("# Shipping > Europe\nParcels")
    assert r.search("guarantee on the bike frame")[0].article == "warranty"
    out = SupportAgent(OfflineModel(), r).ask("How long does delivery to Spain take?")
    assert out["answer"] == "Parcels to Spain take four working days. [shipping-rules]"


def test_long_document_is_split_and_nothing_is_lost(tmp_path):
    words = [f"word{i}" for i in range(2000)]
    (tmp_path / "long.md").write_text("# Long\n" + " ".join(words))
    (tmp_path / "account.txt").write_text("An article whose name is taken by the account tool.")
    passages = load(tmp_path)
    assert all(len(p.text) <= MAX_CHARS + 50 for p in passages)
    assert {p.article for p in passages} == {"long", "account-2"}
    joined = "".join(p.text.removeprefix("# Long\n").replace(" ", "") for p in passages if p.article == "long")
    assert joined == "".join(words)


def test_empty_folder_says_what_is_wrong(tmp_path):
    with pytest.raises(SystemExit, match="No readable"):
        load(tmp_path)


def test_model_behind_an_openai_compatible_address(site, retriever):
    def chat(body):
        asked_before = any(m["role"] == "tool" for m in body["messages"])
        message = {"role": "assistant", "content": "It is the Team plan. [account]"} if asked_before else {
            "role": "assistant", "content": None, "tool_calls": [
                {"id": "a1", "type": "function", "function": {"name": "get_my_account", "arguments": "{}"}}]}
        return 200, {"id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                     "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}

    site.replies["/v1/chat/completions"] = chat
    model = load_model(Settings(model="qwen3:4b", base_url=site.url + "/v1", api_key="k1"))
    out = SupportAgent(model, retriever).ask("Which plan am I on?", "cust_001")
    assert out["answer"] == "It is the Team plan. [account]" and out["tools"] == ["get_my_account"]
    path, headers, body = site.seen[0]
    assert body["model"] == "qwen3:4b" and headers["Authorization"] == "Bearer k1" and "temperature" not in body
    assert {t["function"]["name"] for t in body["tools"]} == {"search_help", "get_my_account", "hand_off_to_human"}


def test_account_api_is_asked_only_about_the_signed_in_customer(site, retriever):
    site.replies["/customers/a%2Fb"] = (200, {"plan": "Gold"})
    agent = SupportAgent(OfflineModel(), retriever, accounts=Accounts(site.url + "/customers", "t0k"))
    assert "plan: Gold" in agent.ask("what is my plan", "a/b")["answer"]
    assert site.seen[0][1]["Authorization"] == "Bearer t0k"
    assert agent.ask("what is my plan")["handoff_reason"] == "not signed in" and len(site.seen) == 1


def test_account_api_down_goes_to_a_person(site, retriever):
    site.replies["/c/1"] = (500, {})
    out = SupportAgent(OfflineModel(), retriever, accounts=Accounts(site.url + "/c")).ask("what is my plan", "1")
    assert out["handoff_reason"] == "account unavailable"


def test_ticket_reaches_the_file_and_the_webhook(site, retriever, tmp_path):
    site.replies["/hook"] = (200, {})
    desk = TicketDesk(tmp_path / "new" / "tickets.jsonl", site.url + "/hook")
    out = SupportAgent(OfflineModel(), retriever, desk=desk).ask("I want a refund", "cust_001")
    body = site.seen[0][2]
    assert out["ticket"] == body["id"] and "I want a refund" in body["text"] and body["customer_id"] == "cust_001"
    assert json.loads(desk.path.read_text())["id"] == out["ticket"]


def test_webhook_down_still_keeps_the_ticket(site, retriever, tmp_path, caplog):
    site.replies["/secret-hook"] = (500, {})
    desk = TicketDesk(tmp_path / "t.jsonl", site.url + "/secret-hook")
    out = SupportAgent(OfflineModel(), retriever, desk=desk).ask("I want a refund")
    assert out["ticket"] in desk.path.read_text() and len(site.seen) == 2
    assert "not delivered" in caplog.text and "secret-hook" not in caplog.text


def test_customer_is_never_given_a_ticket_number_nobody_has(site, retriever):
    out = SupportAgent(OfflineModel(), retriever, desk=TicketDesk(None, site.url + "/gone")).ask("I want a refund")
    assert out["answer"] == NO_TICKET_REPLY and out["ticket"] is None and out["handed_off"]
