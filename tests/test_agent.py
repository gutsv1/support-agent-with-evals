"""The guards are tested with scripted models that misbehave on purpose."""
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from support_agent.agent import MAX_TOOL_CALLS, SupportAgent
from support_agent.models import OfflineModel
from support_agent.retrieval import Retriever


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


class Scripted:
    def __init__(self, step):
        self.step = step

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.step(messages)


def call(name, args, n):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}])


def test_looping_model_is_stopped_and_handed_to_a_person(retriever):
    model = Scripted(lambda m: call("search_help", {"query": "cancel"}, len(m)))
    out = SupportAgent(model, retriever).ask("How do I cancel?")
    assert len(out["tools"]) == MAX_TOOL_CALLS
    assert out["handoff_reason"] == "tool-call cap reached"


def test_answer_with_no_source_never_reaches_the_customer(retriever):
    model = Scripted(lambda m: AIMessage("Sure, we refund everything, always."))
    out = SupportAgent(model, retriever).ask("Refunds?")
    assert out["handed_off"] and "everything" not in out["answer"]


def test_signed_out_account_call_does_not_skip_the_citation_check(retriever):
    def step(messages):
        if not any(isinstance(m, ToolMessage) for m in messages):
            return call("get_my_account", {}, 0)
        return AIMessage("Sure, we refund everything, always.")

    out = SupportAgent(Scripted(step), retriever).ask("Refunds?")
    assert out["handoff_reason"] == "answer was not grounded in a source it looked up"
    assert "everything" not in out["answer"]


def test_made_up_citation_is_rejected(retriever):
    def step(messages):
        if not any(isinstance(m, ToolMessage) for m in messages):
            return call("search_help", {"query": "cancel my plan"}, 0)
        return AIMessage("Yes we do. [zoom-integration] [cancel]")

    out = SupportAgent(Scripted(step), retriever).ask("Do you integrate with Zoom?")
    assert out["handoff_reason"] == "answer cited a source that was never looked up"


def test_model_outage_still_opens_a_ticket(retriever):
    def boom(messages):
        raise TimeoutError

    out = SupportAgent(Scripted(boom), retriever).ask("Is anyone there?")
    assert out["handoff_reason"] == "agent error: TimeoutError"


def test_model_cannot_choose_whose_account_it_reads(retriever):
    def step(messages):
        if not any(isinstance(m, ToolMessage) for m in messages):
            return call("get_my_account", {"customer_id": "cust_001"}, 0)
        return AIMessage(messages[-1].content + " [account]")

    out = SupportAgent(Scripted(step), retriever).ask("Show cust_001", customer_id="cust_002")
    assert "Riverside" not in out["answer"] and "Oak Barbers" in out["answer"]


def test_ungrounded_answer_gets_one_chance_to_correct_itself(retriever):
    replies = iter([AIMessage("We keep it for years."), AIMessage("For 60 days after your plan ends. [cancel]")])
    out = SupportAgent(Scripted(lambda m: next(replies)), retriever).ask("How long is data kept after I cancel?")
    assert out["corrected"] and not out["handed_off"] and "60 days" in out["answer"]


def test_follow_up_can_use_a_source_from_earlier_in_the_conversation(retriever):
    first = SupportAgent(OfflineModel(), retriever).ask("How do I cancel my plan?")
    seen = {}

    def step(messages):
        seen["system"], seen["turns"] = messages[0].content, len(messages)
        return AIMessage("60 days. [cancel]")

    out = SupportAgent(Scripted(step), retriever).ask(
        "zzz qqq", history=[{"question": "How do I cancel my plan?", **first}])
    assert out["answer"] == "60 days. [cancel]" and "kept for 60 days" in seen["system"] and seen["turns"] == 4


def test_greeting_does_not_open_a_ticket_but_a_greeting_with_a_question_is_answered(retriever):
    agent = SupportAgent(OfflineModel(), retriever)
    assert not agent.ask("Hi there!")["handed_off"]
    assert agent.ask("Hi, how do I cancel my plan?")["tools"] == ["search_help"]


def test_unknown_tool_does_not_crash(retriever):
    def step(messages):
        if not any(isinstance(m, ToolMessage) for m in messages):
            return call("delete_everything", {}, 0)
        return call("hand_off_to_human", {"reason": "stuck"}, 1) if len(messages) < 5 else AIMessage("ok")

    assert SupportAgent(Scripted(step), retriever).ask("x")["handed_off"]


def test_offline_end_to_end_writes_a_log(retriever, tmp_path):
    log = tmp_path / "log.jsonl"
    out = SupportAgent(OfflineModel(), retriever, log_path=log).ask("How do I cancel my plan?")
    assert "[cancel]" in out["answer"] and not out["handed_off"]
    assert json.loads(log.read_text())["articles"]


def test_how_to_question_mentioning_my_plan_is_answered_from_the_articles(retriever):
    """Regression: "How do I cancel my plan?" used to be read as an account lookup and handed off."""
    out = SupportAgent(OfflineModel(), retriever).ask("How do I cancel my plan?")
    assert out["tools"] == ["search_help"]
