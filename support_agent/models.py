"""Chat models. A real LLM if a key is set, otherwise a rule-based stand-in for offline runs."""
from __future__ import annotations

import json
import os
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

NEEDS_PERSON = re.compile(r"\b(refund|money back|human|real person|agent|complain|lawyer|charged twice)\b", re.I)
ACCOUNT = re.compile(r"\bmy (plan|invoice|account|subscription|next (bill|payment))\b", re.I)
HOW_TO = re.compile(r"\bhow (do|can) i\b", re.I)


class OfflineModel:
    """Not an LLM. It picks a tool with fixed rules and quotes the top article.

    It exists so the graph, tools and guards can run and be tested with no API key.
    """

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        question = next(m.content for m in messages if isinstance(m, HumanMessage))
        results = [m for m in messages if isinstance(m, ToolMessage)]

        def call(name, **args):
            return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{len(results)}"}])

        if not results:
            if NEEDS_PERSON.search(question):
                return call("hand_off_to_human", reason="customer needs a person")
            if ACCOUNT.search(question) and not HOW_TO.search(question):
                return call("get_my_account")
            return call("search_help", query=question)
        last = results[-1]
        if last.name == "hand_off_to_human":
            return AIMessage("Handed off.")
        if last.content in {"NO_RELEVANT_ARTICLE", "NOT_SIGNED_IN"}:
            return call("hand_off_to_human", reason=last.content.lower().replace("_", " "))
        if last.name == "get_my_account":
            a = json.loads(last.content)
            return AIMessage(f"Your plan is {a['plan']} ({a['status']}). Next invoice: {a['next_invoice']}.")
        article, body = re.match(r"\[([a-z0-9-]+)\]\n# .*\n([^\n]+)", last.content).groups()
        return AIMessage(f"{body} [{article}]")


def load_model():
    """AGENT_MODEL like 'openai:gpt-6-luna' or 'anthropic:claude-haiku-5-5' uses a real LLM."""
    name = os.environ.get("AGENT_MODEL")
    if not name:
        return OfflineModel()
    from langchain.chat_models import init_chat_model

    # No temperature: several current models reject a custom value.
    # OpenAI reasoning models need the Responses API to call tools.
    extra = {"use_responses_api": True} if name.startswith("openai:") else {}
    return init_chat_model(name, **extra)
