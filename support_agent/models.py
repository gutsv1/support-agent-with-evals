"""Chat models. A real LLM if AGENT_MODEL is set, otherwise a rule-based stand-in for offline runs."""
from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .config import Settings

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
        question = next(m.content for m in reversed(messages) if isinstance(m, HumanMessage))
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
        if re.fullmatch(r"[A-Z_]+", last.content):  # NO_RELEVANT_ARTICLE, NOT_SIGNED_IN and so on
            return call("hand_off_to_human", reason=last.content.lower().replace("_", " "))
        if last.name == "get_my_account":
            facts = [f"{k.replace('_', ' ')}: {v}" for k, v in json.loads(last.content).items()]
            return AIMessage("Here is your account. " + "; ".join(facts) + " [account]")
        article, *lines = last.content.split("\n\n[")[0].splitlines()
        body = " ".join(l for l in lines if l.strip() and not l.startswith("#"))
        return AIMessage(f"{body} {article}")


def load_model(settings: Settings):
    """AGENT_MODEL is 'provider:model', or just the model name when AGENT_BASE_URL is set."""
    if not settings.model:
        return OfflineModel()
    from langchain.chat_models import init_chat_model

    # No temperature: several current models reject a custom value.
    extra = {"timeout": settings.timeout}
    if settings.api_key:
        extra["api_key"] = settings.api_key
    name = settings.model
    if settings.base_url:
        extra |= {"base_url": settings.base_url, "api_key": settings.api_key or "not-needed"}
        name = "openai:" + name.removeprefix("openai:")
    elif name.startswith("openai:"):
        extra["use_responses_api"] = True  # OpenAI reasoning models need it to call tools
    return init_chat_model(name, **extra)
