"""Score whole answers from a real model: right source, wrong source, or handed to a person.

  AGENT_MODEL=... python -m evals.answers dev     # while changing the prompt
  AGENT_MODEL=... python -m evals.answers test    # once, at the end; written to evals/answers.json
  AGENT_MODEL=... python -m evals.answers signed_in   # questions from a signed-in demo customer

Each run is saved in full: answers-practice.json, answers.json (held-back) and answers-signed-in.json.
"""
import json
import re
import sys
import time

from evals.run import HERE, load
from support_agent.agent import SupportAgent
from support_agent.config import Settings


FILES = {"dev": "answers-practice.json", "test": "answers.json", "signed_in": "answers-signed-in.json"}


def save(split, summary, rows):
    (HERE / FILES[split]).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")


def signed_in(agent, model):
    rows = load("signed_in")
    right, saved = 0, []
    for row in rows:
        out = agent.ask(row["q"], row["customer"])
        good = not out["handed_off"] and bool(re.search(row["expect"], out["answer"], re.I))
        right += good
        saved.append({"q": row["q"], "customer": row["customer"], "expected": row["expect"],
                      "result": "right" if good else "missed", "answer": out["answer"], "reason": out["handoff_reason"]})
        print("ok  " if good else "MISS", row["q"], "->", out["answer"][:160], out["tools"], flush=True)
    print(f"{right} of {len(rows)}")
    save("signed_in", {"model": model, "split": "signed_in", "questions": len(rows), "right": right,
                       "date": time.strftime("%Y-%m-%d")}, saved)


def main(split):
    settings = Settings.load()
    if not settings.model:
        sys.exit("Set AGENT_MODEL first. The offline stand-in is not worth scoring.")
    agent = SupportAgent.from_settings(settings)
    agent.desk.path, agent.desk.webhook, agent.log_path = None, "", None  # no real tickets from an eval
    if split == "signed_in":
        return signed_in(agent, settings.model)
    counts = dict.fromkeys(["answered_right_source", "answered_wrong_source", "handed_off",
                            "unanswerable_handed_off", "unanswerable_answered", "corrected", "errors"], 0)
    rows, times = [], []
    for row in load(split):
        out = agent.ask(row["q"])
        times.append(out["ms"])
        cited = re.findall(r"\[([a-z0-9-]+)\]", out["answer"])
        if row["article"]:
            key = "handed_off" if out["handed_off"] else (
                "answered_right_source" if row["article"] in cited else "answered_wrong_source")
        else:
            key = "unanswerable_handed_off" if out["handed_off"] else "unanswerable_answered"
        counts[key] += 1
        counts["corrected"] += out["corrected"]
        counts["errors"] += (out["handoff_reason"] or "").startswith("agent error")
        rows.append({"q": row["q"], "expected": row["article"], "result": key, "answer": out["answer"],
                     "reason": out["handoff_reason"]})
        if key not in ("answered_right_source", "unanswerable_handed_off"):
            print(f"{key}: {row['q']} -> {out['answer'][:140]} ({out['handoff_reason']})", flush=True)
    summary = {"model": settings.model, "split": split, "questions": len(rows), **counts,
               "median_seconds": round(sorted(times)[len(times) // 2] / 1000, 1),
               "date": time.strftime("%Y-%m-%d")}
    print(json.dumps(summary, indent=2))
    save(split, summary, rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
