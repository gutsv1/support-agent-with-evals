"""Choose the search method and hand-off threshold on the dev questions, then score the test questions.

  python -m evals.run dev    # compare methods and thresholds
  python -m evals.run test   # score the chosen settings (written to evals/results.json)
"""
import json
import sys
from pathlib import Path

from support_agent.retrieval import Retriever

HERE = Path(__file__).parent


def load(split):
    return [json.loads(l) for l in (HERE / f"{split}.jsonl").read_text().splitlines()]


def top_hits(method, rows):
    r = Retriever(method)
    return [(row["article"], r.search(row["q"], 3)) for row in rows]


def score(hits, threshold):
    answerable = [(a, h) for a, h in hits if a]
    unanswerable = [h for a, h in hits if not a]
    right = sum(h[0].article == a and h[0].score >= threshold for a, h in answerable)
    in_top3 = sum(a in [x.article for x in h if x.score >= threshold] for a, h in answerable)
    wrong = sum(h[0].article != a and h[0].score >= threshold for a, h in answerable)
    handed = sum(h[0].score < threshold for h in unanswerable)
    return {
        "answerable": len(answerable), "right_article_first": right, "right_article_top3": in_top3,
        "wrong_article_first": wrong,
        "unanswerable": len(unanswerable), "correctly_handed_off": handed,
        "balanced": round((right / len(answerable) + handed / len(unanswerable)) / 2, 3),
    }


def best_threshold(hits):
    candidates = sorted({h[0].score for _, h in hits})
    return max(candidates, key=lambda t: score(hits, t)["balanced"])


def main(split):
    if split == "dev":
        rows = load("dev")
        for method in ("bm25", "vector", "hybrid"):
            hits = top_hits(method, rows)
            t = best_threshold(hits)
            print(method, "threshold", t, score(hits, t))
        return
    chosen = json.loads((HERE / "chosen.json").read_text())
    out = {}
    for method, t in chosen["thresholds"].items():
        out[method] = {"threshold": t, **score(top_hits(method, load("test")), t)}
        print(method, out[method])
    (HERE / "results.json").write_text(json.dumps({"used_by_agent": chosen["method"], "test": out}, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")
