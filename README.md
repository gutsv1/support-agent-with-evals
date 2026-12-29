# Support agent with search, guards and evals

A customer support agent for a **made-up** booking software company. It searches help articles,
reads the signed-in customer's account, and hands off to a person when it should not answer.

This is a demo project. It has not served real customers, and the accounts and articles are invented.

```
question -> model <-> tools (search_help | get_my_account | hand_off_to_human)
                |
                v
     guards -> answer with a cited article, or a ticket
```

Built with LangGraph, LangChain tools and Chroma (MiniLM embeddings).

## The failures it is designed against

| Failure | What stops it | Test |
|---|---|---|
| Model loops on tool calls | Run ends after 4 calls and goes to a person | `test_looping_model_is_stopped...` |
| Model answers from memory | An answer with no retrieved citation is replaced by a ticket, unless real account data was read | `test_answer_with_no_source...`, `test_signed_out_account_call...` |
| Model invents a source | Citations must match articles retrieved in this run | `test_made_up_citation...` |
| Model is down or times out | Customer still gets a ticket | `test_model_outage...` |
| Model is talked into reading another account | The account tool takes no customer argument | `test_model_cannot_choose...` |

## Evals, and the decision they made

37 dev questions and 37 test questions (25 answerable and 12 unanswerable in each), written for
this project. The method and hand-off threshold were chosen on dev, then scored on test.

| Search method | Dev: right article first | Test: right article first | Test: unanswerable handed off |
|---|---|---|---|
| Keyword (BM25) | 13/25 | 15/25 | 12/12 |
| **Vector (chosen)** | **22/25** | **22/25** | **10/12** |
| Hybrid | 20/25 | 20/25 | 12/12 |

Keyword search was ruled out: it missed about two in five answerable questions. Hybrid scored a
little higher than vector on the test set's combined measure (0.90 against 0.857) because it handed
off two more unanswerable questions. Vector stayed, because switching after seeing test results
would be tuning on the test set, and a set this small cannot separate the two.

Reproduce: `python -m evals.run dev` and `python -m evals.run test`.

## Run it

```bash
pip install -r requirements.txt
python -m support_agent "How do I cancel?"
python -m support_agent "what is my next payment" --customer cust_002
python -m pytest -q
```

The first run downloads the embedding model (about 80 MB).

With no API key, a **rule-based stand-in** picks the tools and quotes the top article. It is not a
language model; it is there so the graph and guards can be run and tested offline. To use a real
model, install its LangChain package and set for example `AGENT_MODEL=openai:gpt-6-luna` or `anthropic:claude-haiku-5-5` with the
matching key. That path has not been run against a live model yet. **The evals above score search and hand-off only, not the wording of a real model's
answers.**

## What broke while building it

"How do I cancel my plan?" was read as an account lookup because it contains "my plan", so a
signed-out visitor got a ticket instead of the cancel steps. An end-to-end test caught it, and a
regression test now covers it.

## Known limits

- The hand-off threshold is tied to this embedding model and these articles. Re-run the evals after changing either.
- A citation shows the article was retrieved, not that every sentence follows from it.
- Once the account tool returns the signed-in customer's data, the answer needs no citation and is not
  checked against that data.
- Twelve short articles: each is indexed whole, with no chunking.
- The CRM is a dictionary in `support_agent/tools.py`.
