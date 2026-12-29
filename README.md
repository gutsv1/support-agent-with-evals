# Support agent with search, guards and evals

A customer support assistant with a chat page, a website widget and an API. It answers from a folder
of documents, reads the signed-in customer's account, and opens a ticket for a person when it should
not answer.

This is a demo project. It has not served real customers. The company, articles and accounts in it
are invented.

<img src="docs/chat.png" width="520" alt="The assistant answers two questions with its source and opens a ticket for a refund request">

```
question + passages + the signed-in customer's record
        |
      model <-> tools (search_help | get_my_account | hand_off_to_human)
        |
      check: does the answer cite something that was really looked up? (one retry)
        |
      answer with its source, or a ticket
```

Built with LangGraph, LangChain, Chroma (MiniLM embeddings) and FastAPI.

## Run it

```bash
docker compose up            # or: pip install -r requirements.txt && python -m support_agent.server
```

Open http://127.0.0.1:8000. With no model set, a **rule-based stand-in** picks the replies, so the
page, tools and guards work without a key. It is not a language model.

## Settings

Copy `.env.example` to `.env`. Everything is optional.

| Setting | What it does |
|---|---|
| `AGENT_MODEL` | The model, for example `anthropic:claude-haiku-5-5`, `openai:gpt-6-luna` or `google_genai:...`, with that provider's key |
| `AGENT_BASE_URL` | Any OpenAI-compatible address instead, for example a local Ollama |
| `COMPANY`, `KB_DIR` | Who it speaks for, and the folder of `.md`, `.txt` and `.pdf` files it answers from |
| `MIN_SCORE` | How close a passage must be. `python -m evals.run my-questions.jsonl` suggests a value for your documents |
| `TICKET_WEBHOOK_URL` | Posts each ticket to Slack, Discord, Google Chat or a helpdesk. Tickets are also saved in `data/tickets.jsonl` |
| `ACCOUNTS_URL` | Your customer API. `GET {ACCOUNTS_URL}/{customer id}` must return JSON |
| `LOGIN_SECRET` | Signs the token that tells the assistant who is signed in |

With Docker, put `KB_DIR` under a folder the container can see, such as `kb/`.

To add the chat to a page: `<script src="https://your-host/widget.js" defer></script>`. For a signed-in
customer, make a token on your server with `make_token(secret, customer_id)` from
[`support_agent/auth.py`](support_agent/auth.py) and add it as `data-customer-token`. The API is
documented at `/docs`.

## The failures it is designed against

| Failure | What stops it | Test |
|---|---|---|
| Model answers from memory | An answer must cite a source looked up for it. One retry, then a ticket | `test_answer_with_no_source...` |
| Model invents a source | Only looked-up sources may be cited | `test_made_up_citation...` |
| Model loops on tool calls | Stops after 4 calls and goes to a person | `test_looping_model_is_stopped...` |
| Model or account API is down | The customer still gets a ticket | `test_model_outage...`, `test_account_api_down...` |
| Helpdesk is down | The ticket is kept in a file. If nothing took it, the customer is told so and gets no ticket number | `test_webhook_down...`, `test_customer_is_never_given...` |
| Someone asks for another customer's account | The account comes from a signed token, never from the model or the message | `test_only_a_signed_token...`, `test_model_cannot_choose...` |
| The next customer uses the same browser | A new sign-in starts a new conversation | `test_changing_customer...` |

## Evals, and the decisions they made

37 practice questions and 37 held-back ones (25 answerable and 12 unanswerable in each), written for
this project. Everything was tuned on the practice set. The held-back set was scored once.

**Whole answers, from a small open model** (Qwen3 4B Instruct 2507, 4-bit, running in Ollama on a 4-core CPU):

| | Practice, first version | Practice, now | Held back, now |
|---|---|---|---|
| Answerable: right source cited | 13/25 | 23/25 | **23/25** |
| Answerable: wrong source cited | 1 | 0 | **0** |
| Answerable: sent to a person | 11 | 2 | 2 |
| Unanswerable: sent to a person | 11/12 | 11/12 | **10/12** |

The first version let the model decide when to search. It often answered from memory, and the guard
turned those answers into needless tickets. Now the first search runs before the model is asked. The
same change for account records took signed-in questions from 3 of 10 to 8 of 10 (`signed_in`, tuned and
scored on the same ten). One of the two misses contradicts itself: it tells a Starter customer they can use the API,
then says Starter does not include it.

The scores count the cited source, not the wording, so the held-back answers were also read one by one.
The 23 match their articles. Of the two unanswerable questions that got a reply, one said the articles
do not cover it, which is harmless. The other said "we do not provide website hosting", which no article says.

**Search method**, by how often the right article came first:

| Method | Practice | Held back | Held back: unanswerable handed off |
|---|---|---|---|
| Keyword (BM25) | 13/25 | 15/25 | 12/12 |
| **Vector (chosen)** | **22/25** | **22/25** | **10/12** |
| Hybrid | 20/25 | 20/25 | 12/12 |

Hybrid scored a little higher on the held-back set's combined measure (0.90 against 0.857). Vector
stayed, because switching after seeing those results would be tuning on them, and a set this small
cannot separate the two.

Reproduce: `python -m evals.run test` needs no model. `python -m evals.answers test` uses the model in
`.env`. Every answer behind the "now" columns is saved: [held back](evals/answers.json), [practice](evals/answers-practice.json) and
[signed in](evals/answers-signed-in.json). The answers of the first version were not kept, only its scores.

## Known limits

- Only the local model above has been run live. The OpenAI, Anthropic and Google settings load, but have not been called with a real key.
- The account API and ticket webhook were tested against local servers, not a real CRM or Slack.
- A citation shows the source was looked up, not that every sentence follows from it.
- When a customer is signed in, their account record is sent to the model with every question.
- `MIN_SCORE` fits this embedding model and these articles. Check it again with your own.
- Conversations live in memory, so a restart forgets them, and it runs as one process.
- The embedding model works best in English. Scanned PDFs need OCR first.
