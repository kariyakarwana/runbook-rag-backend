# Runbook RAG · Backend

[![Backend CI](https://github.com/kariyakarwana/runbook-rag-backend/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kariyakarwana/runbook-rag-backend/actions/workflows/ci.yml)
[Web application](https://github.com/kariyakarwana/runbook-rag-frontend) · [Architecture](docs/architecture.md) · [Retrieval](docs/retrieval-strategies.md) · [Evaluation](docs/evaluation.md) · [API](docs/api-reference.md)

**Who approves a production rollback, and what happens to database migrations?** The incident guide names the approver. The deployment guide describes the migration check. Runbook RAG finds both passages and returns an answer with links back to the evidence in the web application.

This FastAPI service uses three fictional Markdown runbooks. You can inspect retrieval locally before sending a question and selected passages to Groq for generation.

## Try it locally

Use Python 3.13, Git and uv. From a fresh clone, run these commands in a terminal.

```shell
git clone https://github.com/kariyakarwana/runbook-rag-backend.git
cd runbook-rag-backend
uv sync --locked --group dev
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The first startup needs access to download the pinned MiniLM model. Wait for application startup to complete, then open [health](http://127.0.0.1:8000/health) and [interactive API docs](http://127.0.0.1:8000/docs).

1. In `POST /search`, choose **Try it out**. Submit `{"query":"expired access token","method":"keyword","top_k":3}`.
2. Switch to `semantic` and try `How do I restore an earlier release?`. Compare the passages and score types.
3. For generated answers, create a local `.env` beside `pyproject.toml` with the settings below. Replace the placeholder and restart the server.

```dotenv
GROQ_API_KEY=replace_with_your_own_key
GROQ_MODEL=openai/gpt-oss-20b
```

The model setting is optional. Keep the key in the backend only. Existing process variables take precedence over the file. Live generation consumes provider quota.

4. In `POST /answer`, submit the question below. Check the two roles against the returned `sources`.

```json
{
  "question": "Who approves a production rollback and what database compatibility check is required?"
}
```

The incident owner approves the rollback. The deployment owner checks migration compatibility first. The runbook warns against automatically reversing migrations. Source numbers depend on retrieval order.

## How the service works

| Stage | Implementation | Reason |
| --- | --- | --- |
| Ingestion | [Markdown sections](app/ingestion/section_chunker.py) | Keep headings and short instructions together |
| Search | [Keyword coverage](app/retrieval/keyword.py) and [MiniLM embeddings](app/retrieval/semantic.py) | Support exact terms and paraphrases |
| Ranking | [Reciprocal rank fusion](app/retrieval/hybrid.py) | Combine ranks across different score scales |
| Generation | [Context builder](app/generation/context.py) and [Groq client](app/generation/groq_client.py) | Bound the evidence, preserve source identities and validate labels |
| Evaluation | [Question set](data/evaluation/questions.json) | Check whether the expected passages appear and inspect unsupported answers |

## Verify changes

Run these commands from the repository root. Neither command calls Groq.

```shell
uv run python -m unittest discover -s tests -v
uv run python -m app.evaluation.run --chunking section
```

The [CI workflow](.github/workflows/ci.yml) runs the test suite on pushes and pull requests with Hugging Face offline mode enabled. The [evaluation guide](docs/evaluation.md) explains the benchmark and the separate live generation checks.

## Scope

This is a local demonstration. The API has no user authentication or document-level permissions. Anyone with access can retrieve passages and potentially consume generation quota. Keep it local and use fictional documents. A valid citation label can still accompany an unsupported claim.
