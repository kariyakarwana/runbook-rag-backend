# Runbook RAG API

[Backend setup](../README.md) · [Local Swagger UI](http://127.0.0.1:8000/docs) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json)

Start FastAPI on `http://127.0.0.1:8000`. The examples below use PowerShell and call the backend directly. The Next.js application exposes its own `/api/search` and `/api/answer` routes.

## GET /health

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
```

```json
{"status":"ok","service":"runbook-rag-api","version":"0.2.0"}
```

A successful response confirms that startup completed and the server is responding. It does not check Groq connectivity or credentials.

## POST /search

```powershell
$body = @{ query = "expired access token"; top_k = 3; method = "keyword" } | ConvertTo-Json
$result = Invoke-RestMethod "$base/search" -Method Post -ContentType "application/json" -Body $body
$result.results | Format-Table source, chunk_index, score, matched_terms
```

| Field | Rules |
| --- | --- |
| `query` | Required string, 1–1,000 characters, must contain non-whitespace text |
| `top_k` | Optional integer from 1 to 10, default 3 |
| `method` | Optional `keyword` (default) or `semantic` |

The response echoes the trimmed query, identifies `retrieval_method` as `keyword-coverage` or `semantic-cosine` and returns a ranked `results` array. Empty results are valid.

Each hit includes `source`, `title`, `document_hash`, `chunk_id`, zero-based `chunk_index`, `start_word` (inclusive), `end_word` (exclusive), `content`, `score` and `matched_terms`. Semantic results use an empty terms array. See [scoring examples](retrieval-strategies.md).

## POST /answer

This request uses Groq when evidence is available. Only `question` is accepted. It has the same text constraints as `query`.

```powershell
$body = @{ question = "Who approves a production rollback and what database compatibility check is required?" } | ConvertTo-Json
$result = Invoke-RestMethod "$base/answer" -Method Post -ContentType "application/json" -Body $body
$result.answer
$result.sources | Format-List label, source, title, chunk_id, content
```

| Response field | Meaning |
| --- | --- |
| `question` | Trimmed user question |
| `answer` | Generated text with source labels, or an insufficient-evidence response |
| `retrieval_method` | `hybrid-rrf` |
| `sources` | All supplied passages, including uncited ones. Each has `label`, `chunk_id`, `source`, `title` and `content` |
| `omitted_chunks` | Unique retrieved chunks skipped by the context budget |

Resolve `[S2]` by finding the source whose `label` equals `S2` within the same response. A source label is local to one request. An abstention may still include sources.

## Errors

| HTTP status | Likely cause | Next step |
| --- | --- | --- |
| 422 | Blank or oversized text, extra request fields, invalid method or depth, or model token limit | Inspect `detail` and shorten or correct the request |
| 502 | Generation failed, including provider errors and rejected output | Check backend configuration and provider availability. Inspect retrieval separately with `/search` |

Both POST endpoints expect JSON. FastAPI validation errors can return a list under `detail`. Application errors can return a string. The web proxy uses its own `error` field. See the [request and response models](../app/schemas.py) and [route handlers](../app/main.py).
