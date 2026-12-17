# How a runbook becomes a cited answer

[Backend overview](../README.md) · [API reference](api-reference.md)

The service does expensive document processing at startup. Requests reuse the same in-memory retrievers for the lifetime of a FastAPI process.

## Startup and cache reuse

```mermaid
flowchart TD
    A[Read Markdown files] --> B[Split by heading]
    B --> C[Ordered chunks]
    C --> D[Keyword term sets]
    C --> E[Load pinned MiniLM model]
    E --> F{Valid embedding cache?}
    F -->|Yes| G[Load matrix]
    F -->|No| H[Encode chunks and save matrix]
    G --> I[Semantic retriever]
    H --> I
    D --> J[FastAPI application state]
    I --> J
```

The [loader](../app/ingestion/loader.py) recursively reads UTF-8 Markdown under `data/documents/` in sorted order. A heading starts a new section. Sections longer than 60 words use windows with 15 words of overlap inside that section. This keeps adjacent sections separate, even when one ends with a short paragraph.

The [section chunker](../app/ingestion/section_chunker.py) hashes a version, source path, document hash, window settings and word offsets to identify each chunk. A document edit can change IDs across that document. The [embedding cache](../app/retrieval/embedding_cache.py) also accounts for chunk order because matrix row `i` must refer to chunk `i`.

**A cache hit still loads the model.** The server needs it to embed new queries. Cached document vectors live under `data/cache/embeddings/`. Restart the API after editing a runbook so startup rebuilds the in-memory indexes.

## Request handling

```mermaid
flowchart TD
    A[Next.js route handler] --> B{FastAPI route}
    B -->|Search| C[One selected retriever]
    C --> D[Ranked passages and scores]
    B -->|Answer| E[Keyword and semantic rankings]
    E --> F[Rank fusion and top three]
    F --> G[Bounded context]
    G --> H{Any sources?}
    H -->|No| I[Insufficient evidence response]
    H -->|Yes| J[Groq completion]
    J --> K{Citation check}
    K -->|Accepted| L[Answer and supplied sources]
    K -->|First label failure| M[One repair request]
    M --> K
    K -->|Repair failed| N[HTTP 502]
```

[FastAPI](../app/main.py) exposes the two paths independently. Search returns evidence directly. Answer retrieves up to six candidates per method and keeps three after fusion. The [context builder](../app/generation/context.py) deduplicates chunks and skips whole passages that would exceed 6,000 content characters. That budget excludes the prompt and metadata and does not measure tokens.

The [generation client](../app/generation/groq_client.py) normalizes supported citation formats and checks labels against the supplied evidence. The exact insufficient-evidence response needs no citation. Incomplete generations and provider failures can also return HTTP 502 without a citation repair.

## Trace a rollback question

1. Find the approval sentence in [the incident guide](../data/documents/incidents.md).
2. Find the migration rule in [the deployment guide](../data/documents/deployment.md).
3. Send the [example request](api-reference.md) and look up each citation by its label in that response.
4. Check both claims separately. An answer can cite two real passages and still swap the owners.

## Design limits

The normalized matrix supports a simple exact scan over this small corpus. Each process holds its own model and vectors. A larger corpus would warrant measuring memory, latency and retrieval quality before choosing a persistent vector index. The current workflow has no upload endpoint, background indexing worker or access-control layer.
