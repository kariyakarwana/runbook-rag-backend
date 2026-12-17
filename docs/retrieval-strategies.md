# Choosing and combining retrievers

[Backend overview](../README.md) · [Compare the measured results](evaluation.md)

The search endpoint lets you inspect keyword and semantic retrieval separately. The answer endpoint combines their rankings. These scores answer different questions, so each needs its own interpretation.

## Keyword coverage

[KeywordRetriever](../app/retrieval/keyword.py) lowercases the text, extracts ASCII letters and digits with `[a-z0-9]+`, removes a fixed list of common words and deduplicates terms.

```text
coverage = count(distinct query terms in the chunk) / count(distinct query terms)
```

For `expired access token`, a passage containing only `access` and `token` scores 2/3. Repeating `token` adds no weight. A query with no usable terms returns no results. Literal matching works well for status codes such as `403`, but it cannot connect `revert` to `rollback` on its own.

## Semantic similarity

[SemanticRetriever](../app/retrieval/semantic.py) uses `sentence-transformers/all-MiniLM-L6-v2` on CPU. It encodes documents and questions into normalized 384-dimensional vectors. The dot product of unit vectors equals cosine similarity.

```text
cosine(q, d) = dot(q, d) / (length(q) × length(d))
scores = document_matrix @ normalized_query
```

The model measures input length in tokens, while the chunker counts words. The retriever checks model input limits before encoding to avoid silent truncation. A cosine score can be negative. Even the highest-ranked chunk may be irrelevant when the question falls outside the runbooks.

## Reciprocal rank fusion

[HybridRetriever](../app/retrieval/hybrid.py) requests up to six results from each retriever for an answer. It groups candidates by chunk ID, counts each ID once per list and adds one contribution for each list containing the chunk. Ranks start at one.

```text
contribution = 1 / (60 + rank)
RRF score = sum of contributions across rankings
```

| Illustrative candidate | Keyword rank | Semantic rank | RRF score |
| --- | ---: | ---: | ---: |
| Migration instructions | 2 | 3 | 0.032002 |
| Release checklist | 1 | Absent | 0.016393 |

The migration instructions win because both retrievers found them. A missing candidate contributes zero. Ties are resolved by source, chunk index and chunk ID. The answer pipeline takes the first three results.

**Why use ranks?** A keyword score of 0.8 means four of five terms matched. A cosine similarity of 0.8 describes vector alignment. RRF avoids assigning those values the same meaning, at the cost of losing the size of the gap between adjacent scores.

## Inspect a failure

Search for `How do penguins navigate Antarctica?` with both methods. Check the text of the highest-ranked passage. The semantic ranker can return neighbors even when no passage answers the question. In the answer flow the model should decline to answer. This distinction motivates the separate unanswerable cases in the [evaluation set](../data/evaluation/questions.json).
