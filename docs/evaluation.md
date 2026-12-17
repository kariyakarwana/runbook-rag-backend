# Evaluating Runbook RAG

[Backend overview](../README.md) · [Ranking methods](retrieval-strategies.md) · [Questions and reference evidence](../data/evaluation/questions.json)

**The rollback question shows why a single hit can be misleading.** Keyword search found a relevant passage for q06 but covered only one of its two reference facts. Semantic and hybrid search retrieved both within the first three results.

## Reproduce the retrieval comparison

From the backend root, run both configurations on the same documents. These commands use local inference once the model is available. They do not call Groq.

```shell
uv run python -m app.evaluation.run --chunking word
uv run python -m app.evaluation.run --chunking section
```

The evaluation scripts default to `word`. Pass `--chunking section` to match the API. The comparison used backend commit `05e86a0`, three fictional runbooks, the locally cached pinned MiniLM snapshot and a retrieval depth of three. Word windows produced nine chunks and section splitting produced thirteen.

## Measured results

The first three metrics cover q01–q06. The last column counts the two questions without reference evidence for which the retriever still returned passages.

| Chunking | Retriever | Hit@3 | MRR@3 | Evidence coverage@3 | Unanswerable with results |
| --- | --- | ---: | ---: | ---: | ---: |
| Word | Keyword | 1.000 | 0.917 | 0.917 | 1/2 |
| Word | Semantic | 1.000 | 0.889 | 1.000 | 2/2 |
| Word | Hybrid | 1.000 | 0.917 | 1.000 | 2/2 |
| Section | Keyword | 1.000 | 0.917 | 0.917 | 1/2 |
| Section | Semantic | 1.000 | 1.000 | 1.000 | 2/2 |
| Section | Hybrid | 1.000 | 1.000 | 1.000 | 2/2 |

The [scorer](../app/evaluation/run.py) checks the source path and looks for the reference text within a single passage after normalizing case and whitespace. Repeated copies of one evidence item count once.

- **Hit@3** averages whether any expected evidence appears among the first three passages.
- **MRR@3** averages the reciprocal of the first relevant rank. A first hit at rank two contributes 0.5. A miss contributes zero.
- **Evidence coverage@3** averages the fraction of distinct reference items recovered for each question. For q06, one of two gives 0.5 even when the hit score is 1.

On q01, section splitting moved the first semantic hit from rank three to rank one and the first hybrid hit from rank two to rank one. The two methods tied on the section benchmark. Six answerable questions are too few to establish which method generalizes better.

## Check generated answers separately

These commands send questions and retrieved passages to Groq. They require a backend API key and consume quota. The first command is a focused check. The second repeats those cases as part of the full set.

```shell
uv run python -m app.evaluation.generation --chunking section --ids q06 q07 q08
uv run python -m app.evaluation.generation --chunking section
```

The [generation runner](../app/evaluation/generation.py) prints the saved report path. Use that exact filename in place of `REPORT.json`.

```shell
uv run python -m app.evaluation.summarize "data/evaluation/reports/REPORT.json"
```

Check how many cases were recorded before interpreting percentages. A run can stop after an error. Compare first-attempt acceptance, citation repair frequency, final acceptance, latency and exact abstention. A technically accepted answer can still be wrong.

| Case | What to verify manually |
| --- | --- |
| q03 · Outage updates | Verify the 15-minute interval. Check any claim about who must publish the update against the cited text. |
| q06 · Rollback | Verify the incident owner, the deployment owner and the migration check against their respective passages. |
| q07 · Penguins | The runbooks contain no navigation guidance. Expect abstention. |
| q08 · Salary | A matching job title supplies no salary information. Expect abstention. |

The expected abstention is “I could not find enough information in the supplied documentation.” Review grounding, completeness, citation support and appropriate abstention separately. Leave unreviewed fields unrated. Keep raw reports local because they can include model output and source text.
