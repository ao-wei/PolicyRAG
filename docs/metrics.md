# Retrieval Metrics

This project reports standard retrieval metrics with explicit naming to avoid confusion.

## Hit@k
- Definition: 1 if **any** relevant document appears in top-k, else 0.
- Aggregation: average over queries.
- This is also called "Hit Rate" or "Success@k".

## MRR@k
- Definition: for each query, find the first relevant doc at rank *r* (1-based), score = 1/r if r <= k, else 0.
- Aggregation: average over queries.

## R@k (Strict Recall)
- Definition (per query): number of relevant docs in top-k divided by total relevant docs for that query.
- Aggregation: average over queries.
- We use **R@k** to denote strict recall. We do **not** use "Recall@k" for Hit@k.

## nDCG@10 (optional)
- Uses graded relevance if available.
- DCG@k = sum((2^rel - 1) / log2(rank+1))
- nDCG@k = DCG@k / IDCG@k
- If only binary relevance is available, nDCG is computed with rel ∈ {0,1}.

## Naming conventions used in reports
- Hit@5, Hit@10, MRR@10
- R@100, R@200 (strict recall)
- nDCG@10 (when graded relevance is present)
