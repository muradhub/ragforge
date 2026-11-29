BEIR/scifact - 300 queries, 5183 docs

| Retriever | nDCG@10 | Recall@10 | MRR@10 | Recall@1 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.667 | 0.784 | 0.637 | 0.535 | 1 |
| Dense (MiniLM) | 0.654 | 0.804 | 0.611 | 0.485 | 13 |
| Hybrid (RRF) | 0.695 | **0.838** | 0.657 | 0.535 | 14 |
| Hybrid + Cross-Encoder | **0.710** | 0.828 | **0.681** | **0.575** | 2623 |
