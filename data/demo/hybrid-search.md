# Hybrid Search and Reciprocal Rank Fusion

Hybrid search runs a sparse retriever (such as BM25) and a dense retriever side by side and merges their result lists. Because the two methods fail in different ways, the combination is usually more robust than either one alone.

Merging is harder than it looks because the scores live on different scales. BM25 scores are unbounded and depend on the query length, while cosine similarities sit between -1 and 1. Linear score interpolation therefore needs careful normalisation and tuning per dataset.

Reciprocal Rank Fusion (RRF), introduced by Cormack, Clarke and Buettcher in 2009, sidesteps this by ignoring scores entirely and using only ranks. Each document receives the sum of 1 / (k + rank) over every list it appears in, with k typically set to 60. A document ranked highly by both retrievers rises to the top, and a document found by only one retriever still gets credit.

RRF has no parameters that need training, is cheap to compute and is used in production search engines such as Elasticsearch and OpenSearch. The constant k dampens the influence of the very top ranks so that one retriever cannot dominate the fused list.
