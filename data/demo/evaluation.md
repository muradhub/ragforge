# Evaluating Retrieval Systems

Retrieval quality is measured against relevance judgements: for each test query, annotators mark which documents are relevant. A system's ranked list is then scored with standard information retrieval metrics.

Recall@k is the fraction of relevant documents that appear in the top k results. For RAG it answers the question "did the evidence make it into the prompt at all?"

Mean Reciprocal Rank (MRR) looks at the position of the first relevant result. If it is ranked first the query scores 1, if second 0.5, and so on; the scores are averaged over all queries.

Normalised Discounted Cumulative Gain (nDCG@k) rewards placing highly relevant documents near the top, discounting gains logarithmically by rank, and normalises by the best possible ordering so that a perfect ranking scores 1.0. nDCG@10 is the headline metric of the BEIR benchmark.

BEIR is a heterogeneous zero-shot benchmark covering domains such as biomedicine, finance and argument retrieval. SciFact, one of its datasets, asks systems to find scientific abstracts that support or refute expert-written claims.
