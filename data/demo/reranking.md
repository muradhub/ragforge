# Reranking with Cross-Encoders

First-stage retrievers must be fast enough to search the entire corpus, so they encode queries and documents independently. This design, called a bi-encoder, lets document vectors be computed once ahead of time, but the query and document never "see" each other inside the model.

A cross-encoder instead feeds the query and a candidate passage into a transformer together as one sequence. Every layer can attend across both texts, so the model can check whether the passage actually answers the question rather than just sharing a topic. The output is a single relevance score.

Cross-encoders are far more accurate but too slow to run against millions of documents. The standard pattern is two-stage retrieval: a cheap retriever returns the top 20 to 100 candidates and a cross-encoder reorders them. Models such as ms-marco-MiniLM-L-6-v2 were trained on the MS MARCO passage ranking dataset for exactly this job.

Reranking typically improves precision at the top of the list, which matters most for retrieval-augmented generation because only the first few passages fit into the language model's prompt.
