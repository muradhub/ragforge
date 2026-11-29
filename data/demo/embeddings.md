# Dense Embeddings for Semantic Search

A dense embedding model maps a piece of text to a fixed-length vector so that texts with similar meaning land close together in vector space. Sentence embedding models such as MiniLM are trained with contrastive objectives: matching pairs (a question and its answer, or two paraphrases) are pulled together while unrelated pairs in the same batch are pushed apart.

Most sentence encoders produce one vector per token from a transformer and then pool them into a single vector. Mean pooling averages token vectors while ignoring padding positions using the attention mask. The resulting vector is usually L2-normalised so that the dot product equals cosine similarity.

Dense retrieval captures synonyms and paraphrases. A query about "heart attack" can match a passage about "myocardial infarction" even though the two share no words, which is exactly where keyword search fails.

The weaknesses are the mirror image of BM25: dense models can miss exact identifiers, numbers and rare names, and their quality drops on domains far from their training data. They also require a GPU or patient CPU time to index large corpora.

For small and medium collections an exact search over a NumPy matrix is fast enough: scoring 100,000 normalised 384-dimensional vectors is a single matrix-vector product that takes a few milliseconds. Approximate nearest neighbour indexes such as HNSW become worthwhile at millions of vectors.
