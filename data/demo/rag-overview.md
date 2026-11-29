# Retrieval-Augmented Generation

Retrieval-augmented generation (RAG) combines a search system with a language model. Instead of relying only on knowledge stored in its weights, the model receives relevant passages retrieved from an external corpus and is instructed to answer from them.

RAG reduces hallucination, lets answers cite sources, and keeps knowledge up to date without retraining: adding a document to the index makes it available immediately. It also lets organisations use private data that was never part of model training.

A typical RAG pipeline has five stages. Documents are loaded and split into chunks. Each chunk is indexed for keyword and vector search. At query time the retriever returns candidate chunks, an optional reranker reorders them, and the generator writes an answer grounded in the top passages with inline citations.

Chunking strategy matters. Chunks that are too small lose context; chunks that are too large dilute the relevant sentence and waste prompt space. Recursive splitting on paragraphs, then sentences, with a small overlap between neighbouring chunks is a reliable default.
