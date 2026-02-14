# Chroma Notes (Vector Store)

Chroma stores:
- documents (chunks)
- embeddings (vectors)
- metadata (like filename, page)

Persistence means the database is stored on disk and survives restarts.

Common operations:
- add_documents(chunks)
- similarity_search(query, k)
- similarity_search_with_relevance_scores(query, k)
- max_marginal_relevance_search(query, k, fetch_k)
