# RAG Explained (Retrieval-Augmented Generation)

Retrieval-Augmented Generation (RAG) is a pattern where a language model is given external, retrieved context at inference time.

## Why RAG?
- LLMs can hallucinate or be outdated.
- Your internal knowledge (docs, wikis, PDFs) is not in the model.
- RAG grounds answers in retrieved evidence.

## Core steps
1. Ingest documents (load + split).
2. Embed chunks into vectors.
3. Store vectors in a vector database.
4. For a user question, embed the question.
5. Retrieve the most relevant chunks.
6. Provide those chunks to the LLM in a prompt to generate an answer.

## Common failure modes
- Bad chunking (too big/too small, no overlap).
- Weak embeddings for your domain.
- Poor retrieval strategy (duplicates, irrelevant context).
- Prompt not enforcing grounded answers.

## Practical guidance
- Start with chunk_size around 600–1200 chars, overlap 100–200.
- Use MMR to reduce redundancy.
- Use a score threshold to filter weak matches.
