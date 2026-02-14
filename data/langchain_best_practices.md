# LangChain Best Practices (Practical)

## Keep the pipeline modular
Separate responsibilities:
- loaders
- splitting/chunking
- embeddings
- vector store
- retrieval strategy
- prompting / chain

This makes experiments easier and prevents “mystery behavior.”

## Use LCEL
LangChain Expression Language (LCEL) encourages small composable steps:
- it's easier to test
- easier to log intermediate values
- easier to swap components

## Prefer explicit prompts
Avoid vague “answer the question” prompts.
Make rules explicit:
- cite sources
- refuse to guess when context is missing
- ask clarifying questions

## Retrieval tuning
Good defaults:
- k=4–8
- MMR to diversify
- score threshold to filter noise

## Metadata matters
If you want citations, store:
- filename
- page number (PDFs)
- chunk index
so your UI can show traceability.
