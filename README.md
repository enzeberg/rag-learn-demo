# rag-learn-demo

A clean, production-grade RAG demo (LangChain + Chroma + Streamlit + Ollama)

This project is a **ready-to-run, fully local-by-default** Retrieval-Augmented Generation (RAG) demo designed for deep learning:
- **LangChain (latest)** for the whole pipeline (load → split → embed → store → retrieve → generate).
- **Chroma** as a **persistent** vector store.
- **Streamlit** as a modern chat UI (uploads + ingestion + source citations).
- **Ollama** for both the LLM (**llama3.2**) and embeddings (**nomic-embed-text**) by default.
- Optional fallback:
  - If `XAI_API_KEY` is present, use **ChatXAI (grok-beta)** for generation.
  - If `OPENAI_API_KEY` is also present, use **OpenAI embeddings**; otherwise keep Ollama embeddings.

The code is intentionally **heavily commented** to explain not just *what* happens, but *why*.

---

## What is RAG (and why it matters)

LLMs are powerful but:
- **They hallucinate** (confidently guess).
- **They don’t know your private docs**.
- **Training data is frozen**.

**RAG** improves reliability by:
1. **Retrieving** relevant chunks at query time.
2. **Augmenting** the prompt with those chunks.
3. **Generating** an answer grounded in retrieved evidence.

Benefits:
- Fewer hallucinations
- Traceable citations
- Easy “bring your own knowledge”
- Often cheaper than fine-tuning

---

## Architecture

```mermaid
flowchart LR
  U[User Question] --> UI[Streamlit Chat UI]
  UI --> RET[Retriever: MMR + score threshold]
  RET --> VS[(Chroma Vector Store<br/>Persistent on disk)]
  VS --> RET
  RET --> CTX[Top-k Chunks + Metadata]
  UI --> MEM[Conversation Memory<br/>buffer + summary]
  MEM --> PROMPT[Prompt Template<br/>rules + few-shot]
  CTX --> PROMPT
  U --> PROMPT
  PROMPT --> LLM[LLM: Ollama llama3.2<br/>or xAI grok-beta]
  LLM --> UI
  UI --> SRC[Source Cards<br/>highlights + page refs]
```

---

## Quickstart

### 1) Install deps

```bash
uv venv
uv sync
```

### 2) Install Ollama + pull models

Install Ollama: https://ollama.com

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 3) Run

```bash
uv run streamlit run app.py
```

Then:
- Open the sidebar
- Click **Ingest Documents** (includes `data/` + any uploads)
- Start chatting

Notes:
- Re-ingesting the *same* set of documents is automatically skipped (to avoid duplicated vectors).
- Retrieval happens once per question and the retrieved chunk count + timing is shown under the answer.

---

## How to switch providers (Ollama ↔ xAI/OpenAI)

### Default: fully local (no keys)
- Ollama LLM: `llama3.2`
- Ollama embeddings: `nomic-embed-text`

### Use xAI Grok for chat generation
Set:

```bash
XAI_API_KEY=...
```

The app uses `ChatXAI(model="grok-beta")`.

### Use OpenAI embeddings (optional)
Set:

```bash
OPENAI_API_KEY=...
```

If present, embeddings switch to OpenAI; generation remains Ollama unless `XAI_API_KEY` is also set.

---

## Configuration (env vars)

You can override most knobs via `.env` (see `.env.example`):

- **Storage**
  - `CHROMA_DIR`
  - `UPLOAD_CACHE_DIR`
- **Chunking**
  - `CHUNK_SIZE`
  - `CHUNK_OVERLAP`
- **Retrieval**
  - `RETRIEVAL_K`
  - `RETRIEVAL_FETCH_K`
  - `RETRIEVAL_SCORE_THRESHOLD`
  - `RETRIEVAL_LAMBDA_MULT`
- **UI**
  - `SNIPPET_MAX_CHARS`
- **Memory**
  - `MAX_RECENT_MESSAGES`
  - `SUMMARIZE_EVERY_N_ASSISTANT_MESSAGES`

---

## Learning path (recommended)

1. Run the app and ask:
   - “Explain RAG and cite sources.”
   - “What is MMR and why is it used?”
   - “How do chunk size and overlap affect retrieval?”
2. Read `src/document_loader.py` (chunking + metadata)
3. Read `src/retriever.py` (threshold + MMR hybrid strategy)
4. Read `src/rag_chain.py` (LCEL + prompt + memory summary)
5. Experiment with knobs in `src/config.py`

---

## Troubleshooting

- Ollama not responding:
  - Ensure Ollama is running
  - Try: `ollama list`
- No sources:
  - Ingest documents first
  - Lower `score_threshold` in `src/config.py`
- Slow ingestion:
  - First ingestion embeds all chunks and writes to disk (expected)

---
