---
title: CodebaseGuide
emoji: 🧭
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
---

# 🧭 CodebaseGuide

Chat with any codebase in plain English and get **source-cited answers** (`file:line`).
Point it at a local folder **or a GitHub URL**; an agent decides how to search the code
(by meaning, or by reading exact files) and answers without inventing code.

## The four building blocks

| Concept | Where |
|---|---|
| **Agentic RAG** | The agent picks among tools and chains them — `agent.py` |
| **Tool calling** | `search_codebase`, `read_file` — `agent.py` |
| **Short-term memory** | `InMemorySaver` checkpointer + `thread_id` — `agent.py` |
| **Middleware** | `dynamic_prompt` (system prompt) + `SummarizationMiddleware` (compresses long chats) — `agent.py` |

## Files

```
codebase-guide/
├── index.py         # config + ingest: clone/walk/chunk/embed into an in-memory vector store
├── agent.py         # tools (search_codebase, read_file) + middleware + memory + the agent
├── app.py           # Gradio UI (index box + chat)
├── requirements.txt
└── .env.example
```

## How it works

1. **Index** (`index.py`) — resolves a local path or shallow-clones a GitHub URL, walks the
   files, splits them into chunks, embeds them **locally** with a HuggingFace model
   (`sentence-transformers/all-mpnet-base-v2`), and stores them in an **in-memory** vector
   store. Nothing is saved to disk — the index lives in RAM and is rebuilt each run.
2. **Ask** (`agent.py`) — a Gemini agent decides when to `search_codebase` (find code by
   meaning) and `read_file` (show the exact lines), then answers and cites `file:line`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env           # then add your free Gemini key
```

Get a free Gemini key at https://aistudio.google.com/apikey and put it in `.env`:
```
GOOGLE_API_KEY=AIza...
```

## Run

```bash
python app.py
```

Then in the browser: paste a folder path **or** a GitHub URL (e.g.
`https://github.com/pallets/flask`), click **Index**, and start asking questions.

Embeddings run locally, so only the chat LLM needs a key.