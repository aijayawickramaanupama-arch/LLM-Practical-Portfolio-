# Lab 06 — Local Tool-Using AI Agent (PUSL 3205)

## Objective

Build a local, multi-tool AI agent powered by Ollama and LangChain that combines desktop automation, persistent and short-term memory, local document RAG, Google Calendar OAuth integration, and n8n workflow orchestration.

## Implemented Capabilities (`notebooks/labsheet6/labsheet6/main.py`)

- **System & Desktop Tools:**
  - `calculator` — Safe AST expression evaluation + Windows Calculator UI automation (`pyautogui`).
  - `open_notepad` — Automated Notepad launch and text entry.
  - `date_and_time`, `file_search`, `file_create`, and `system_information` (`psutil`).
- **Dual-Tier Memory:**
  - **Short-term memory:** Retains the latest 10 conversation turns in-session.
  - **Long-term memory:** Persists user facts in SQLite (`memory.db`) across restarts.
- **Local Knowledge RAG:** TF-IDF similarity search over `.txt`, `.md`, and `.pdf` documents in `knowledge/` with page-level PDF citations.
- **Google Calendar & n8n Integration:** OAuth 2.0 event listing/creation (`Asia/Colombo` default timezone) and Docker Compose setup (`docker-compose.yml`) for n8n workflows.

## Quick Start

```powershell
cd notebooks/labsheet6/labsheet6
pip install -r requirements.txt
ollama pull llama3.2:3b
python main.py
```

> **Note:** `credentials.json` and `token.json` for Google Calendar OAuth are intentionally excluded from version control via `.gitignore`.

## Contents

- `notebooks/labsheet6/labsheet6/` — Agent entrypoint (`main.py`), unit/integration tests (`test_tools.py`, `test_rag.py`, `test_calendar.py`), `knowledge/` corpus, `docker-compose.yml`, and project `README.md`.
- `screenshots/` — Agent execution, tool usage, memory, and integration screenshots.
