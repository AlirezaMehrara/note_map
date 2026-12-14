# NoteMap

Chat with your own notes and documents. NoteMap is a small local web app that indexes the folders you choose and answers questions with sources, using any OpenAI-compatible LLM server.

## Features

- Reads TXT, Markdown, RST, CSV, PDF and DOCX files
- Hybrid search (meaning + keywords), with Persian spelling variants handled
- Pick exactly which files to chat with, or ask all of them
- Browse by folder, category or topic
- Ignore list for files and folders you don't want indexed
- Embeddings run locally on CPU with FastEmbed

## Quick start

```bash
git clone https://github.com/AlirezaMehrara/note_map.git
cd note_map
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m notemap.main
```

Open http://127.0.0.1:8000, then:

1. Add a folder
2. Click **Sync** to index its files
3. Choose a chat model and ask

The first sync downloads the embedding model.

## LLM server

NoteMap expects an OpenAI-compatible API at `http://localhost:8888/v1`. Change the address and API key in **Settings**.

## Privacy

- Your files are never modified.
- The index, including file text and your API key, is stored **unencrypted** in `notemap.db`.
- With a remote LLM server, parts of your notes are sent to it. The app asks first.
- The page loads its styling and Markdown libraries from public CDNs, so it needs internet access to look right.

## Project layout

```
notemap/
  main.py      API routes
  extract.py   file to clean text
  docs.py      scanning, chunking, embeddings
  chat.py      search and LLM calls
  analyze.py   categories and topics
  db.py        SQLite storage and settings
  index.html   the UI
```

The original PyQt version is kept under the `v1-legacy` tag.