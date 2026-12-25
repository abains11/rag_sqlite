# rag_sqlite

## SQLite Reddit RAG

A local retrieval-augmented generation (RAG) prototype that stores Reddit-style posts in SQLite and answers questions using the stored content.

It combines:

- **SQLite FTS5** for keyword search.
- **sqlite-vec** for cosine-similarity search over text embeddings.
- **Ollama** for creating embeddings and generating answers locally.

The search results are combined into a hybrid ranking and passed to the language model as context. Answers are instructed to use the retrieved content and cite its sources.

## Requirements

- Python 3.10 or newer
- [Git](https://git-scm.com/downloads)
- [Ollama](https://ollama.com/download)

## Setup

Clone the repository and enter its folder:

```bash
git clone <repository-url>
cd rag_sqlite
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the Ollama models configured in `config.py`:

```bash
ollama pull all-minilm
ollama pull llama3.2:3b
```

Make sure the Ollama application is running. If needed, start its service in a separate terminal:

```bash
ollama serve
```

## Run

Start the interactive question-and-answer loop:

```bash
python main.py
```

On an empty database, the app creates the schema and loads the included sample posts. Ask a question at the prompt, for example:

```text
What Python libraries should a beginner learn?
```

Type `quit`, `exit`, or `q` to leave. The database is stored at `reddit_rag.db` by default.

To load the sample posts separately:

```bash
python sample_data.py
```

## How it works

1. Posts are split into overlapping text chunks.
2. Ollama generates a vector embedding for each chunk.
3. SQLite stores the post and chunks, with vectors in sqlite-vec and searchable text in FTS5.
4. A question is searched both semantically and by keyword.
5. The combined results are sent to Ollama as context for a cited answer.

## Project files

- `config.py` — database, model, chunking, and search settings.
- `database.py` — SQLite schema and sqlite-vec setup.
- `chunking.py` — splits text into overlapping chunks.
- `embeddings.py` — requests embeddings from Ollama.
- `ingest.py` — stores posts, chunks, vectors, and full-text entries.
- `sample_data.py` — loads the included sample posts.
- `search.py` — semantic, keyword, and hybrid search.
- `llm.py` — Ollama availability check and text generation.
- `rag.py` — builds model context and answers questions.
- `main.py` — interactive command-line app.

## Configuration notes

Edit `config.py` to change the models, Ollama URL, database path, chunk size, overlap, or semantic-search weight.

The configured embedding model must return vectors matching `EMBEDDING_DIM`. If you change the embedding model or its dimensions, rebuild the database and re-ingest the posts so stored vectors match.
