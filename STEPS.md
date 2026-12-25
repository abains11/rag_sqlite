# rag_sqlite: step-by-step guide

A local RAG system following Chapter 6. It uses `sqlite-vec` in place of `sqlite-vss`, which is no longer actively developed and has no native Windows build.

## Step 1: Install the tools

Install Python 3.10 or newer and [Ollama](https://ollama.com/download), then download the model:

```bash
ollama pull llama3.1:8b
```

## Step 2: Create the project

```bash
mkdir rag_sqlite
cd rag_sqlite
python -m venv .venv
```

Activate it. Windows PowerShell: `.venv\Scripts\Activate.ps1`. Linux or macOS: `source .venv/bin/activate` (use `python3` to create it if `python` is missing).

## Step 3: Install packages

**`requirements.txt`**

```text
sqlite-vec
sentence-transformers
requests
```

```bash
pip install -r requirements.txt
```

## Step 4: Settings

**`config.py`**

```python
DB_PATH = "reddit_rag.db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
CHUNK_SIZE = 180      # words; this model ignores text past 256 tokens
CHUNK_OVERLAP = 40
SEMANTIC_WEIGHT = 0.7
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"   # low RAM? try "llama3.2:3b"
```

## Step 5: Database

**`database.py`**

```python
import sqlite3

import sqlite_vec

import config

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS posts (
    post_id    TEXT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    title      TEXT,
    content    TEXT,
    subreddit  TEXT,
    author     TEXT,
    score      INTEGER
);
CREATE TABLE IF NOT EXISTS content_chunks (
    chunk_id    INTEGER PRIMARY KEY,
    post_id     TEXT REFERENCES posts(post_id),
    chunk_index INTEGER,
    content     TEXT,
    UNIQUE (post_id, chunk_index)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vec USING vec0(
    chunk_id  INTEGER PRIMARY KEY,
    embedding float[{config.EMBEDDING_DIM}] distance_metric=cosine
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, content='content_chunks', content_rowid='chunk_id'
);
"""


def setup_database(db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(SCHEMA)
    return conn
```

Check:

```bash
python -c "from database import setup_database; setup_database(); print('OK')"
```

You should see `OK`.

## Step 6: Embeddings

**`embeddings.py`**

```python
from sentence_transformers import SentenceTransformer

import config

_model = None


def embed(text):
    """Return the embedding as bytes that sqlite-vec understands."""
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model.encode(text).astype("float32").tobytes()
```

Check:

```bash
python -c "from embeddings import embed; print(len(embed('hello')))"
```

You should see `1536` (384 numbers x 4 bytes). The first run downloads the model.

## Step 7: Chunking

**`chunking.py`**

```python
import config


def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks
```

Check:

```bash
python -c "from chunking import chunk_text; print(len(chunk_text('word '*500)))"
```

You should see `4`.

## Step 8: Ingestion and sample data

**`ingest.py`**

```python
from chunking import chunk_text
from embeddings import embed


def delete_chunks(conn, post_id):
    """Remove a post's chunks from all three places, so re-loading is safe."""
    rows = conn.execute(
        "SELECT chunk_id, content FROM content_chunks WHERE post_id = ?", (post_id,)
    ).fetchall()
    for row in rows:
        conn.execute("DELETE FROM chunk_vec WHERE chunk_id = ?", (row["chunk_id"],))
        conn.execute(
            "INSERT INTO chunks_fts (chunks_fts, rowid, content) VALUES ('delete', ?, ?)",
            (row["chunk_id"], row["content"]),
        )
    conn.execute("DELETE FROM content_chunks WHERE post_id = ?", (post_id,))


def store_post(conn, post):
    with conn:  # one transaction: all or nothing
        delete_chunks(conn, post["post_id"])
        conn.execute(
            "INSERT OR REPLACE INTO posts (post_id, title, content, subreddit, author, score) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (post["post_id"], post["title"], post["content"], post["subreddit"],
             post["author"], post.get("score", 0)),
        )
        chunks = chunk_text(f"{post['title']}\n\n{post['content']}")
        for index, text in enumerate(chunks):
            chunk_id = conn.execute(
                "INSERT INTO content_chunks (post_id, chunk_index, content) VALUES (?, ?, ?)",
                (post["post_id"], index, text),
            ).lastrowid
            conn.execute(
                "INSERT INTO chunk_vec (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, embed(text)),
            )
            conn.execute(
                "INSERT INTO chunks_fts (rowid, content) VALUES (?, ?)", (chunk_id, text)
            )
    return len(chunks)
```

**`sample_data.py`**

```python
from database import setup_database
from ingest import store_post

FIELDS = ("post_id", "title", "content", "subreddit", "author", "score")

ROWS = [
    ("post001", "ELI5: What is machine learning?",
     "Machine learning is teaching a computer to recognize patterns by showing it many "
     "examples instead of programming exact rules. It is used in spam filters, "
     "recommendation systems and voice assistants.",
     "explainlikeimfive", "curious_user", 245),
    ("post002", "Best Python libraries for beginners?",
     "Start with NumPy for numerical computing, Pandas for data manipulation, Matplotlib "
     "for plotting, Requests for HTTP and Flask for simple web apps. Pick one based on "
     "your project.",
     "learnpython", "python_mentor", 189),
    ("post003", "How do vector databases work?",
     "Vector databases store data as high-dimensional vectors that represent meaning. A "
     "query is converted to a vector and the database finds the most similar ones using "
     "cosine similarity. This enables search by meaning rather than exact keywords.",
     "programming", "db_expert", 156),
]


def load_sample_data(conn):
    for row in ROWS:
        store_post(conn, dict(zip(FIELDS, row)))
    print(f"Loaded {len(ROWS)} sample posts")


if __name__ == "__main__":
    load_sample_data(setup_database())
```

Check:

```bash
python sample_data.py
```

You should see `Loaded 3 sample posts`.

## Step 9: Hybrid search

**`search.py`**

```python
import re

import config
from embeddings import embed


def semantic_results(conn, query, k):
    rows = conn.execute(
        "SELECT chunk_id, distance FROM chunk_vec "
        "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (embed(query), k),
    )
    return {r["chunk_id"]: 1 - r["distance"] for r in rows}


def keyword_results(conn, query, k):
    # Quote each word so "?" or "-" in a question cannot break FTS5 syntax
    words = re.findall(r"\w+", query)
    if not words:
        return {}
    match = " OR ".join(f'"{w}"' for w in words)
    rows = conn.execute(
        "SELECT rowid, bm25(chunks_fts) AS rank FROM chunks_fts "
        "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
        (match, k),
    ).fetchall()
    scores = {r["rowid"]: -r["rank"] for r in rows}  # higher is better
    best = max(scores.values(), default=0)
    return {i: s / best for i, s in scores.items()} if best > 0 else {}


def hybrid_search(conn, query, limit=5, semantic_weight=config.SEMANTIC_WEIGHT):
    semantic = semantic_results(conn, query, limit * 2)
    keyword = keyword_results(conn, query, limit * 2)
    scores = {
        i: semantic_weight * semantic.get(i, 0) + (1 - semantic_weight) * keyword.get(i, 0)
        for i in semantic.keys() | keyword.keys()
    }
    results = []
    for chunk_id in sorted(scores, key=scores.get, reverse=True)[:limit]:
        row = conn.execute(
            "SELECT c.content, p.title, p.subreddit, p.author, p.score AS votes "
            "FROM content_chunks c JOIN posts p USING (post_id) WHERE c.chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        results.append({**dict(row), "score": scores[chunk_id]})
    return results
```

Check:

```bash
python -c "from database import setup_database; from search import hybrid_search; print(hybrid_search(setup_database(), 'vector databases')[0]['title'])"
```

You should see `How do vector databases work?`

## Step 10: Ollama client

**`llm.py`**

```python
import requests

import config


def test_ollama():
    try:
        response = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException:
        print("Ollama is not running. Open the Ollama app or run: ollama serve")
        return False
    print("Ollama models:", [m["name"] for m in response.json().get("models", [])])
    return True


def call_ollama(prompt):
    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "top_p": 0.9, "num_ctx": 4096},
    }
    try:
        response = requests.post(f"{config.OLLAMA_URL}/api/generate", json=payload, timeout=600)
        response.raise_for_status()
        return response.json()["response"]
    except requests.RequestException as e:
        return f"Error calling Ollama: {e}"
```

Check:

```bash
python -c "from llm import test_ollama; test_ollama()"
```

Your model should be listed.

## Step 11: RAG pipeline

**`rag.py`**

```python
import time

from llm import call_ollama
from search import hybrid_search


def format_context(chunks):
    return "\n---\n".join(
        f"SOURCE {i}:\nFrom r/{c['subreddit']} by u/{c['author']} (Score: {c['votes']})\n"
        f"Title: {c['title']}\nContent:\n{c['content']}"
        for i, c in enumerate(chunks, 1)
    )


def build_prompt(question, chunks):
    return f"""You are a helpful assistant. Answer using ONLY the retrieved information below.
1. If the answer is not in it, say you do not know.
2. Do not use outside knowledge.
3. Cite the source for every claim, like [Source 1].

RETRIEVED INFORMATION:
{format_context(chunks)}

USER QUESTION: {question}

ANSWER:"""


def answer_question(conn, question, num_chunks=5):
    start = time.time()
    chunks = hybrid_search(conn, question, limit=num_chunks)
    if not chunks:
        return "No relevant information found in the database."
    print(f"Retrieved {len(chunks)} chunks in {time.time() - start:.2f}s")

    start = time.time()
    answer = call_ollama(build_prompt(question, chunks))
    print(f"Generated answer in {time.time() - start:.2f}s")
    return answer
```

## Step 12: Run the app

**`main.py`**

```python
from database import setup_database
from llm import test_ollama
from rag import answer_question
from sample_data import load_sample_data


def main():
    conn = setup_database()
    if not test_ollama():
        return
    if conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 0:
        load_sample_data(conn)

    print("Ask a question (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if question:
            print(f"\nAnswer: {answer_question(conn, question)}")
    conn.close()


if __name__ == "__main__":
    main()
```

Check:

```bash
python main.py
```

Try: `What Python libraries should a beginner learn?`

## Common problems

- `enable_load_extension` is missing: your Python was built without SQLite extension support (common with the python.org or system Python on macOS). Use Homebrew Python.
- Answers are very slow or memory runs out: set `OLLAMA_MODEL = "llama3.2:3b"` in `config.py` and pull that model.
- You changed the embedding model or its dimension: delete `reddit_rag.db` and load the data again.
